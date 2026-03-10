# ============================================================
# models/mobilenet_model.py — MobileNetV2 Transfer Learning
# ============================================================
#
# Strategy: Two-phase training (standard transfer learning)
#
#   Phase 1 — Feature Extraction (frozen base, ~5 epochs)
#     • MobileNetV2 base weights frozen
#     • Only custom classification head is trained
#     • High LR (1e-3) to quickly converge the new head
#
#   Phase 2 — Fine-Tuning (partial unfreeze, ~15 epochs)
#     • Unfreeze top ~50 layers of MobileNetV2
#     • Very low LR (1e-5) to prevent catastrophic forgetting
#     • End-to-end gradient flow from input to output
#
# Why MobileNetV2?
#   • Designed for edge/embedded deployment (efficient for real-time)
#   • Strong ImageNet features transfer well to traffic signs
#   • ~3.4M params vs ~7M for ResNet50 — faster inference
# ============================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import MobileNetV2
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def build_mobilenet(input_shape: tuple = config.INPUT_SHAPE,
                    num_classes: int   = config.NUM_CLASSES,
                    fine_tune: bool    = False,
                    fine_tune_at: int  = 100) -> keras.Model:
    """
    Build MobileNetV2-based transfer learning model.

    Parameters
    ----------
    input_shape  : (H, W, C) — must be >= 32×32
    num_classes  : number of output classes
    fine_tune    : if True, unfreeze layers from fine_tune_at onward
    fine_tune_at : layer index from which to unfreeze (Phase 2)

    Returns
    -------
    keras.Model  (uncompiled)
    """
    # ── Base Model ──────────────────────────────────────────
    base = MobileNetV2(
        input_shape=input_shape,
        include_top=False,          # Remove ImageNet classifier
        weights="imagenet",         # Use pre-trained weights
        pooling=None
    )
    base.trainable = False          # Freeze all base layers (Phase 1)

    if fine_tune:
        base.trainable = True
        for layer in base.layers[:fine_tune_at]:
            layer.trainable = False  # Only fine-tune deeper layers

    # ── Custom Classification Head ───────────────────────────
    inputs = keras.Input(shape=input_shape, name="input_image")

    # Preprocessing: MobileNetV2 expects [-1, 1] range
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)

    x = base(x, training=fine_tune)   # training=True only during fine-tuning

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)

    x = layers.Dense(128, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.30)(x)

    outputs = layers.Dense(num_classes, activation="softmax",
                           name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs,
                        name="MobileNetV2_Transfer")
    return model


def compile_mobilenet(model: keras.Model,
                      lr: float = config.LEARNING_RATE,
                      phase: int = 1) -> keras.Model:
    """
    Compile MobileNetV2 model.

    Parameters
    ----------
    lr    : learning rate
    phase : 1 = feature extraction, 2 = fine-tuning
    """
    optimizer = keras.optimizers.Adam(learning_rate=lr)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    if phase == 1:
        print("[MobileNet] Phase 1 — Feature Extraction (base frozen)")
    else:
        print(f"[MobileNet] Phase 2 — Fine-Tuning (lr={lr:.2e})")
    return model


def get_mobilenet_callbacks(model_name: str = "mobilenet", phase: int = 1) -> list:
    patience = 5 if phase == 1 else 8
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=patience,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3,
            min_lr=1e-7, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=f"saved_models/{model_name}_phase{phase}_best.keras",
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]


def train_with_fine_tuning(model_phase1, X_train, y_train_cat,
                           X_val, y_val_cat,
                           aug_gen,
                           epochs_p1: int = 5,
                           epochs_p2: int = 15,
                           num_classes: int = None):
    """
    Convenience function: Phase 1 → Phase 2 training pipeline.

    Returns (history_phase1, model_phase2, history_phase2)
    """
    # ── Phase 1: Feature Extraction ──────────────────────────
    compile_mobilenet(model_phase1, lr=config.LEARNING_RATE, phase=1)
    print(f"\n{'='*55}")
    print("  MobileNetV2 — Phase 1: Feature Extraction")
    print(f"{'='*55}")

    h1 = model_phase1.fit(
        aug_gen.flow(X_train, y_train_cat, batch_size=config.BATCH_SIZE),
        steps_per_epoch=len(X_train) // config.BATCH_SIZE,
        validation_data=(X_val, y_val_cat),
        epochs=epochs_p1,
        callbacks=get_mobilenet_callbacks("mobilenet", phase=1),
        verbose=1
    )

    # ── Phase 2: Fine-Tuning ─────────────────────────────────
    # Rebuild with fine_tune=True and initialize from Phase 1 weights
    # Infer num_classes from phase1 output layer if not provided
    _nc = num_classes or model_phase1.output_shape[-1]
    model_phase2 = build_mobilenet(fine_tune=True, fine_tune_at=100, num_classes=_nc)
    model_phase2.set_weights(model_phase1.get_weights())
    compile_mobilenet(model_phase2, lr=config.FINE_TUNE_LR, phase=2)

    print(f"\n{'='*55}")
    print("  MobileNetV2 — Phase 2: Fine-Tuning (top layers)")
    print(f"{'='*55}")

    h2 = model_phase2.fit(
        aug_gen.flow(X_train, y_train_cat, batch_size=config.BATCH_SIZE // 2),
        steps_per_epoch=len(X_train) // (config.BATCH_SIZE // 2),
        validation_data=(X_val, y_val_cat),
        epochs=epochs_p2,
        callbacks=get_mobilenet_callbacks("mobilenet", phase=2),
        verbose=1
    )

    return h1, model_phase2, h2


if __name__ == "__main__":
    model = build_mobilenet()
    compile_mobilenet(model)
    model.summary()