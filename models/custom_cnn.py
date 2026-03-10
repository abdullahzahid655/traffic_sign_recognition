# ============================================================
# models/custom_cnn.py — Custom CNN Architecture (Task 8)
# ============================================================
#
# Architecture Overview
# ─────────────────────
# Input (64×64×3)
#  └─ Block 1: Conv(32) → BN → Conv(32) → BN → MaxPool → Dropout(0.25)
#  └─ Block 2: Conv(64) → BN → Conv(64) → BN → MaxPool → Dropout(0.25)
#  └─ Block 3: Conv(128)→ BN → Conv(128)→ BN → MaxPool → Dropout(0.25)
#  └─ Block 4: Conv(256)→ BN → Conv(256)→ BN → MaxPool → Dropout(0.25)
#  └─ Flatten → Dense(512) → BN → Dropout(0.5)
#  └─ Dense(256) → BN → Dropout(0.5)
#  └─ Output: Dense(43, softmax)
#
# Design choices:
#  • Double-conv blocks (VGG-style) → richer feature hierarchy
#  • Batch Normalization after every conv → stable training
#  • Increasing filter depth: 32 → 64 → 128 → 256
#  • Dropout at every stage to combat overfitting on imbalanced GTSRB
# ============================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def build_custom_cnn(input_shape: tuple = config.INPUT_SHAPE,
                     num_classes: int   = config.NUM_CLASSES,
                     l2_reg: float      = 1e-4) -> keras.Model:
    """
    Build and return the custom CNN model.

    Parameters
    ----------
    input_shape : (H, W, C)
    num_classes : number of output classes
    l2_reg      : L2 regularization weight

    Returns
    -------
    keras.Model  (uncompiled)
    """
    reg = regularizers.l2(l2_reg)

    def conv_block(x, filters: int, pool: bool = True):
        """Double-conv block with BatchNorm and optional MaxPool."""
        x = layers.Conv2D(filters, (3, 3), padding="same",
                          kernel_regularizer=reg, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        x = layers.Conv2D(filters, (3, 3), padding="same",
                          kernel_regularizer=reg, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        if pool:
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Dropout(0.25)(x)
        return x

    inputs = keras.Input(shape=input_shape, name="input_image")

    x = conv_block(inputs, 32)    # 64×64 → 32×32
    x = conv_block(x,      64)    # 32×32 → 16×16
    x = conv_block(x,     128)    # 16×16 →  8×8
    x = conv_block(x,     256)    #  8×8  →  4×4

    x = layers.GlobalAveragePooling2D()(x)   # Better than Flatten for generalization

    x = layers.Dense(512, kernel_regularizer=reg, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)

    x = layers.Dense(256, kernel_regularizer=reg, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Custom_CNN")
    return model


def compile_cnn(model: keras.Model,
                lr: float = config.LEARNING_RATE) -> keras.Model:
    """Compile the CNN with Adam optimizer and categorical cross-entropy."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def get_cnn_callbacks(model_name: str = "custom_cnn") -> list:
    """Callbacks: early stopping, aggressive LR reduction, checkpoint."""
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=4,
            min_lr=1e-7, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=f"saved_models/{model_name}_best.keras",
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]


if __name__ == "__main__":
    model = build_custom_cnn()
    compile_cnn(model)
    model.summary()