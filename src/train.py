#!/usr/bin/env python3
# ============================================================
# train.py — Main Training Script (Task 8: Traffic Sign Recognition)
# ============================================================
#
# Usage:
#   python train.py                    # Train both models
#   python train.py --model cnn        # Train custom CNN only
#   python train.py --model mobilenet  # Train MobileNetV2 only
#   python train.py --no-augment       # Disable augmentation
#   python train.py --no-clahe         # Disable CLAHE preprocessing
#
# Output:
#   saved_models/   — Best model checkpoints (.keras)
#   results/        — Training plots, confusion matrices, comparison charts
# ============================================================

import os
import sys
import argparse
import time
import numpy as np
import tensorflow as tf

# ── Reproducibility ─────────────────────────────────────────
import random
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

import config
from utils.data_loader  import prepare_datasets, get_augmentation_generator, get_standard_generator, compute_class_weights
from utils.visualizer   import (plot_class_distribution, plot_sample_images,
                                plot_training_history)
from utils.evaluator    import (evaluate_model, generate_evaluation_plots,
                                compare_models, per_class_accuracy)
from models.custom_cnn  import build_custom_cnn, compile_cnn, get_cnn_callbacks
from models.mobilenet_model import (build_mobilenet, compile_mobilenet,
                                    get_mobilenet_callbacks, train_with_fine_tuning)


def parse_args():
    p = argparse.ArgumentParser(description="Traffic Sign Recognition — Task 8")
    p.add_argument("--model", choices=["cnn", "mobilenet", "both"],
                   default="both", help="Which model(s) to train")
    p.add_argument("--no-augment", action="store_true",
                   help="Disable data augmentation")
    p.add_argument("--no-clahe", action="store_true",
                   help="Disable CLAHE preprocessing")
    p.add_argument("--epochs-cnn", type=int, default=config.EPOCHS_CNN)
    p.add_argument("--epochs-mobilenet", type=int, default=config.EPOCHS_MOBILENET)
    return p.parse_args()


def print_gpu_info():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            print(f"  [GPU] {gpu.name}")
        # Allow memory growth to avoid pre-allocating all VRAM
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("  [Device] No GPU found — running on CPU (training will be slower)")


def train_custom_cnn(data: dict, use_augmentation: bool = True,
                     epochs: int = config.EPOCHS_CNN):
    print(f"\n{'='*60}")
    print("  TRAINING: Custom CNN")
    print(f"{'='*60}")

    num_classes = data.get("num_classes", config.NUM_CLASSES)
    model = build_custom_cnn(num_classes=num_classes)
    compile_cnn(model)
    model.summary()

    aug_gen  = get_augmentation_generator() if use_augmentation else get_standard_generator()
    callbacks = get_cnn_callbacks("custom_cnn")

    class_weights = compute_class_weights(data["y_train"])

    # Warmup callback — start at LR/10, ramp to full LR over 5 epochs
    # Prevents the model collapsing to dominant class in early epochs
    target_lr = config.LEARNING_RATE
    warmup_epochs = 5

    class WarmupScheduler(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            if epoch < warmup_epochs:
                lr = target_lr * ((epoch + 1) / warmup_epochs)
                self.model.optimizer.learning_rate = lr
                print(f"  [Warmup] epoch {epoch+1}/{warmup_epochs}  lr={lr:.2e}")
            elif epoch == warmup_epochs:
                self.model.optimizer.learning_rate = target_lr

    import math
    steps = math.ceil(len(data["X_train"]) / config.BATCH_SIZE)
    start = time.time()
    history = model.fit(
        aug_gen.flow(data["X_train"], data["y_train_cat"],
                     batch_size=config.BATCH_SIZE, shuffle=True),
        steps_per_epoch=steps,
        validation_data=(data["X_val"], data["y_val_cat"]),
        epochs=epochs,
        callbacks=[WarmupScheduler()] + callbacks,
        class_weight=class_weights,
        verbose=1
    )
    elapsed = time.time() - start
    print(f"\n[CNN] Training completed in {elapsed/60:.1f} minutes")

    # Plots
    plot_training_history(history, model_name="Custom CNN",
                          save_path="results/training_history_cnn.png")

    return model, history


def train_mobilenet(data: dict, use_augmentation: bool = True,
                    epochs: int = config.EPOCHS_MOBILENET):
    print(f"\n{'='*60}")
    print("  TRAINING: MobileNetV2 (Transfer Learning)")
    print(f"{'='*60}")

    aug_gen = get_augmentation_generator() if use_augmentation else get_standard_generator()

    num_classes = data.get("num_classes", config.NUM_CLASSES)
    model_p1 = build_mobilenet(fine_tune=False, num_classes=num_classes)

    h1, model_p2, h2 = train_with_fine_tuning(
        model_p1,
        data["X_train"], data["y_train_cat"],
        data["X_val"],   data["y_val_cat"],
        aug_gen,
        epochs_p1=5,
        epochs_p2=epochs - 5,
        num_classes=num_classes
    )

    # Combined history for plotting
    class CombinedHistory:
        def __init__(self, h1, h2):
            self.history = {
                "accuracy":     h1.history["accuracy"]     + h2.history["accuracy"],
                "val_accuracy": h1.history["val_accuracy"] + h2.history["val_accuracy"],
                "loss":         h1.history["loss"]         + h2.history["loss"],
                "val_loss":     h1.history["val_loss"]     + h2.history["val_loss"],
            }

    combined = CombinedHistory(h1, h2)
    plot_training_history(combined, model_name="MobileNetV2",
                          save_path="results/training_history_mobilenet.png")

    return model_p2, combined


def main():
    args = parse_args()
    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("\n" + "═" * 60)
    print("  TASK 8 — TRAFFIC SIGN RECOGNITION (GTSRB)")
    print("═" * 60)
    print_gpu_info()

    # ── Load & Preprocess Data ─────────────────────────────────
    print("\n[Step 1/4] Loading and preprocessing dataset...")
    use_clahe = not args.no_clahe
    data = prepare_datasets(use_clahe=use_clahe)

    # ── EDA Plots ──────────────────────────────────────────────
    print("\n[Step 2/4] Generating dataset exploration plots...")
    plot_class_distribution(
        data["y_train"], title="Training Set Class Distribution",
        save_path="results/class_distribution.png"
    )
    plot_sample_images(
        data["X_train"], data["y_train"],
        n_classes=8, n_per_class=5,
        save_path="results/sample_images.png"
    )

    results_all = {}

    # ── Train Models ───────────────────────────────────────────
    print("\n[Step 3/4] Training models...")
    use_aug = not args.no_augment

    if args.model in ("cnn", "both"):
        cnn_model, cnn_history = train_custom_cnn(
            data, use_augmentation=use_aug, epochs=args.epochs_cnn
        )
        cnn_results = evaluate_model(
            cnn_model, data["X_test"], data["y_test_cat"], data["y_test"],
            model_name="Custom CNN"
        )
        generate_evaluation_plots(cnn_results, data["X_test"], data["y_test"])
        results_all["cnn"] = cnn_results

        # Per-class breakdown
        df_pc = per_class_accuracy(data["y_test"], cnn_results["y_pred"])
        df_pc.to_csv("results/per_class_accuracy_cnn.csv", index=False)

    if args.model in ("mobilenet", "both"):
        mn_model, mn_history = train_mobilenet(
            data, use_augmentation=use_aug, epochs=args.epochs_mobilenet
        )
        mn_results = evaluate_model(
            mn_model, data["X_test"], data["y_test_cat"], data["y_test"],
            model_name="MobileNetV2"
        )
        generate_evaluation_plots(mn_results, data["X_test"], data["y_test"])
        results_all["mobilenet"] = mn_results

        df_pc = per_class_accuracy(data["y_test"], mn_results["y_pred"])
        df_pc.to_csv("results/per_class_accuracy_mobilenet.csv", index=False)

    # ── Compare Models ─────────────────────────────────────────
    print("\n[Step 4/4] Comparing models and saving results...")
    if args.model == "both" and "cnn" in results_all and "mobilenet" in results_all:
        compare_models(results_all["cnn"], results_all["mobilenet"])

    print("\n" + "═" * 60)
    print("  TRAINING COMPLETE")
    print("  Results saved to: ./results/")
    print("  Models saved to:  ./saved_models/")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()