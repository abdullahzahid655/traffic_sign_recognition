#!/usr/bin/env python3
# ============================================================
# predict.py — Single Image / Batch Inference
# ============================================================
#
# Usage:
#   python predict.py --image path/to/sign.png
#   python predict.py --image path/to/sign.png --model mobilenet
#   python predict.py --folder path/to/images/ --top-k 3
# ============================================================

import os
import argparse
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import config


def load_model(model_type: str = "cnn") -> tf.keras.Model:
    paths = {
        "cnn":       "saved_models/custom_cnn_best.keras",
        "mobilenet": "saved_models/mobilenet_phase2_best.keras",
    }
    path = paths.get(model_type)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at '{path}'. "
            f"Run `python train.py --model {model_type}` first."
        )
    model = tf.keras.models.load_model(path)
    print(f"[Predict] Loaded model: {path}")
    return model


def preprocess_image(image_path: str,
                     img_size: tuple = (config.IMG_HEIGHT, config.IMG_WIDTH)) -> np.ndarray:
    """Load, resize, normalize a single image."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size, interpolation=cv2.INTER_CUBIC)
    return img.astype(np.float32) / 255.0


def predict_image(model, image_path: str, top_k: int = 5) -> dict:
    """Run inference on a single image. Returns top-k predictions."""
    img = preprocess_image(image_path)
    X   = np.expand_dims(img, axis=0)          # (1, H, W, C)
    probs = model.predict(X, verbose=0)[0]      # (num_classes,)

    top_indices = np.argsort(probs)[::-1][:top_k]
    predictions = [
        {
            "rank":        i + 1,
            "class_id":    int(idx),
            "class_name":  config.CLASS_NAMES[idx],
            "confidence":  float(probs[idx])
        }
        for i, idx in enumerate(top_indices)
    ]
    return {"image_path": image_path, "predictions": predictions, "image": img}


def visualize_prediction(result: dict, save_path: str = None):
    """Display the image and a bar chart of top-k predictions."""
    preds = result["predictions"]
    img   = result["image"]

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(13, 5))

    # ── Image ──────────────────────────────────────────────────
    ax_img.imshow(img)
    ax_img.axis("off")
    top_class = preds[0]["class_name"]
    top_conf  = preds[0]["confidence"]
    ax_img.set_title(f"Prediction: {top_class}\nConfidence: {top_conf*100:.1f}%",
                     fontsize=12, fontweight="bold",
                     color="green" if top_conf > 0.80 else "orange")

    # ── Confidence Bar Chart ───────────────────────────────────
    names  = [f"[{p['class_id']}] {p['class_name'][:25]}" for p in preds]
    confs  = [p["confidence"] * 100 for p in preds]
    colors = ["#4CAF50" if i == 0 else "#90CAF9" for i in range(len(preds))]

    bars = ax_bar.barh(names[::-1], confs[::-1], color=colors[::-1],
                       edgecolor="white", height=0.6)
    for bar, conf in zip(bars, confs[::-1]):
        ax_bar.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{conf:.1f}%", va="center", fontsize=10)

    ax_bar.set_xlabel("Confidence (%)", fontsize=11)
    ax_bar.set_title("Top-K Predictions", fontsize=12, fontweight="bold")
    ax_bar.set_xlim(0, 110)
    ax_bar.grid(axis="x", alpha=0.3)

    plt.suptitle("Traffic Sign Recognition", fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


def predict_folder(model, folder_path: str, top_k: int = 1,
                   save_dir: str = "results/predictions"):
    """Run inference on all images in a folder."""
    os.makedirs(save_dir, exist_ok=True)
    supported = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}
    image_paths = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in supported
    ]
    print(f"[Predict] Found {len(image_paths)} images in '{folder_path}'")

    results = []
    for path in image_paths:
        try:
            res = predict_image(model, path, top_k=top_k)
            results.append(res)
            top = res["predictions"][0]
            print(f"  {os.path.basename(path):<30} → "
                  f"[{top['class_id']:02d}] {top['class_name']:<35} "
                  f"({top['confidence']*100:.1f}%)")
        except Exception as e:
            print(f"  [ERROR] {os.path.basename(path)}: {e}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Traffic Sign — Inference")
    parser.add_argument("--image",  type=str, help="Path to a single image")
    parser.add_argument("--folder", type=str, help="Path to folder of images")
    parser.add_argument("--model",  type=str, default="cnn",
                        choices=["cnn", "mobilenet"])
    parser.add_argument("--top-k",  type=int, default=5)
    args = parser.parse_args()

    model = load_model(args.model)

    if args.image:
        result = predict_image(model, args.image, top_k=args.top_k)
        print(f"\nTop-{args.top_k} Predictions for: {args.image}")
        for p in result["predictions"]:
            print(f"  #{p['rank']}  [{p['class_id']:02d}] {p['class_name']:<40} "
                  f"{p['confidence']*100:.2f}%")
        visualize_prediction(result)

    elif args.folder:
        predict_folder(model, args.folder, top_k=args.top_k)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
