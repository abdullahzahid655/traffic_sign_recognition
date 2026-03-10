#!/usr/bin/env python3
# ============================================================
# inspect_dataset.py  —  Peek inside your GTSDB folder
# ============================================================
#
# Run this FIRST to verify your dataset is readable before
# running prepare_gtsdb.py
#
# Usage:
#   python inspect_dataset.py
#   python inspect_dataset.py --src GTSDB_train_and_test
# ============================================================

import os
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="GTSDB_train_and_test")
    p.add_argument("--samples", type=int, default=6,
                   help="Number of sample images to visualise")
    return p.parse_args()


def find_dirs(src: Path):
    """Locate images and labels dirs, supporting uppercase/lowercase."""
    for prefix in ["Train", "train"]:
        imgs = src / prefix / "images"
        lbls = src / prefix / "labels"
        if imgs.exists():
            return imgs, lbls
    return None, None


def count_files(directory: Path, extensions: set) -> int:
    return sum(1 for f in directory.iterdir()
               if f.suffix.lower() in extensions) if directory.exists() else 0


def parse_yolo_line(line: str):
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        return int(parts[0]), *map(float, parts[1:5])
    except ValueError:
        return None


def inspect(src: Path, n_samples: int):
    img_dir, lbl_dir = find_dirs(src)

    print("\n" + "═"*58)
    print("  GTSDB Dataset Inspector")
    print("═"*58)

    # ── File counts ──────────────────────────────────────────
    IMG_EXT = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}
    n_images = count_files(img_dir, IMG_EXT) if img_dir else 0
    n_labels = count_files(lbl_dir, {".txt"}) if lbl_dir else 0

    print(f"\n  Source     : {src.resolve()}")
    print(f"  Images dir : {img_dir}   →  {n_images:,} images")
    print(f"  Labels dir : {lbl_dir}   →  {n_labels:,} label files")

    if n_images == 0:
        print("\n  [ERROR] No images found. Check your --src path.")
        return

    # ── Sample 1 label file raw ──────────────────────────────
    label_files = sorted(lbl_dir.glob("*.txt")) if lbl_dir else []
    if label_files:
        sample_lbl = label_files[0]
        print(f"\n  Sample label file : {sample_lbl.name}")
        with open(sample_lbl) as f:
            lines = f.readlines()
        for i, line in enumerate(lines[:5]):
            print(f"    line {i}: {line.rstrip()}")
        if len(lines) > 5:
            print(f"    ... ({len(lines)} total lines)")

    # ── Parse all labels → class distribution ───────────────
    class_counts  = defaultdict(int)
    total_boxes   = 0
    no_label      = 0
    boxes_per_img = []

    img_paths = sorted([p for p in img_dir.iterdir()
                        if p.suffix.lower() in IMG_EXT])

    for img_path in img_paths:
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            no_label += 1
            continue
        with open(lbl_path) as f:
            lines = [l for l in f if l.strip()]
        count = 0
        for line in lines:
            parsed = parse_yolo_line(line)
            if parsed:
                cls_id = parsed[0]
                class_counts[cls_id] += 1
                total_boxes += 1
                count += 1
        boxes_per_img.append(count)

    print(f"\n  ── Annotation Summary ──────────────────────")
    print(f"  Total bounding boxes  : {total_boxes:,}")
    print(f"  Images with labels    : {len(boxes_per_img):,}")
    print(f"  Images without labels : {no_label:,}")
    if boxes_per_img:
        print(f"  Avg boxes per image   : {np.mean(boxes_per_img):.2f}")
        print(f"  Max boxes per image   : {max(boxes_per_img)}")
    print(f"  Unique classes found  : {len(class_counts)}")

    print(f"\n  ── Class Distribution (sorted by count) ────")
    for cls_id, count in sorted(class_counts.items(),
                                key=lambda x: -x[1])[:20]:
        bar = "█" * min(40, int(count / max(class_counts.values()) * 40))
        print(f"    Class {cls_id:>3d} : {count:>5,}  {bar}")
    if len(class_counts) > 20:
        print(f"    ... ({len(class_counts) - 20} more classes)")

    # ── Visual sample: images with bounding boxes ────────────
    print(f"\n  ── Visualising {n_samples} sample images ───────────────")

    sample_imgs = img_paths[:n_samples]
    ncols = 3
    nrows = (n_samples + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4))
    if nrows == 1:
        axes = [axes]
    axes_flat = [ax for row in axes for ax in (row if hasattr(row, '__iter__') else [row])]

    for ax, img_path in zip(axes_flat, sample_imgs):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            ax.axis("off")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_bgr.shape[:2]

        ax.imshow(img_rgb)
        ax.set_title(img_path.name, fontsize=8)
        ax.axis("off")

        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            with open(lbl_path) as f:
                for line in f:
                    parsed = parse_yolo_line(line)
                    if not parsed:
                        continue
                    cls_id, cx, cy, bw, bh = parsed
                    x1 = (cx - bw/2) * w
                    y1 = (cy - bh/2) * h
                    rect = patches.Rectangle(
                        (x1, y1), bw*w, bh*h,
                        linewidth=2, edgecolor="lime", facecolor="none"
                    )
                    ax.add_patch(rect)
                    ax.text(x1, y1 - 4, f"cls {cls_id}",
                            color="lime", fontsize=8,
                            bbox=dict(facecolor="black", alpha=0.5, pad=1))

    for ax in axes_flat[len(sample_imgs):]:
        ax.axis("off")

    plt.suptitle("GTSDB Sample Images with Bounding Boxes",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = "results/gtsdb_inspection.png"
    os.makedirs("results", exist_ok=True)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"\n  Sample plot saved → {out_path}")

    # ── Ready check ──────────────────────────────────────────
    print("\n" + "═"*58)
    if total_boxes > 0 and n_images > 0:
        print("  ✓ Dataset looks valid — ready to convert!")
        print("  Run:  python prepare_gtsdb.py")
    else:
        print("  ✗ Issues found — check paths or label files above")
    print("═"*58 + "\n")


def main():
    args = parse_args()
    inspect(Path(args.src), args.samples)


if __name__ == "__main__":
    main()