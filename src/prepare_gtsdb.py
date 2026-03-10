#!/usr/bin/env python3
# ============================================================
# prepare_gtsdb.py  —  GTSDB YOLO  →  Classification Dataset
# ============================================================
#
# What this script does
# ─────────────────────
# 1. Reads every image in  GTSDB_train_and_test/Train/images/
# 2. Reads its matching    GTSDB_train_and_test/Train/labels/<name>.txt
#    (YOLO format: class_id  cx  cy  w  h   — all values 0–1 normalised)
# 3. Converts each bounding box → pixel coordinates
# 4. Crops the sign patch from the image
# 5. Saves the crop to    cropped_dataset/Train/<class_id>/<filename>
#    (same folder structure the rest of Task 8 already expects)
# 6. Repeats for the Test split and writes a  Test.csv  manifest
#
# Usage
# ─────
#   python prepare_gtsdb.py
#   python prepare_gtsdb.py --src  path/to/GTSDB_train_and_test
#   python prepare_gtsdb.py --out  path/to/cropped_dataset
#   python prepare_gtsdb.py --pad  0.10     # add 10% padding around crops
#   python prepare_gtsdb.py --min-size 20   # discard crops smaller than 20px
#   python prepare_gtsdb.py --dry-run       # stats only, write nothing
#
# After running, update config.py:
#   TRAIN_DIR = "cropped_dataset/Train"
#   TEST_CSV  = "cropped_dataset/Test.csv"
# ============================================================

import os
import argparse
import csv
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


# ── Helpers ─────────────────────────────────────────────────

def yolo_to_pixels(cx, cy, w, h, img_w, img_h):
    """
    Convert YOLO normalised box to absolute pixel coordinates.

    Returns (x1, y1, x2, y2) clipped to image boundaries.
    """
    box_w = w  * img_w
    box_h = h  * img_h
    x1    = int(cx * img_w - box_w / 2)
    y1    = int(cy * img_h - box_h / 2)
    x2    = int(cx * img_w + box_w / 2)
    y2    = int(cy * img_h + box_h / 2)

    # Clip to image boundaries
    x1 = max(0, x1);  y1 = max(0, y1)
    x2 = min(img_w, x2);  y2 = min(img_h, y2)
    return x1, y1, x2, y2


def add_padding(x1, y1, x2, y2, img_w, img_h, pad_frac: float):
    """Expand box by pad_frac of the box's own size on each side."""
    pw = int((x2 - x1) * pad_frac)
    ph = int((y2 - y1) * pad_frac)
    x1 = max(0, x1 - pw);  y1 = max(0, y1 - ph)
    x2 = min(img_w, x2 + pw);  y2 = min(img_h, y2 + ph)
    return x1, y1, x2, y2


def parse_label_file(label_path: Path):
    """
    Parse a YOLO label file.

    Returns list of (class_id, cx, cy, w, h) tuples.
    Lines that are malformed or empty are skipped.
    """
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                boxes.append((cls, cx, cy, w, h))
            except ValueError:
                continue
    return boxes


# ── Core processing ─────────────────────────────────────────

def process_split(images_dir: Path,
                  labels_dir: Path,
                  out_dir: Path,
                  pad_frac: float,
                  min_size: int,
                  dry_run: bool,
                  split_name: str = "Train"):
    """
    Crop all annotated signs from one split (Train or Test).

    Returns
    -------
    records : list of dicts  — used to write Test.csv
    stats   : dict           — counters for the final report
    """
    img_extensions = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}
    image_paths = sorted([
        p for p in images_dir.iterdir()
        if p.suffix.lower() in img_extensions
    ])

    if not image_paths:
        print(f"  [WARN] No images found in {images_dir}")
        return [], {}

    records     = []            # for Test.csv
    stats       = defaultdict(int)
    class_dirs  = {}            # cache of created output dirs

    print(f"\n  Processing {split_name}: {len(image_paths):,} images")
    print(f"  Labels directory : {labels_dir}")
    print(f"  Output directory : {out_dir}")

    for img_path in tqdm(image_paths, desc=f"  Cropping {split_name}", unit="img"):
        label_path = labels_dir / (img_path.stem + ".txt")
        boxes = parse_label_file(label_path)

        if not boxes:
            stats["images_no_label"] += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            stats["images_unreadable"] += 1
            continue

        img_h, img_w = img.shape[:2]
        stats["images_processed"] += 1

        for idx, (cls_id, cx, cy, w, h) in enumerate(boxes):
            x1, y1, x2, y2 = yolo_to_pixels(cx, cy, w, h, img_w, img_h)

            if pad_frac > 0:
                x1, y1, x2, y2 = add_padding(x1, y1, x2, y2,
                                              img_w, img_h, pad_frac)

            crop_w = x2 - x1
            crop_h = y2 - y1

            # Skip degenerate boxes
            if crop_w < min_size or crop_h < min_size:
                stats["crops_skipped_too_small"] += 1
                continue

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                stats["crops_skipped_empty"] += 1
                continue

            # Build output path: <out_dir>/<class_id>/<stem>_<idx>.png
            if not dry_run:
                class_out = out_dir / str(cls_id)
                if cls_id not in class_dirs:
                    class_out.mkdir(parents=True, exist_ok=True)
                    class_dirs[cls_id] = class_out

                out_filename = f"{img_path.stem}_{idx:03d}.png"
                out_path = class_dirs[cls_id] / out_filename
                cv2.imwrite(str(out_path), crop)

                # Record for Test.csv (relative path from dataset root)
                records.append({
                    "Path":     f"Test/{cls_id}/{out_filename}",
                    "ClassId":  cls_id,
                    "Width":    crop_w,
                    "Height":   crop_h,
                    "Source":   img_path.name,
                })

            stats["crops_saved"]   += 1
            stats[f"class_{cls_id}"] += 1

    return records, dict(stats)


def write_test_csv(records: list, csv_path: Path):
    """Write a Test.csv manifest (same schema as GTSRB Test.csv)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Path", "ClassId",
                                               "Width", "Height", "Source"])
        writer.writeheader()
        writer.writerows(records)
    print(f"\n  ✓ Test.csv written  →  {csv_path}  ({len(records):,} rows)")


def print_report(train_stats: dict, test_stats: dict,
                 out_dir: Path, num_classes: int):
    """Print a structured summary."""
    sep = "═" * 58

    print(f"\n{sep}")
    print("  CONVERSION COMPLETE — SUMMARY")
    print(sep)

    for split, stats in [("Train", train_stats), ("Test", test_stats)]:
        print(f"\n  {split} split:")
        print(f"    Images processed    : {stats.get('images_processed', 0):>6,}")
        print(f"    Images no label     : {stats.get('images_no_label', 0):>6,}")
        print(f"    Images unreadable   : {stats.get('images_unreadable', 0):>6,}")
        print(f"    Crops saved         : {stats.get('crops_saved', 0):>6,}")
        print(f"    Crops too small     : {stats.get('crops_skipped_too_small', 0):>6,}")

    # Class distribution
    print(f"\n  Classes found : {num_classes}")
    print(f"\n  {'Class ID':<10} {'Crops (Train)':>14}")
    print(f"  {'-'*26}")
    class_counts = {k.replace('class_', ''): v
                    for k, v in train_stats.items()
                    if k.startswith('class_')}
    for cls in sorted(class_counts, key=lambda x: int(x)):
        print(f"  {cls:<10} {class_counts[cls]:>14,}")

    print(f"\n{sep}")
    print("  NEXT STEPS")
    print(sep)
    print(f"""
  1. Open  config.py  and update these two lines:

       TRAIN_DIR = "{out_dir}/Train"
       TEST_CSV  = "{out_dir}/Test.csv"

  2. Run training:
       python train.py

  3. That's it — all other code works unchanged.
""")


# ── Entry point ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Convert GTSDB YOLO dataset → classification crop folders"
    )
    p.add_argument(
        "--src", default="GTSDB_train_and_test",
        help="Root of the downloaded GTSDB folder (default: GTSDB_train_and_test)"
    )
    p.add_argument(
        "--out", default="cropped_dataset",
        help="Where to save the cropped classification dataset (default: cropped_dataset)"
    )
    p.add_argument(
        "--pad", type=float, default=0.05,
        help="Fractional padding added around each crop, e.g. 0.05 = 5%% (default: 0.05)"
    )
    p.add_argument(
        "--min-size", type=int, default=16,
        help="Minimum crop width AND height in pixels — smaller crops are discarded (default: 16)"
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Print statistics only — do not write any files"
    )
    return p.parse_args()


def main():
    args = parse_args()

    src = Path(args.src)
    out = Path(args.out)

    # ── Resolve source directories ───────────────────────────
    train_images = src / "Train" / "images"
    train_labels = src / "Train" / "labels"
    test_images  = src / "Test"  / "images"
    test_labels  = src / "Test"  / "labels"

    # Fallback: some releases use lowercase
    if not train_images.exists():
        train_images = src / "train" / "images"
        train_labels = src / "train" / "labels"
    if not test_images.exists():
        test_images  = src / "test"  / "images"
        test_labels  = src / "test"  / "labels"

    # Validate
    missing = [d for d in [train_images, train_labels] if not d.exists()]
    if missing:
        print("\n[ERROR] Could not find the following directories:")
        for m in missing:
            print(f"  ✗  {m}")
        print(f"""
  Make sure --src points to the folder that contains Train/ and Test/.
  Expected structure:
    GTSDB_train_and_test/
    ├── Train/
    │   ├── images/   ← .jpg / .png files
    │   └── labels/   ← matching .txt files (YOLO format)
    └── Test/
        ├── images/
        └── labels/
""")
        raise SystemExit(1)

    print("\n" + "═" * 58)
    print("  GTSDB → Classification Crop Converter")
    print("═" * 58)
    print(f"  Source  : {src.resolve()}")
    print(f"  Output  : {out.resolve()}")
    print(f"  Padding : {args.pad*100:.0f}%")
    print(f"  Min size: {args.min_size} px")
    print(f"  Dry run : {args.dry_run}")

    # ── Process Train ────────────────────────────────────────
    train_out = out / "Train"
    _, train_stats = process_split(
        images_dir = train_images,
        labels_dir = train_labels,
        out_dir    = train_out,
        pad_frac   = args.pad,
        min_size   = args.min_size,
        dry_run    = args.dry_run,
        split_name = "Train"
    )

    # ── Process Test ─────────────────────────────────────────
    test_stats = {}
    test_records = []

    if test_images.exists() and test_labels.exists():
        test_out = out / "Test"
        test_records, test_stats = process_split(
            images_dir = test_images,
            labels_dir = test_labels,
            out_dir    = test_out,
            pad_frac   = args.pad,
            min_size   = args.min_size,
            dry_run    = args.dry_run,
            split_name = "Test"
        )
        if not args.dry_run and test_records:
            write_test_csv(test_records, out / "Test.csv")
    else:
        print("\n  [INFO] No Test split found — skipping Test.csv generation")
        print("         You can use --val split from Train for evaluation instead")

    # ── Report ───────────────────────────────────────────────
    num_classes = len([k for k in train_stats if k.startswith("class_")])
    print_report(train_stats, test_stats, out, num_classes)


if __name__ == "__main__":
    main()