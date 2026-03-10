#!/usr/bin/env python3
# ============================================================
# prepare_huggingface.py — Convert HuggingFace GTSRB dataset
#                          → classification folder structure
# ============================================================
#
# Usage:
#   python prepare_huggingface.py
#
# Output:
#   data/Train/0/  ... data/Train/42/   ← training images
#   data/Test.csv                        ← test manifest
#
# Then update config.py:
#   TRAIN_DIR = "data/Train"
#   TEST_CSV  = "data/Test.csv"
# ============================================================

import os
import csv
from pathlib import Path
from tqdm import tqdm

# ── Config ───────────────────────────────────────────────────
OUT_DIR    = Path("data")
TRAIN_OUT  = OUT_DIR / "Train"
TEST_CSV   = OUT_DIR / "Test.csv"
IMG_FORMAT = "png"


def save_dataset_split(split, out_dir: Path, desc: str):
    """Save all images from a HuggingFace split into class subfolders."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for idx, sample in enumerate(tqdm(split, desc=desc, unit="img")):
        img   = sample["image"]       # PIL Image
        label = int(sample["label"])

        # Create class subfolder
        class_dir = out_dir / str(label)
        class_dir.mkdir(exist_ok=True)

        filename  = f"{idx:06d}.{IMG_FORMAT}"
        save_path = class_dir / filename
        img.save(str(save_path))

        records.append({
            "Path":    f"{out_dir.name}/{label}/{filename}",
            "ClassId": label,
        })

    return records


def write_csv(records: list, csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Path", "ClassId"])
        writer.writeheader()
        writer.writerows(records)
    print(f"  ✓ Written {len(records):,} rows → {csv_path}")


def main():
    print("\n" + "═"*55)
    print("  HuggingFace GTSRB → Folder Converter")
    print("═"*55)

    print("\n[1/3] Loading dataset from HuggingFace cache...")
    from datasets import load_dataset
    ds = load_dataset("tanganke/gtsrb")
    print(f"  Available splits: {list(ds.keys())}")

    # ── Training split ────────────────────────────────────────
    print("\n[2/3] Saving training images...")
    train_split = ds["train"]
    save_dataset_split(train_split, TRAIN_OUT, desc="  Train")

    # ── Test split ────────────────────────────────────────────
    # Use 'test' split if available, otherwise use 'validation'
    print("\n[3/3] Saving test images + writing Test.csv...")
    test_key = "test" if "test" in ds else "validation"
    test_split = ds[test_key]
    test_records = []

    test_out = OUT_DIR / "Test"
    test_out.mkdir(parents=True, exist_ok=True)

    for idx, sample in enumerate(tqdm(test_split, desc="  Test", unit="img")):
        img   = sample["image"]
        label = int(sample["label"])

        class_dir = test_out / str(label)
        class_dir.mkdir(exist_ok=True)

        filename  = f"{idx:06d}.{IMG_FORMAT}"
        save_path = class_dir / filename
        img.save(str(save_path))

        test_records.append({
            "Path":    f"Test/{label}/{filename}",
            "ClassId": label,
        })

    write_csv(test_records, TEST_CSV)

    # ── Summary ───────────────────────────────────────────────
    n_classes = len(list(TRAIN_OUT.iterdir()))
    n_train   = sum(len(list(d.iterdir())) for d in TRAIN_OUT.iterdir() if d.is_dir())

    print(f"\n{'═'*55}")
    print(f"  DONE")
    print(f"  Training images : {n_train:,}")
    print(f"  Test images     : {len(test_records):,}")
    print(f"  Classes         : {n_classes}")
    print(f"{'═'*55}")


if __name__ == "__main__":
    main()