#!/usr/bin/env python3
# ============================================================
# setup_dataset.py — Download & organize GTSRB from Kaggle
# ============================================================
#
# Prerequisites:
#   1. Install Kaggle CLI:  pip install kaggle
#   2. Place your kaggle.json in ~/.kaggle/kaggle.json
#      (Download from https://www.kaggle.com/account)
#   3. Run: python setup_dataset.py
#
# Dataset: https://www.kaggle.com/datasets/meowmeowmeowmeow/gtsrb-german-traffic-sign
# ============================================================

import os
import zipfile
import shutil
import subprocess
import sys


KAGGLE_DATASET = "meowmeowmeowmeow/gtsrb-german-traffic-sign"
DATA_DIR       = "data/GTSRB"
DOWNLOAD_DIR   = "data/downloads"


def check_kaggle():
    try:
        import kaggle
        print("[Setup] ✓ Kaggle package found")
    except ImportError:
        print("[Setup] ✗ kaggle not installed. Run: pip install kaggle")
        sys.exit(1)

    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        print(f"[Setup] ✗ Kaggle credentials not found at {kaggle_json}")
        print("        Download from https://www.kaggle.com/account → API → Create Token")
        sys.exit(1)
    print("[Setup] ✓ Kaggle credentials found")


def download_dataset():
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    print(f"\n[Setup] Downloading GTSRB dataset from Kaggle...")
    print(f"        Dataset: {KAGGLE_DATASET}")
    print(f"        This may take a few minutes (~330 MB)...\n")

    cmd = [
        "kaggle", "datasets", "download",
        "-d", KAGGLE_DATASET,
        "-p", DOWNLOAD_DIR,
        "--unzip"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[Setup] ✗ Download failed:\n{result.stderr}")
        sys.exit(1)
    print("[Setup] ✓ Download complete")


def organize_dataset():
    """Move files to the expected directory structure."""
    os.makedirs(DATA_DIR, exist_ok=True)

    # Move Train folder
    for folder_name in ["Train", "train"]:
        src = os.path.join(DOWNLOAD_DIR, folder_name)
        dst = os.path.join(DATA_DIR, "Train")
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"[Setup] ✓ Moved Train/ → {dst}")
            break

    # Move Test.csv
    for name in ["Test.csv", "test.csv"]:
        src = os.path.join(DOWNLOAD_DIR, name)
        dst = os.path.join(DATA_DIR, "Test.csv")
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"[Setup] ✓ Moved Test.csv → {dst}")
            break

    # Move Meta.csv if present
    for name in ["Meta.csv", "meta.csv"]:
        src = os.path.join(DOWNLOAD_DIR, name)
        dst = os.path.join(DATA_DIR, "Meta.csv")
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
            print(f"[Setup] ✓ Moved Meta.csv → {dst}")
            break


def verify_dataset():
    """Verify expected structure exists."""
    train_dir = os.path.join(DATA_DIR, "Train")
    test_csv  = os.path.join(DATA_DIR, "Test.csv")

    errors = []
    if not os.path.isdir(train_dir):
        errors.append(f"  Missing: {train_dir}/")
    if not os.path.isfile(test_csv):
        errors.append(f"  Missing: {test_csv}")

    if errors:
        print("\n[Setup] ✗ Dataset structure is incomplete:")
        for e in errors:
            print(e)
        print("\n  Expected structure:")
        print("    data/GTSRB/")
        print("    ├── Train/")
        print("    │   ├── 0/   (images for class 0)")
        print("    │   ├── 1/   ...")
        print("    │   └── 42/  (images for class 42)")
        print("    └── Test.csv")
        sys.exit(1)

    # Count classes
    n_classes = len([d for d in os.listdir(train_dir)
                     if os.path.isdir(os.path.join(train_dir, d))])
    n_images  = sum(
        len(files)
        for _, _, files in os.walk(train_dir)
    )
    print(f"\n[Setup] ✓ Dataset verified")
    print(f"         Classes : {n_classes}")
    print(f"         Images  : {n_images:,}")


def main():
    print("=" * 55)
    print("  GTSRB Dataset Setup")
    print("=" * 55)

    check_kaggle()
    download_dataset()
    organize_dataset()
    verify_dataset()

    print("\n[Setup] ✓ All done! You can now run:")
    print("         python train.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
