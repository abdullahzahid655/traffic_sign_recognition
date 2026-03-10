# ============================================================
# utils/data_loader.py — Dataset Loading & Preprocessing
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tqdm import tqdm
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

def compute_class_weights(y: np.ndarray) -> dict:
    """
    Compute balanced class weights to handle GTSRB imbalance.
    Classes with fewer samples get higher weight so the model
    doesn't ignore rare signs like Speed limit (20km/h).
    """
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    weight_dict = dict(zip(classes.tolist(), weights.tolist()))
    
    min_w = min(weight_dict.values())
    max_w = max(weight_dict.values())
    print(f"[DataLoader] Class weights — min: {min_w:.2f}  max: {max_w:.2f}  "
          f"(higher = rarer class gets more focus)")
    return weight_dict


def load_gtsrb_train(data_dir: str = config.TRAIN_DIR,
                     img_size: tuple = (config.IMG_HEIGHT, config.IMG_WIDTH)):
    IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}
    images, labels = [], []

    class_dirs = sorted(
        [p for p in Path(data_dir).iterdir()
         if p.is_dir() and p.name.isdigit()],
        key=lambda p: int(p.name)
    )

    if not class_dirs:
        raise FileNotFoundError(
            f"No class folders (0/, 1/, 2/ ...) found in '{data_dir}'.\n"
            "Run  python prepare_gtsdb.py  to generate them first."
        )

    for class_dir in tqdm(class_dirs, desc="Loading training data", unit="class"):
        label = int(class_dir.name)
        img_paths = [p for p in class_dir.iterdir()
                     if p.suffix.lower() in IMG_EXTENSIONS]
        for img_path in img_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, img_size, interpolation=cv2.INTER_CUBIC)
            images.append(img)
            labels.append(label)

    X = np.array(images, dtype=np.float32) / 255.0
    y = np.array(labels, dtype=np.int32)

    detected_classes = len(np.unique(y))
    print(f"[DataLoader] Loaded {len(X):,} training images "
          f"across {detected_classes} classes.")

    if detected_classes != config.NUM_CLASSES:
        print(f"[DataLoader]  config.NUM_CLASSES={config.NUM_CLASSES} but "
              f"detected {detected_classes} classes. "
              f"Update NUM_CLASSES in config.py to {detected_classes}.")

    return X, y


def load_gtsrb_test(test_csv: str = config.TEST_CSV,
                    img_size: tuple = (config.IMG_HEIGHT, config.IMG_WIDTH)):
    if not os.path.exists(test_csv):
        print(f"[DataLoader] Test.csv not found — will carve test split from training data.")
        return np.array([]), np.array([])

    df = pd.read_csv(test_csv)
    base_dir = os.path.dirname(test_csv)
    images, labels = [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading test data"):
        img_path = os.path.join(base_dir, row["Path"])
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, img_size, interpolation=cv2.INTER_CUBIC)
        images.append(img)
        labels.append(int(row["ClassId"]))

    X_test = np.array(images, dtype=np.float32) / 255.0
    y_test = np.array(labels, dtype=np.int32)
    print(f"[DataLoader] Loaded {len(X_test):,} test images.")
    return X_test, y_test


def apply_clahe(X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return X
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    result = np.empty_like(X)
    for i, img in enumerate(X):
        img_uint8 = (img * 255).astype(np.uint8)
        lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        result[i] = enhanced.astype(np.float32) / 255.0
    return result


def remove_singleton_classes(X: np.ndarray, y: np.ndarray,
                              min_samples: int = 2):
    """
    Drop any class that has fewer than min_samples images.
    These classes cannot be stratified-split and would break training.
    Prints a warning listing which classes were removed.
    """
    counts = Counter(y.tolist())
    bad_classes = [cls for cls, cnt in counts.items() if cnt < min_samples]

    if bad_classes:
        print(f"[DataLoader] WARNING: {len(bad_classes)} class(es) have fewer "
              f"than {min_samples} samples and will be excluded from training:")
        for cls in sorted(bad_classes):
            print(f"             Class {cls:>3d} — only {counts[cls]} image(s)")

        keep_mask = np.isin(y, bad_classes, invert=True)
        X = X[keep_mask]
        y = y[keep_mask]
        print(f"[DataLoader] Remaining: {len(X):,} images, "
              f"{len(np.unique(y))} classes.")

    return X, y


def split_data(X: np.ndarray, y: np.ndarray,
               val_split: float = config.VALIDATION_SPLIT,
               seed: int = config.RANDOM_SEED):
    """Stratified train/validation split. Singletons are removed first."""
    X, y = remove_singleton_classes(X, y, min_samples=2)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=val_split,
        random_state=seed,
        stratify=y
    )
    print(f"[DataLoader] Train: {len(X_train):,} | Val: {len(X_val):,}")
    return X_train, X_val, y_train, y_val


def get_augmentation_generator() -> ImageDataGenerator:
    return ImageDataGenerator(**config.AUGMENTATION)


def get_standard_generator() -> ImageDataGenerator:
    return ImageDataGenerator()


def prepare_datasets(use_clahe: bool = True):
    """
    Full pipeline: Load -> (optional CLAHE) -> Split -> One-hot encode.
    Handles missing Test.csv and singleton classes automatically.
    """
    X, y = load_gtsrb_train()
    X_test, y_test = load_gtsrb_test()

    # Fallback: no Test.csv -> carve a test split before doing anything else
    if len(X_test) == 0:
        print("[DataLoader] Splitting 15% of training data as held-out test set.")
        # Remove singletons before the first split too
        X, y = remove_singleton_classes(X, y, min_samples=2)
        X, X_test, y, y_test = train_test_split(
            X, y, test_size=0.15, random_state=config.RANDOM_SEED, stratify=y
        )

    if use_clahe:
        print("[DataLoader] Applying CLAHE preprocessing...")
        X      = apply_clahe(X)
        X_test = apply_clahe(X_test)

    X_train, X_val, y_train, y_val = split_data(X, y)

    # Derive num_classes from the GLOBAL max label across train + test.
    # Critical: test CSV may contain class IDs higher than any training label.
    all_labels  = np.concatenate([y_train, y_val, y_test])
    num_classes = int(all_labels.max()) + 1

    print(f"[DataLoader] num_classes set to {num_classes} "
          f"(max label across all splits={all_labels.max()}, "
          f"unique train classes={len(np.unique(y))})")

    y_train_cat = to_categorical(y_train, num_classes)
    y_val_cat   = to_categorical(y_val,   num_classes)
    y_test_cat  = to_categorical(y_test,  num_classes)

    print(f"[DataLoader] Ready | "
          f"Train={len(X_train):,}  Val={len(X_val):,}  Test={len(X_test):,}")

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "y_train_cat": y_train_cat,
        "y_val_cat":   y_val_cat,
        "y_test_cat":  y_test_cat,
        "num_classes": num_classes,
    }