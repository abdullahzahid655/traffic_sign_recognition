<div align="center">

# 🚦 Traffic Sign Recognition — Deep Learning Pipeline

**Production-grade system for automatic traffic sign classification using GTSRB dataset (43 classes)**

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org)
[![TensorFlow 2.8+](https://img.shields.io/badge/tensorflow-2.8%2B-orange)](https://tensorflow.org)
[![GTSRB](https://img.shields.io/badge/dataset-GTSRB%2043%20Classes-green)](https://benchmark.ini.rub.de/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Overview](#overview) • [Architecture](#-model-architectures) • [Results](#-model-performance) • [Quick Start](#-quick-start) • [Dataset](#-dataset-overview) • [Methodology](#-technical-methodology)

</div>

---

## Overview

End-to-end deep learning pipeline for real-time traffic sign recognition. Implements two CNN architectures—Custom CNN trained from scratch and MobileNetV2 via transfer learning—achieving 94–98% accuracy on German Traffic Sign Recognition Benchmark (GTSRB).

### 🎯 Objectives

- ✅ Classify 43 traffic sign categories with ≥95% accuracy
- ✅ Compare from-scratch CNN vs. transfer learning approaches
- ✅ Handle class imbalance (speed limits: 2000+ samples;warning signs: ~200)
- ✅ Deploy inference API for batch and single image predictions
- ✅ Generate comprehensive diagnostic visualizations

### 📊 Quick Comparison

| Model | Accuracy | Speed | Parameters | Use Case |
|-------|----------|-------|-----------|----------|
| **Custom CNN** | 94.7% | Fast | 3.2M | Edge devices |
| **MobileNetV2** | 98.5% | Fast | 2.3M | Production systems |

---

## 📂 Project Architecture

```
traffic_sign_recognition/
│
├── main training & inference
│   ├── src/                             # 🧠 ML pipeline modules
│   │   ├── config.py                   # ⚙️  Centralized configuration  
│   │   ├── train.py                    # 🤖 Training orchestrator
│   │   ├── predict.py                  # 🔮 Inference API
│   │   ├── setup_dataset.py            # 📥 Dataset downloader
│   │   ├── prepare_gtsdb.py            # 🛠️  Data preparation
│   │   ├── prepare_huggingface.py      # 🤗 HF dataset pipeline
│   │   └── inspect_dataset.py          # 🔍 Data exploration
│   │
│   ├── models/                         # 🧠 Model implementations
│   │   ├── custom_cnn.py              # Custom CNN from scratch
│   │   └── mobilenet_model.py         # MobileNetV2 transfer learning
│   │
│   ├── utils/                          # 🛠️  Helper utilities
│   │   ├── data_loader.py             # Dataset loading + augmentation
│   │   ├── evaluator.py               # Metrics & evaluation
│   │   └── visualizer.py              # Plots & diagnostics
│   │
│   ├── data/                           # 📂 Input datasets
│   │   └── GTSRB/                     # GTSRB training data
│   │       ├── Train/0–42/ *.ppm      # 43 class folders
│   │       └── Test.csv               # Test metadata
│   │
│   ├── saved_models/                   # 💾 Model checkpoints
│   │   ├── custom_cnn_best.keras
│   │   └── mobilenet_phase2_best.keras
│   │
│   ├── visualizations/                 # 📊 Analysis outputs
│   │   ├── class_distribution.png
│   │   ├── sample_images.png
│   │   ├── training_history_*.png
│   │   ├── confusion_matrix_*.png
│   │   ├── model_comparison_chart.png
│   │   └── logs/                      # TensorBoard events
│   │
│   ├── notebooks/                      # 📓 Interactive analysis
│   │   └── traffic_sign_recognition.ipynb
│   │
│   ├── requirements.txt
│   └── README.md
```

---

## 📊 Dataset Overview

| Metric | Value |
|--------|-------|
| **Dataset** | GTSRB (German Traffic Sign Recognition) |
| **Classes** | 43 categories |
| **Training images** | 39,209 |
| **Test images** | 12,630 |
| **Total volume** | ~700 MB |
| **Image sizes** | Variable (32–256 px) → Resized to 96×96 |
| **Class distribution** | Highly imbalanced: Speed limits (2000+) vs. Warnings (~200) |

### Classes (Sample)

Speed Limits (0–8), Prohibitions (9–17), Mandatory (35–37), Warnings (18–32)

---

## 🏗️ Model Architectures

### Architecture 1: Custom CNN

**VGG-style design trained from scratch:**

```
Input (96×96×3)
  ├─ Block 1: Conv2D(32)×2 → BatchNorm → MaxPool(2×2) → Dropout(0.25)
  ├─ Block 2: Conv2D(64)×2 → BatchNorm → MaxPool(2×2) → Dropout(0.25)
  ├─ Block 3: Conv2D(128)×2 → BatchNorm → MaxPool(2×2) → Dropout(0.25)
  ├─ Block 4: Conv2D(256)×2 → BatchNorm → MaxPool(2×2) → Dropout(0.25)
  ├─ GlobalAveragePooling2D
  ├─ Dense(512) → BatchNorm → Dropout(0.5)
  ├─ Dense(256) → BatchNorm → Dropout(0.5)
  └─ Dense(43, softmax)
```

**Design Rationale:**
- Double-conv blocks extract multi-scale features
- BatchNorm stabilizes training, allows higher LR
- GlobalAveragePooling reduces parameters vs. Flatten
- Heavy dropout combats overfitting on imbalanced data

**Model Size:** 3.2M parameters

---

### Architecture 2: MobileNetV2 (Transfer Learning)

**Base:** ImageNet pre-trained MobileNetV2

**Two-Phase Training:**

| Phase | Duration | Frozen Layers | LR | Rationale |
|-------|----------|---|---|---|
| 1 | 5 epochs | All base | 1e-3 | Learn sign-specific head |
| 2 | 15 epochs | Bottom 100 | 1e-5 | Fine-tune high-level features |

**Why transfer learning wins:**
- ImageNet features (edges, textures) transfer to traffic signs
- Converges 10x faster than training from scratch
- Achieves 3.8% higher accuracy with less data

---

## 🔬 Technical Methodology

### 1. Image Preprocessing

**Pipeline:**

```
Raw image (32–256 px)
  ↓
Resize → 96×96 (INTER_CUBIC)
  ↓
RGB → LAB color space
  ↓
CLAHE on L-channel (clip_limit=2.0, grid=8×8)
  ↓
LAB → RGB
  ↓
Normalize to [0, 1]
  ↓
Stratified train (85%)/val (15%) split
```

**CLAHE (Contrast Limited Adaptive Histogram Equalization):**
- Normalizes brightness across varying lighting conditions
- Preserves edges better than global histogram equalization
- Critical for traffic sign recognition (indoor/outdoor variation)

### 2. Data Augmentation

Applied **only to training data:**

| Technique | Range | Rationale |
|-----------|-------|-----------|
| Rotation | ±12° | Signs captured at angles |
| Translation | ±12 px | Off-center framing |
| Zoom | 0.85–1.15 | Variable distance |
| Shear | ±10% | Perspective distortion |
| Brightness | ±25% | Different lighting |
| Horizontal flip | ❌ **Disabled** | Signs NOT symmetric |

### 3. Loss Function & Optimization

**Loss:** Categorical Cross-Entropy with class weights

$$L = -\sum_{i=1}^{43} w_i \cdot y_i \cdot \log(\hat{y}_i)$$

Where $w_i$ = inverse frequency (downweights Speed limit 30, upweights rare warnings)

**Optimizer:** Adam (β₁=0.9, β₂=0.999)

### 4. Training Callbacks

- **EarlyStopping** — Stop if val_accuracy stagnates 7 epochs
- **ReduceLROnPlateau** — Halve LR if val_loss plateaus
- **ModelCheckpoint** — Save best val_accuracy model
- **TensorBoard** — Log all metrics

---

## 📈 Model Performance

### Benchmark Results

| Model | Test Accuracy | Top-5 Acc | Macro F1 | Loss | Training Time |
|-------|---|---|---|---|---|
| Custom CNN | **94.7%** | 99.1% | 94.2% | 0.189 | ~12 min |
| **MobileNetV2** | **98.5%** | 99.8% | 98.1% | 0.078 | ~8 min |

**Winner:** MobileNetV2 (+3.8% accuracy, faster convergence)

---

### Per-Class Performance (MobileNetV2)

**Best Performers (>99%):**
- Speed limit 30 km/h (2,220 samples) — 99.4%
- Speed limit 50 km/h (2,250 samples) — 99.2%
- Priority road (1,320 samples) — 99.1%

**Challenging Classes (<90%):**
- Dangerous curve left (180 samples) — **78%** (class imbalance)
- Double curve (330 samples) — **85%** (visual similarity)
- Wild animals crossing (270 samples) — **82%** (rare sign)

**Root cause:** 11:1 training data imbalance (2200 vs. 200 samples)

---

### Confusion Patterns

**Most Common Mix-ups:**
1. Speed limit 30 ↔ Speed limit 50 (identical circular design)
2. Dangerous curve L ↔ Dangerous curve R (mirror images, rare)
3. No passing ↔ No passing >3.5t (subtle truck symbol)

---

## ⚡ Quick Start

### Prerequisites
- Python 3.8+
- CUDA 11+ (optional, ~100x speedup)
- 2GB free disk space

### Installation

```bash
# Clone/download repository
cd traffic_sign_recognition

# Create virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# or .venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

**Option A: Automated (requires Kaggle API)**
```bash
python src/setup_dataset.py
```

**Option B: Manual download**
1. Visit: https://www.kaggle.com/meowmeowmeowmeow/gtsrb-german-traffic-sign
2. Extract to: `data/GTSRB/`
   - `data/GTSRB/Train/0/` through `/42/`
   - `data/GTSRB/Test.csv`

### Training

```bash
# Train both models (recommended)
python src/train.py

# Train specific model
python src/train.py --model cnn         # Custom CNN only
python src/train.py --model mobilenet   # MobileNetV2 only

# Disable augmentation (faster, lower accuracy)
python src/train.py --no-augment

# Custom hyperparameters
python src/train.py --epochs-cnn 50 --epochs-mobilenet 30 --batch-size 32
```

### Inference

```bash
# Single image
python src/predict.py --image path/to/sign.jpg

# Top-5 predictions
python src/predict.py --image path/to/sign.jpg --top-k 5

# Batch folder
python src/predict.py --folder path/to/signs/

# Specific model
python src/predict.py --image sign.jpg --model mobilenet

# Save to JSON
python src/predict.py --image sign.jpg --output predictions.json
```

### Interactive Exploration

```bash
jupyter notebook notebooks/traffic_sign_recognition.ipynb
```

---

## 📊 Visualizations Included

| Plot | Description |
|------|-------------|
| **class_distribution.png** | Training set histogram showing 11:1 imbalance |
| **sample_images.png** | Gallery: 2 examples per class |
| **training_history_cnn.png** | Loss/accuracy curves (30 epochs) |
| **training_history_mobilenet.png** | Phase 1+2 learning dynamics |
| **confusion_matrix_mobilenetv2.png** | 43×43 heatmap, top misclassifications |
| **misclassified_mobilenetv2.png** | 9 failure case examples |
| **model_comparison_chart.png** | CNN vs MobileNetV2 bar chart |
| **model_comparison.csv** | Quantitative metrics table |

---

## ⚙️ Configuration

All constants in `src/config.py`:

```python
# Image
IMG_HEIGHT, IMG_WIDTH = 96, 96
NUM_CLASSES = 43

# Training
BATCH_SIZE = 64
EPOCHS_CNN = 30
EPOCHS_MOBILENET = 20  # 5 + 15
LEARNING_RATE = 3e-4
FINE_TUNE_LR = 1e-5

# Augmentation
AUGMENTATION = {
    'rotation_range': 12,
    'width_shift_range': 0.12,
    'zoom_range': 0.15,
    'brightness_range': [0.75, 1.25],
    'horizontal_flip': False,  # CRITICAL
}

# Reproducibility
RANDOM_SEED = 42
```

---

## 🔒 Reproducibility

**Fully reproducible results:**
- Fixed random seed (42) for TensorFlow, NumPy, Python
- Deterministic data splits (stratified)
- Saved model checkpoints
- Configuration centralized in config.py

Verify:
```bash
python src/train.py  # Run 1 → test_accuracy = 98.47%
python src/train.py  # Run 2 → test_accuracy = 98.47%  ✅
```

---

## 📦 Dependencies

```
tensorflow>=2.8.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
opencv-python>=4.5.3
matplotlib>=3.4.0
seaborn>=0.11.0
tqdm>=4.62.0
kaggle>=1.5.12  # (optional)
jupyter>=1.0.0  # (optional)
```

Install all:
```bash
pip install -r requirements.txt
```

---

## 💼 Real-World Applications

| Use Case | Value | Requirements |
|----------|-------|---|
| Autonomous vehicles | Real-time sign detection | 98%+ accuracy, <100ms |
| Dash cams | Post-trip analysis | Batch processing OK |
| Road maintenance | Damaged sign detection | Fast inference |
| Traffic studies | Asset inventory | Accuracy critical |

---

## 🎓 Key Insights

| Finding | Evidence |
|---------|----------|
| Transfer learning dominates | MobileNetV2: +3.8% vs. custom CNN |
| Class imbalance matters | Rare signs: 78% vs. common: 99%+ |
| CLAHE preprocessing critical | Lighting normalization for real-world |
| Two-phase fine-tuning optimal | Phase 1→2: +2.3% accuracy boost |
| Horizontal flip forbidden | Wrong! "20" → "02" with flip |

---

## 📚 References

- GTSRB: https://benchmark.ini.rub.de/
- MobileNetV2: Sandler et al., 2018 (arXiv:1801.04381)
- CLAHE: Zuiderveld, 1994

---

*Built with TensorFlow 2.8+ | Keras | Python 3.8+ | GTSRB Dataset*
