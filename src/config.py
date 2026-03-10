# ============================================================
# config.py — Central Configuration for Traffic Sign Recognition
# ============================================================

import os

# ─── Dataset ────────────────────────────────────────────────
DATA_DIR        = "data"                          # ← GTSRB from HuggingFace
TRAIN_DIR       = os.path.join(DATA_DIR, "Train")
TEST_CSV        = os.path.join(DATA_DIR, "Test.csv")
META_CSV        = os.path.join(DATA_DIR, "Meta.csv")
NUM_CLASSES     = 43

# ─── Image ──────────────────────────────────────────────────
IMG_HEIGHT      = 96    # bigger than 64 — digits like 20/50 are readable
IMG_WIDTH       = 96
IMG_CHANNELS    = 3
INPUT_SHAPE     = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# ─── Training ───────────────────────────────────────────────
BATCH_SIZE      = 64    # back to 64 — we now have 26K images, stable gradients
EPOCHS_CNN      = 60
EPOCHS_MOBILENET= 25
LEARNING_RATE   = 3e-4  # lower than default — stable with class weights
FINE_TUNE_LR    = 1e-5
VALIDATION_SPLIT= 0.15
RANDOM_SEED     = 42

# ─── Augmentation ───────────────────────────────────────────
AUGMENTATION = dict(
    rotation_range      = 8,        # gentle — heavy rotation smears digits
    width_shift_range   = 0.08,
    height_shift_range  = 0.08,
    zoom_range          = 0.12,
    shear_range         = 0.04,     # gentle — shear warps digit curves
    brightness_range    = [0.80, 1.20],
    horizontal_flip     = False,    # traffic signs are NOT horizontally symmetric
    fill_mode           = "nearest"
)

# ─── Paths ──────────────────────────────────────────────────
RESULTS_DIR     = "results"
MODELS_DIR      = "saved_models"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ─── Class Names (GTSRB 43 classes) ─────────────────────────
CLASS_NAMES = [
    "Speed limit (20km/h)",          # 0
    "Speed limit (30km/h)",          # 1
    "Speed limit (50km/h)",          # 2
    "Speed limit (60km/h)",          # 3
    "Speed limit (70km/h)",          # 4
    "Speed limit (80km/h)",          # 5
    "End of speed limit (80km/h)",   # 6
    "Speed limit (100km/h)",         # 7
    "Speed limit (120km/h)",         # 8
    "No passing",                    # 9
    "No passing (>3.5 tons)",        # 10
    "Right-of-way at intersection",  # 11
    "Priority road",                 # 12
    "Yield",                         # 13
    "Stop",                          # 14
    "No vehicles",                   # 15
    "Vehicles >3.5 tons prohibited", # 16
    "No entry",                      # 17
    "General caution",               # 18
    "Dangerous curve left",          # 19
    "Dangerous curve right",         # 20
    "Double curve",                  # 21
    "Bumpy road",                    # 22
    "Slippery road",                 # 23
    "Road narrows on the right",     # 24
    "Road work",                     # 25
    "Traffic signals",               # 26
    "Pedestrians",                   # 27
    "Children crossing",             # 28
    "Bicycles crossing",             # 29
    "Beware of ice/snow",            # 30
    "Wild animals crossing",         # 31
    "End speed + passing limits",    # 32
    "Turn right ahead",              # 33
    "Turn left ahead",               # 34
    "Ahead only",                    # 35
    "Go straight or right",          # 36
    "Go straight or left",           # 37
    "Keep right",                    # 38
    "Keep left",                     # 39
    "Roundabout mandatory",          # 40
    "End of no passing",             # 41
    "End no passing (>3.5 tons)",    # 42
]