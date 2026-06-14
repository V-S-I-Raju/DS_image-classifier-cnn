import os

# =========================
# PROJECT ROOT PATHS
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

# Create directories if they don't exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# =========================
# DATASET CONFIG
# =========================

DATASET_NAME = "cifar10"
NUM_CLASSES = 10

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# =========================
# MODEL HYPERPARAMETERS
# =========================

IMG_HEIGHT = 32
IMG_WIDTH = 32
IMG_CHANNELS = 3

BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001

# =========================
# FILE PATHS
# =========================

MODEL_PATH = os.path.join(MODEL_DIR, "cnn_model.h5")

TRAINING_HISTORY_PATH = os.path.join(PLOTS_DIR, "training_history.png")
CONFUSION_MATRIX_PATH = os.path.join(PLOTS_DIR, "confusion_matrix.png")
PREDICTIONS_PATH = os.path.join(PLOTS_DIR, "sample_predictions.png")