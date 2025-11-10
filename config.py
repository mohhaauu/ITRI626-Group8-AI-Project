from pathlib import Path

# Base project directory (this file's folder)
BASE_DIR = Path(__file__).resolve().parent

PROJECT_NAME = "AI_Project_MIAS"

# Paths
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "all-mias"
TRAIN_DIR = DATA_DIR / "train_bin"
TEST_DIR = DATA_DIR / "test_bin"

REPORTS_DIR = BASE_DIR / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODEL_DIR = BASE_DIR / "models"

# Training / data config
IMG_SIZE = (224, 224)
TEST_RATIO = 0.2
BATCH_SIZE = 32
EPOCHS_P1 = 10
EPOCHS_P2 = 15
SEED = 42

for d in [DATA_DIR, RAW_DIR, TRAIN_DIR, TEST_DIR, REPORTS_DIR, FIG_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)
