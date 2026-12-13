from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "dataset"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
OUTPUT_DIR = ROOT_DIR / "outputs"
DEPLOY_DIR = ROOT_DIR / "deploy"
DEPLOY_OUTPUT_DIR = ROOT_DIR / "deploy_results"
CLASS_NAMES = ["Grass Terrain", "Marshy Terrain", "Rocky Terrain", "Sandy Terrain"]
NUM_CLASSES = len(CLASS_NAMES)
MODELS = ["MobileNetV3", "ResNet18"]
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 10
SEED = 42
NUM_WORKERS = 4
DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
PIN_MEMORY = DEVICE == "cuda"
BEST_MODEL_NAME = "best_model.pth"
LR_FACTOR = 0.1
LR_PATIENCE = 3
MIN_LR = 1e-6
for directory in (OUTPUT_DIR, DEPLOY_DIR, DEPLOY_OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
