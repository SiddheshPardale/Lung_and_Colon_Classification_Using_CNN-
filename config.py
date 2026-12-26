from pathlib import Path

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw" / "lung_colon_image_set"
SPLIT_DIR = ROOT / "data" / "split"
NEW_IMAGES_DIR = ROOT / "data" / "test_images_to_predict"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
MODEL_PATH = MODEL_DIR / "lung_tumor_cnn.keras"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10
SEED = 42

# Alphabetical = the order Keras flow_from_directory assigns
CLASS_NAMES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]

LABEL_TO_BM = {
    "colon_n": "benign",
    "lung_n": "benign",
    "colon_aca": "malignant",
    "lung_aca": "malignant",
    "lung_scc": "malignant",
}

for d in (MODEL_DIR, OUT_DIR, NEW_IMAGES_DIR):
    d.mkdir(parents=True, exist_ok=True)