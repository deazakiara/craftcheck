"""Settings read from environment variables, with safe defaults."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Where photos, the SQLite database and trained heads are stored.
# Keep this OUTSIDE the code folder on the server so deploys don't wipe it.
DATA_DIR = Path(os.environ.get("CRAFTCHECK_DATA_DIR", BASE_DIR / "data")).resolve()
IMAGE_DIR = DATA_DIR / "images"          # labeled training photos
INSPECT_DIR = DATA_DIR / "inspections"   # photos uploaded for inspection
MODEL_DIR = DATA_DIR / "heads"           # trained classification heads
DB_PATH = DATA_DIR / "craftcheck.db"

BACKBONE_PATH = Path(os.environ.get(
    "CRAFTCHECK_BACKBONE", BASE_DIR / "models" / "mobilenetv2_features.onnx"))

# If set, uploading data, training, deleting and changing settings need this key.
ADMIN_KEY = os.environ.get("CRAFTCHECK_ADMIN_KEY", "")

MAX_UPLOAD_MB = 10
MAX_SAVED_SIDE = 1024   # photos are downscaled to this before saving

# Confidence-based decision rule (proposal section 2.2.2 F)
DEFAULT_T_LOW = 0.30
DEFAULT_T_HIGH = 0.70

# Product-level split (proposal section 2.2.1): 70 / 15 / 15
SPLIT_TRAIN = 70
SPLIT_VAL = 15

for d in (IMAGE_DIR, INSPECT_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
