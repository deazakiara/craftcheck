"""Create models/mobilenetv2_features.onnx from the ONNX Model Zoo.

Run once after cloning (the CI/CD workflow runs it automatically).
    pip install onnx
    python scripts/prepare_backbone.py
"""
import hashlib
import urllib.request
from pathlib import Path

import onnx
import onnx.utils

URL = ("https://media.githubusercontent.com/media/onnx/models/main/validated/"
       "vision/classification/mobilenet/model/mobilenetv2-12.onnx")
FULL_SHA256 = "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"
FEATURE_TENSOR = "463"   # output of the last conv block, before GlobalAveragePool

root = Path(__file__).resolve().parent.parent
(root / "models").mkdir(exist_ok=True)
full = root / "models" / "mobilenetv2-12.onnx"
out = root / "models" / "mobilenetv2_features.onnx"

if out.exists():
    print("Already present:", out)
    raise SystemExit(0)
if not full.exists():
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, full)
digest = hashlib.sha256(full.read_bytes()).hexdigest()
assert digest == FULL_SHA256, f"Unexpected checksum {digest}"

onnx.utils.extract_model(str(full), str(out), ["input"], [FEATURE_TENSOR])
full.unlink()
print("Wrote", out)
