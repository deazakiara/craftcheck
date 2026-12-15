"""Image preprocessing, MobileNetV2 feature extraction and the CAM heatmap.

The backbone is MobileNetV2 pretrained on ImageNet (exported to ONNX), cut
right before its global average pooling. For every photo it returns a
1280 x 7 x 7 feature map:
  * averaging the 7x7 grid gives the 1280-number "embedding" the classifier uses
  * weighting the 1280 channels by the classifier's weights gives a 7x7 map
    showing which regions pushed the prediction toward "defective" (CAM)
"""
import base64
import io

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from . import config

INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class InvalidImage(ValueError):
    pass


def load_image(data: bytes) -> Image.Image:
    """Image validation: reject anything Pillow cannot decode."""
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidImage(f"File is larger than {config.MAX_UPLOAD_MB} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:  # noqa: BLE001 - any decode failure is invalid
        raise InvalidImage("Not a valid JPG/PNG image") from exc
    img = ImageOps.exif_transpose(img)  # respect phone rotation
    return img.convert("RGB")


def shrink(img: Image.Image) -> Image.Image:
    img = img.copy()
    img.thumbnail((config.MAX_SAVED_SIDE, config.MAX_SAVED_SIDE))
    return img


def preprocess(img: Image.Image) -> np.ndarray:
    """Resize to 224x224 and normalize like ImageNet training (NCHW)."""
    arr = np.asarray(img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR),
                     dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)[None, ...]


class Backbone:
    def __init__(self, path=config.BACKBONE_PATH):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def feature_map(self, img: Image.Image) -> np.ndarray:
        """Returns a (1280, 7, 7) float32 array."""
        out = self.session.run(None, {self.input_name: preprocess(img)})[0]
        return out[0]


def embedding(fmap: np.ndarray) -> np.ndarray:
    """Global average pooling: (1280, 7, 7) -> (1280,)"""
    return fmap.mean(axis=(1, 2)).astype(np.float32)


def _jet(x: np.ndarray) -> np.ndarray:
    """Tiny 'jet' colormap for values in [0, 1] -> uint8 RGB."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def heatmap_overlay(img: Image.Image, cam: np.ndarray) -> str:
    """Blend a 7x7 CAM over the photo; returns a PNG data URL."""
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()
    small = img.copy()
    small.thumbnail((512, 512))
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        small.size, Image.BICUBIC)
    colored = Image.fromarray(_jet(np.asarray(cam_img, dtype=np.float32) / 255))
    blended = Image.blend(small, colored, alpha=0.45)
    buf = io.BytesIO()
    blended.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
