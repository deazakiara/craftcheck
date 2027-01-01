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
from scipy.ndimage import gaussian_filter

from . import config

INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
VARIANTS = ("dim", "blur", "rot90", "flip", "bright", "rot180", "rot270")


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
    if "A" in img.getbands() or "transparency" in img.info:
        # Invisible RGB values in a transparent upload are not visible evidence.
        rgba = img.convert("RGBA")
        img = Image.new("RGB", rgba.size, "white")
        img.paste(rgba, mask=rgba.getchannel("A"))
    return img.convert("RGB")


def _blocked_edge(img: Image.Image) -> bool:
    """Look for broad, nearly uniform covers entering from a frame edge.

    Follow short rays perpendicular to each edge. A seam can occur at
    different depths on adjacent rays, e.g. a tilted card or a finger.
    Opposite-edge matches suggest a backdrop around a centered product.
    """
    # Sampling RGB preserves boundaries between similarly bright colors.
    grid = np.asarray(img.resize((64, 64), Image.NEAREST).convert("RGB"),
                      dtype=np.float32)
    rays = np.arange(32)
    for axis in (grid, grid.transpose(1, 0, 2)):
        for lines in (axis[:, 1::2], axis[::-1, 1::2]):
            # The outer ~8% of the frame must be flat across adjacent rays.
            strip = lines[:5]
            color = strip.mean(axis=0)
            # A noisy cover needs stronger geometry: a single, nearly
            # frame-wide seam with a consistent colour all the way to it.
            spread = strip.std(axis=(0, 1)).max()
            if 1 < spread < 7:
                distance = np.abs(lines - strip.mean(axis=(0, 1))).max(axis=2)
                changes = np.flatnonzero((distance >= 22).mean(axis=1) > .85)
                if len(changes):
                    j = changes[0]
                    if (5 <= j < 48 and (distance[j+1] >= 18).mean() > .85
                            and (distance[:j] >= 18).mean() < .03
                            and (distance[-1] >= 18).mean() > .75):
                        return True

            # With a partial cover, a textured background and the outline
            # of a real product can mimic an edge. Require a flatter surface.
            flat = np.max(np.abs(strip - color), axis=(0, 2)) < 5
            if flat.sum() < 12:
                continue
            opposite = np.abs(lines[-2:].mean(axis=0) - color).max(axis=1)
            uniform = spread <= 1
            contrast = 6 if uniform else 12
            candidate = flat & (opposite >= (12 if uniform else 18))
            if candidate.sum() < 12:
                continue

            # A sustained, abrupt change distinguishes a boundary from
            # gradual shading. Ignore a lone noisy pixel or an isolated line.
            delta = np.max(np.abs(lines - color), axis=2)
            seam = np.argmax(delta >= contrast, axis=0)
            sharp = delta[seam, rays] - delta[seam - 1, rays] >= contrast * .67
            persists = delta[np.minimum(seam + 1, 63), rays] >= contrast * .8
            hit = candidate & (seam >= 5) & (seam < 48) & sharp & persists

            # Require a consistent patch across about 40% of the edge.
            counts = np.convolve(hit, np.ones(13, dtype=int), mode="valid")
            for start in np.flatnonzero(counts >= 12):
                group = slice(start, start + 13)
                patch = strip[:, group]
                variation = patch.std(axis=(0, 1)).max()
                if variation > 1.5:
                    continue
                # A backdrop may reappear elsewhere on the far rim, even
                # when the subject reaches the edge on some of these rays.
                difference = np.abs(lines[-2:] - patch.mean(axis=(0, 1))).max(axis=2)
                if (difference <= 9).mean() >= .20:
                    continue
                # One obstruction should have a continuous boundary. Reject
                # unrelated edges on different parts of the product.
                rr = rays[group][hit[group]]
                depths = seam[rr]
                if np.any(np.abs(np.diff(depths)) > 3 * np.diff(rr)):
                    continue
                drift = lines[depths - 2, rr] - color[rr]
                if np.max(np.abs(drift.mean(axis=0))) <= 3:
                    return True
    return False


def quality_issue(img: Image.Image) -> str | None:
    """Conservative retake checks, in 8-bit luminance at model resolution."""
    short, long = sorted(img.size)
    if short < 96 or long > short * 4:
        return "Use a larger photo and frame the entire product without a panoramic crop."
    gray = np.asarray(img.convert("L").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR),
                      dtype=np.float32)
    low, high = np.percentile(gray, [1, 99])
    if high < 40:
        return "Too dark. Add even lighting and take another photo."
    if low > 235:
        return "Too bright. Reduce glare and take another photo."
    if high - low < 16:
        return "Too little contrast. Show the whole product against a contrasting background."
    # Discrete Laplacian, ignoring image borders. Only reject severe defocus.
    edges = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
             + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    if edges.std() < 1.6:
        return "The photo looks blurry. Focus on the product and hold the camera still."
    if _blocked_edge(img):
        return ("Part of the frame looks blocked. Clear the lens and show the "
                "whole product with space around it, then retake the photo.")
    return None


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


def training_views(tensor: np.ndarray):
    """Deterministic views of a normalized NCHW training image, in VARIANTS order."""
    # Undo the channel offset to scale actual pixel brightness, then restore it.
    offset = (MEAN / STD).reshape(1, 3, 1, 1)
    yield (tensor + offset) * 0.70 - offset
    yield gaussian_filter(tensor, sigma=(0, 0, 1.0, 1.0))
    yield np.rot90(tensor, axes=(2, 3))
    yield tensor[:, :, :, ::-1]
    # Clip in pixel space before restoring the ImageNet channel offsets.
    yield np.minimum((tensor + offset) * 1.30, (1 / STD).reshape(1, 3, 1, 1)) - offset
    yield np.rot90(tensor, 2, axes=(2, 3))
    yield np.rot90(tensor, 3, axes=(2, 3))


class Backbone:
    def __init__(self, path=config.BACKBONE_PATH):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def feature_map(self, img: Image.Image) -> np.ndarray:
        """Returns a (1280, 7, 7) float32 array."""
        return self._run(preprocess(img))

    def _run(self, tensor: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(tensor)})[0]
        return out[0]

    def augment(self, img: Image.Image) -> np.ndarray:
        """Embed training variants once. Keep validation and test photos unchanged."""
        return np.stack([embedding(self._run(t)) for t in training_views(preprocess(img))])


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
