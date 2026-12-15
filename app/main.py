"""CraftCheck web API + static frontend.

Run locally:  uvicorn app.main:app --reload
"""
import re
import threading
import time
import uuid

from fastapi import (Depends, FastAPI, File, Form, Header, HTTPException,
                     UploadFile)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import classifier, config, storage, vision

app = FastAPI(title="CraftCheck", version="1.0.0")
storage.init()

_backbone = None
_head = None
_lock = threading.Lock()


def backbone() -> vision.Backbone:
    global _backbone
    if _backbone is None:
        _backbone = vision.Backbone()
    return _backbone


def current_head():
    """The most recently trained classification head (or None)."""
    global _head
    latest = storage.latest_model()
    if latest is None:
        return None
    if _head is None or _head.version != latest["version"]:
        _head = classifier.Head.load(latest["path"], latest["version"])
    return _head


def thresholds():
    return (storage.get_setting("t_low", config.DEFAULT_T_LOW),
            storage.get_setting("t_high", config.DEFAULT_T_HIGH))


def require_admin(x_admin_key: str = Header(default="")):
    if config.ADMIN_KEY and x_admin_key != config.ADMIN_KEY:
        raise HTTPException(401, "Admin key required for this action")


SAFE_NAME = re.compile(r"^[0-9a-f]{32}\.jpg$")


def save_photo(img, folder) -> str:
    name = uuid.uuid4().hex + ".jpg"
    vision.shrink(img).save(folder / name, "JPEG", quality=90)
    return name


async def read_image(file: UploadFile):
    data = await file.read()
    try:
        return vision.load_image(data)
    except vision.InvalidImage as exc:
        raise HTTPException(400, f"{file.filename}: {exc}") from exc


# ---------------------------------------------------------------- status
@app.get("/api/status")
def status():
    latest = storage.latest_model()
    t_low, t_high = thresholds()
    return {
        "dataset": storage.dataset_counts(),
        "model": None if latest is None else {
            "version": latest["version"], "created_at": latest["created_at"],
            "metrics": storage.list_models()[0]["metrics"]},
        "thresholds": {"t_low": t_low, "t_high": t_high},
        "admin_required": bool(config.ADMIN_KEY),
    }


@app.post("/api/auth/check", dependencies=[Depends(require_admin)])
def auth_check():
    return {"ok": True}


# --------------------------------------------------------------- dataset
@app.post("/api/images", dependencies=[Depends(require_admin)])
async def upload_images(label: str = Form(...), product_id: str = Form(""),
                        files: list[UploadFile] = File(...)):
    if label not in classifier.LABELS:
        raise HTTPException(400, "label must be 'acceptable' or 'defective'")
    product_id = product_id.strip()[:80]
    added = []
    for f in files:
        img = await read_image(f)
        image_id = uuid.uuid4().hex
        feats = vision.embedding(backbone().feature_map(img))
        name = save_photo(img, config.IMAGE_DIR)
        # No product ID -> each photo is treated as its own product.
        split = storage.add_image(image_id, name, label,
                                  product_id or f"photo-{image_id}", feats)
        added.append({"id": image_id, "split": split, "filename": name})
    return {"added": added, "dataset": storage.dataset_counts()}


@app.get("/api/images")
def list_images(label: str | None = None, limit: int = 500):
    return storage.list_images(label, min(limit, 2000))


@app.delete("/api/images/{image_id}", dependencies=[Depends(require_admin)])
def delete_image(image_id: str):
    row = storage.get_image(image_id)
    if not row:
        raise HTTPException(404, "Image not found")
    storage.delete_image(image_id)
    (config.IMAGE_DIR / row["filename"]).unlink(missing_ok=True)
    return {"deleted": image_id, "dataset": storage.dataset_counts()}


# -------------------------------------------------------------- training
@app.post("/api/train", dependencies=[Depends(require_admin)])
def train():
    if not _lock.acquire(blocking=False):
        raise HTTPException(409, "Training is already running")
    try:
        X_tr, y_tr = storage.load_split("train")
        X_va, y_va = storage.load_split("val")
        X_te, y_te = storage.load_split("test")
        try:
            head, c = classifier.train(X_tr, y_tr, X_va, y_va)
        except classifier.NotEnoughData as exc:
            raise HTTPException(400, str(exc)) from exc

        result = classifier.summarize(head, {
            "train": (X_tr, y_tr), "validation": (X_va, y_va), "test": (X_te, y_te)})
        # Average end-to-end inference time on a dummy photo (backbone + head)
        dummy = vision.Image.new("RGB", (640, 480), (200, 190, 170))
        result["inference_ms"] = round(classifier.time_inference(
            lambda: head.prob(vision.embedding(backbone().feature_map(dummy))[None])), 1)
        result["c_value"] = c

        path = config.MODEL_DIR / f"head_{uuid.uuid4().hex[:8]}.npz"
        head.save(path)
        result["version"] = storage.add_model(path, c, result)
        return result
    finally:
        _lock.release()


@app.get("/api/models")
def models():
    return storage.list_models()


# ------------------------------------------------------------ inspection
@app.post("/api/inspect")
async def inspect(file: UploadFile = File(...)):
    head = current_head()
    if head is None:
        raise HTTPException(409, "No model trained yet. Add photos and train first.")
    img = await read_image(file)
    t0 = time.perf_counter()
    fmap = backbone().feature_map(img)
    p = float(head.prob(vision.embedding(fmap)[None])[0])
    ms = (time.perf_counter() - t0) * 1000
    decision = classifier.decide(p, *thresholds())

    insp_id = uuid.uuid4().hex
    name = save_photo(img, config.INSPECT_DIR)
    storage.add_inspection({
        "id": insp_id, "filename": name, "probability": p,
        "predicted": decision["predicted"], "zone": decision["zone"],
        "model_version": head.version, "inference_ms": ms,
        "created_at": storage.now()})
    return {"id": insp_id, **decision, "inference_ms": round(ms, 1),
            "model_version": head.version,
            "heatmap": vision.heatmap_overlay(img, head.cam(fmap)),
            "image_url": f"/media/inspections/{name}"}


class Feedback(BaseModel):
    label: str = Field(pattern="^(acceptable|defective)$")


@app.post("/api/inspections/{insp_id}/feedback",
          dependencies=[Depends(require_admin)])
def feedback(insp_id: str, body: Feedback):
    """User confirms or corrects a prediction -> photo joins the dataset."""
    insp = storage.get_inspection(insp_id)
    if not insp:
        raise HTTPException(404, "Inspection not found")
    if insp["feedback_label"]:
        raise HTTPException(409, "Feedback already recorded")
    img = vision.Image.open(config.INSPECT_DIR / insp["filename"]).convert("RGB")
    feats = vision.embedding(backbone().feature_map(img))
    name = save_photo(img, config.IMAGE_DIR)
    split = storage.add_image(uuid.uuid4().hex, name, body.label,
                              f"inspection-{insp_id}", feats, source="feedback")
    storage.set_feedback(insp_id, body.label)
    return {"ok": True, "split": split,
            "was_correct": body.label == insp["predicted"]}


@app.get("/api/review")
def review():
    return storage.review_queue()


@app.get("/api/inspections")
def inspections():
    return storage.recent_inspections()


# -------------------------------------------------------------- settings
class Thresholds(BaseModel):
    t_low: float = Field(ge=0, le=1)
    t_high: float = Field(ge=0, le=1)


@app.put("/api/settings", dependencies=[Depends(require_admin)])
def update_settings(body: Thresholds):
    if body.t_low > body.t_high:
        raise HTTPException(400, "t_low must be <= t_high")
    storage.set_setting("t_low", body.t_low)
    storage.set_setting("t_high", body.t_high)
    return {"t_low": body.t_low, "t_high": body.t_high}


# ----------------------------------------------------------------- media
@app.get("/media/{kind}/{name}")
def media(kind: str, name: str):
    folder = {"images": config.IMAGE_DIR, "inspections": config.INSPECT_DIR}.get(kind)
    if folder is None or not SAFE_NAME.match(name) or not (folder / name).exists():
        raise HTTPException(404, "Not found")
    return FileResponse(folder / name, media_type="image/jpeg")


@app.get("/healthz")
def healthz():
    return {"ok": True, "backbone": config.BACKBONE_PATH.exists(),
            "model_version": (storage.latest_model() or {}).get("version")}


app.mount("/", StaticFiles(directory=config.BASE_DIR / "app" / "static", html=True),
          name="static")
