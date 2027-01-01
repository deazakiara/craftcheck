"""CraftCheck web API + static frontend.

Run locally:  uvicorn app.main:app --reload
"""
import io
import re
import threading
import time
import uuid

import numpy as np
from fastapi import (Depends, FastAPI, File, Form, Header, HTTPException,
                     UploadFile)
from fastapi.responses import FileResponse, JSONResponse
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


def decision_thresholds(head):
    low, high = thresholds()
    return classifier.effective_low(head, low), high


def threshold_status(head):
    low, high = thresholds()
    return {"t_low": low, "t_high": high,
            "model_cap": classifier.effective_low(head, 1.0),
            "effective_t_low": classifier.effective_low(head, low)}


def require_admin(x_admin_key: str = Header(default="")):
    if config.ADMIN_KEY and x_admin_key != config.ADMIN_KEY:
        raise HTTPException(401, "Admin key required for this action")


SAFE_NAME = re.compile(r"^[0-9a-f]{32}\.jpg$")


@app.exception_handler(storage.DatasetConflict)
async def dataset_conflict(_request, exc):
    return JSONResponse(status_code=409, content={"detail": str(exc)})


def photo_bytes(img) -> bytes:
    buf = io.BytesIO()
    vision.shrink(img).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def prepare_photo(img, jpeg, label, product_id):
    key = storage.photo_key(jpeg)
    product_id = storage.product_for(key, product_id)
    net = backbone()
    features = vision.embedding(net.feature_map(img))
    augmented = net.augment(img) if storage.split_for(product_id) == "train" else None
    return storage.LabeledPhoto(jpeg, key, label, product_id, features, augmented)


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
    return {
        "dataset": storage.dataset_counts(),
        "model": None if latest is None else {
            "version": latest["version"], "created_at": latest["created_at"],
            "metrics": storage.list_models()[0]["metrics"]},
        "thresholds": threshold_status(current_head()),
        "admin_required": bool(config.ADMIN_KEY),
    }


@app.post("/api/auth/check", dependencies=[Depends(require_admin)])
def auth_check():
    return {"ok": True}


# --------------------------------------------------------------- dataset
@app.post("/api/images", dependencies=[Depends(require_admin)])
async def upload_images(label: str = Form(...), product_id: str = Form("", max_length=80),
                        files: list[UploadFile] = File(...)):
    if label not in classifier.LABELS:
        raise HTTPException(400, "label must be 'acceptable' or 'defective'")
    photos = []
    for f in files:
        img = await read_image(f)
        issue = vision.quality_issue(img)
        if issue:
            raise HTTPException(400, f"{f.filename}: {issue}")
        photos.append(prepare_photo(img, photo_bytes(img), label, product_id.strip()))
    added, skipped = storage.add_images(photos)
    return {"added": added, "skipped": skipped, "dataset": storage.dataset_counts()}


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
def training_data():
    """Keep originals and their variants aligned, including pre-upgrade rows."""
    rows = storage.training_rows()
    if not rows:
        raise classifier.NotEnoughData("Add training photos of acceptable and defective products first.")
    originals, variants, labels = [], [], []
    for row in rows:
        base = np.frombuffer(row["features"], dtype=np.float32)
        if row["augmented"] is None:
            # Migrated records have only the original embedding and a saved JPEG.
            try:
                with vision.Image.open(config.IMAGE_DIR / row["filename"]) as photo:
                    extra = backbone().augment(photo.convert("RGB"))
            except OSError as exc:
                raise classifier.NotEnoughData(
                    f"Cannot read training image {row['id']}. Replace it and retry.") from exc
            storage.cache_augmentation(row["id"], extra)
        else:
            extra = np.frombuffer(row["augmented"], dtype=np.float32).reshape(
                len(vision.VARIANTS), base.size)
        originals.append(base)
        variants.append(extra)
        labels.append(classifier.LABELS.index(row["label"]))
    return np.stack(originals), np.array(labels), np.stack(variants, axis=1)


@app.post("/api/train", dependencies=[Depends(require_admin)])
def train():
    if not _lock.acquire(blocking=False):
        raise HTTPException(409, "Training is already running")
    try:
        X_va, y_va = storage.load_split("val")
        X_te, y_te = storage.load_split("test")
        try:
            X_tr, y_tr, augmented = training_data()
            head, c = classifier.train(X_tr, y_tr, X_va, y_va, augmented=augmented)
        except classifier.NotEnoughData as exc:
            raise HTTPException(400, str(exc)) from exc

        result = classifier.summarize(head, {
            "train": (X_tr, y_tr), "validation": (X_va, y_va), "test": (X_te, y_te)})
        result["augmentation"] = {
            "originals": len(y_tr), "examples": len(y_tr) * (1 + len(vision.VARIANTS)),
            "variants": list(vision.VARIANTS)}
        result["screening"] = True
        result["acceptance"] = classifier.acceptance_summary(head, X_va, y_va)
        result["test_unsupported"] = int((~head.supported(X_te)).sum())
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
def declined(zone, message, version):
    """A retake or an unfamiliar subject has no score or feedback record."""
    return {"zone": zone, "message": message, "model_version": version,
            "needs_review": False, "predicted": None, "confidence": None,
            "probability_defective": None}


@app.post("/api/inspect")
async def inspect(file: UploadFile = File(...), product_id: str = Form("", max_length=80)):
    head = current_head()
    if head is None:
        raise HTTPException(409, "No model trained yet. Add photos and train first.")
    img = await read_image(file)
    t0 = time.perf_counter()
    issue = vision.quality_issue(img)
    if issue:
        return declined("retake", issue, head.version)
    fmap = backbone().feature_map(img)
    features = vision.embedding(fmap)[None]
    if not head.supported(features)[0]:
        return declined("unsupported",
                        "This photo looks unlike the training examples. Check the product "
                        "and try a similar angle and background.", head.version)
    p = float(head.prob(features)[0])
    ms = (time.perf_counter() - t0) * 1000
    low, high = decision_thresholds(head)
    decision = classifier.decide(p, low, high)
    decision["thresholds"] = {"t_low": low, "t_high": high}

    insp_id = uuid.uuid4().hex
    name = insp_id + ".jpg"
    jpeg = photo_bytes(img)
    key = storage.photo_key(jpeg)
    product_id = storage.product_for(key, product_id.strip())
    storage.add_inspection({
        "id": insp_id, "filename": name, "probability": p,
        "predicted": decision["predicted"], "zone": decision["zone"],
        "model_version": head.version, "inference_ms": ms,
        "created_at": storage.now(), "product_id": product_id}, jpeg)
    return {"id": insp_id, **decision, "inference_ms": round(ms, 1),
            "product_id": product_id, "product_id_generated": product_id == key,
            "model_version": head.version,
            "heatmap": vision.heatmap_overlay(img, head.cam(fmap)),
            "image_url": f"/media/inspections/{name}"}


class Feedback(BaseModel):
    label: str = Field(pattern="^(acceptable|defective)$")
    product_id: str = Field(default="", max_length=80)


@app.post("/api/inspections/{insp_id}/feedback",
          dependencies=[Depends(require_admin)])
def feedback(insp_id: str, body: Feedback):
    """User confirms or corrects a prediction -> photo joins the dataset."""
    insp = storage.get_inspection(insp_id)
    if not insp:
        raise HTTPException(404, "Inspection not found")
    if insp["feedback_label"]:
        raise HTTPException(409, "Feedback already recorded")
    # Reuse the original inspection JPEG so a correction does not introduce a
    # second JPEG encoding or a second dataset entry for this photo.
    jpeg = (config.INSPECT_DIR / insp["filename"]).read_bytes()
    recorded = insp["product_id"]
    requested = body.product_id.strip()
    if requested and recorded and recorded not in (requested, storage.photo_key(jpeg)):
        raise HTTPException(409, "This inspection already has a different product ID.")
    img = vision.load_image(jpeg)
    photo = prepare_photo(img, jpeg, body.label, requested or recorded or "")
    added, skipped = storage.add_images([photo], inspection_id=insp_id)
    return {"ok": True, "split": (added or skipped)[0]["split"],
            "product_id": photo.product_id, "added": bool(added),
            "was_correct": body.label == insp["predicted"]}


@app.get("/api/review")
def review():
    return storage.review_queue()


@app.get("/api/review/count")
def review_count():
    return {"pending": storage.pending_review_count()}


@app.get("/api/inspections")
def inspections():
    return storage.recent_inspections()


# -------------------------------------------------------------- settings
class Thresholds(BaseModel):
    t_low: float = Field(ge=0, le=1)
    t_high: float = Field(ge=0, le=1)


@app.put("/api/settings", dependencies=[Depends(require_admin)])
def update_settings(body: Thresholds):
    if body.t_low >= body.t_high:
        raise HTTPException(400, "The acceptance limit must be below the flag threshold.")
    storage.set_setting("t_low", body.t_low)
    storage.set_setting("t_high", body.t_high)
    return threshold_status(current_head())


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
