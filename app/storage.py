"""SQLite storage for labeled photos, inspections, trained models and settings."""
import hashlib
import json
import sqlite3
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    label TEXT NOT NULL CHECK (label IN ('acceptable', 'defective')),
    product_id TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    source TEXT NOT NULL DEFAULT 'upload',
    features BLOB NOT NULL,
    created_at TEXT NOT NULL,
    photo_key TEXT,
    augmented BLOB
);
CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    probability REAL NOT NULL,
    predicted TEXT NOT NULL,
    zone TEXT NOT NULL,
    model_version INTEGER NOT NULL,
    inference_ms REAL NOT NULL,
    feedback_label TEXT,
    created_at TEXT NOT NULL,
    product_id TEXT
);
CREATE TABLE IF NOT EXISTS models (
    version INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    c_value REAL NOT NULL,
    metrics TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init():
    with db() as c:
        c.executescript(SCHEMA)
        # Older installations already have images and trained heads. Migrate
        # in place, preserving their files, labels, splits and base embeddings.
        c.execute("BEGIN IMMEDIATE")
        columns = {r["name"] for r in c.execute("PRAGMA table_info(images)")}
        if "augmented" not in columns:
            c.execute("ALTER TABLE images ADD COLUMN augmented BLOB")
        if "photo_key" not in columns:
            c.execute("ALTER TABLE images ADD COLUMN photo_key TEXT")
        if "product_id" not in {r["name"] for r in c.execute("PRAGMA table_info(inspections)")}:
            c.execute("ALTER TABLE inspections ADD COLUMN product_id TEXT")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS unique_photo ON images(photo_key)")
        if "photo_key" not in columns:
            for r in c.execute("SELECT id, filename FROM images ORDER BY rowid"):
                path = config.IMAGE_DIR / r["filename"]
                if path.is_file():
                    # Do not discard pre-existing duplicate records.
                    c.execute("UPDATE OR IGNORE images SET photo_key=? WHERE id=?",
                              (photo_key(path.read_bytes()), r["id"]))


def split_for(product_id: str) -> str:
    """Same product always lands in the same split (prevents data leakage)."""
    bucket = int(hashlib.sha1(product_id.encode()).hexdigest(), 16) % 100
    if bucket < config.SPLIT_TRAIN:
        return "train"
    if bucket < config.SPLIT_TRAIN + config.SPLIT_VAL:
        return "val"
    return "test"


class DatasetConflict(ValueError):
    """The proposed write would conflict with a previously recorded label or ID."""


def photo_key(jpeg: bytes) -> str:
    """A repeatable fallback for the same saved photo, not for different views."""
    return "photo-" + hashlib.sha256(jpeg).hexdigest()


def product_for(key: str, requested: str) -> str:
    with db() as c:
        row = c.execute("SELECT product_id FROM images WHERE photo_key=?", (key,)).fetchone()
    if row is None:
        return requested or key
    if requested and requested not in (key, row["product_id"]):
        raise DatasetConflict("That photo already belongs to a different product ID.")
    return row["product_id"]


@dataclass
class LabeledPhoto:
    jpeg: bytes
    key: str
    label: str
    product_id: str
    features: np.ndarray
    augmented: np.ndarray | None


def _write_photo(path, jpeg, rollback):
    with path.open("xb") as f:
        rollback.callback(path.unlink, missing_ok=True)
        f.write(jpeg)


def add_images(photos: list[LabeledPhoto], *, inspection_id=None):
    """Commit a validated batch or a single review, including the feedback claim."""
    added, skipped = [], []
    with ExitStack() as rollback:
        with db() as c:
            # Serialize duplicate checks and writes across worker processes.
            c.execute("BEGIN IMMEDIATE")
            if inspection_id is not None:
                photo, = photos
                claimed = c.execute(
                    "UPDATE inspections SET feedback_label=?, product_id=? "
                    "WHERE id=? AND feedback_label IS NULL",
                    (photo.label, photo.product_id, inspection_id))
                if claimed.rowcount != 1:
                    raise DatasetConflict("Feedback already recorded")
            for photo in photos:
                previous = c.execute(
                    "SELECT id, filename, label, product_id, split FROM images WHERE photo_key=?",
                    (photo.key,)).fetchone()
                if previous:
                    if previous["label"] != photo.label or previous["product_id"] != photo.product_id:
                        raise DatasetConflict("That photo already has a different label or product ID.")
                    skipped.append(dict(previous))
                    continue
                image_id = uuid.uuid4().hex
                filename = image_id + ".jpg"
                split = split_for(photo.product_id)
                _write_photo(config.IMAGE_DIR / filename, photo.jpeg, rollback)
                c.execute(
                    "INSERT INTO images (id, filename, label, product_id, split, source, "
                    "features, created_at, photo_key, augmented) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (image_id, filename, photo.label, photo.product_id, split,
                     "feedback" if inspection_id else "upload",
                     np.asarray(photo.features, dtype=np.float32).tobytes(), now(), photo.key,
                     None if photo.augmented is None else
                     np.asarray(photo.augmented, dtype=np.float32).tobytes()))
                added.append({"id": image_id, "filename": filename, "split": split,
                              "product_id": photo.product_id})
        rollback.pop_all()  # Only keep new files once SQLite has committed.
    return added, skipped


def list_images(label=None, limit=500):
    q = "SELECT id, filename, label, product_id, split, source, created_at FROM images"
    args = []
    if label:
        q += " WHERE label = ?"
        args.append(label)
    q += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    with db() as c:
        return [dict(r) for r in c.execute(q, args)]


def get_image(image_id):
    with db() as c:
        r = c.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return dict(r) if r else None


def delete_image(image_id):
    with db() as c:
        c.execute("DELETE FROM images WHERE id = ?", (image_id,))


def dataset_counts():
    with db() as c:
        rows = c.execute(
            "SELECT split, label, COUNT(*) n FROM images GROUP BY split, label").fetchall()
    counts = {s: {"acceptable": 0, "defective": 0} for s in ("train", "val", "test")}
    for r in rows:
        counts[r["split"]][r["label"]] = r["n"]
    return counts


def load_split(split):
    with db() as c:
        rows = c.execute(
            "SELECT label, features FROM images WHERE split = ? ORDER BY rowid", (split,)).fetchall()
    if not rows:
        return np.zeros((0, 1280), np.float32), np.zeros(0, int)
    X = np.stack([np.frombuffer(r["features"], dtype=np.float32) for r in rows])
    y = np.array([1 if r["label"] == "defective" else 0 for r in rows])
    return X, y


def training_rows():
    with db() as c:
        return [dict(r) for r in c.execute(
            "SELECT id, filename, product_id, features, label, augmented "
            "FROM images WHERE split='train' ORDER BY rowid")]


def cache_augmentation(image_id, variants):
    with db() as c:
        c.execute("UPDATE images SET augmented=? WHERE id=? "
                  "AND split='train' AND augmented IS NULL",
                  (np.asarray(variants, dtype=np.float32).tobytes(), image_id))


def add_model(path, c_value, metrics):
    with db() as c:
        cur = c.execute(
            "INSERT INTO models (path, c_value, metrics, created_at) VALUES (?,?,?,?)",
            (str(path), c_value, json.dumps(metrics), now()))
        return cur.lastrowid


def list_models():
    with db() as c:
        rows = c.execute("SELECT * FROM models ORDER BY version DESC").fetchall()
    return [{**dict(r), "metrics": json.loads(r["metrics"])} for r in rows]


def latest_model():
    with db() as c:
        r = c.execute("SELECT * FROM models ORDER BY version DESC LIMIT 1").fetchone()
    return dict(r) if r else None


def add_inspection(row: dict, jpeg: bytes):
    with ExitStack() as rollback:
        _write_photo(config.INSPECT_DIR / row["filename"], jpeg, rollback)
        with db() as c:
            c.execute(
                "INSERT INTO inspections (id, filename, probability, predicted, zone, "
                "model_version, inference_ms, created_at, product_id) VALUES "
                "(:id,:filename,:probability,:predicted,:zone,:model_version,"
                ":inference_ms,:created_at,:product_id)", row)
        rollback.pop_all()


def get_inspection(insp_id):
    with db() as c:
        r = c.execute("SELECT * FROM inspections WHERE id = ?", (insp_id,)).fetchone()
        return dict(r) if r else None


def review_queue(limit=50):
    """Prioritize requested reviews, then uncertainty within each group."""
    with db() as c:
        rows = c.execute(
            "SELECT * FROM inspections WHERE feedback_label IS NULL "
            "ORDER BY (zone = 'review') DESC, ABS(probability - 0.5), rowid LIMIT ?",
            (limit,)).fetchall()
    return [dict(r) for r in rows]


def pending_review_count():
    with db() as c:
        return c.execute(
            "SELECT COUNT(*) FROM inspections WHERE feedback_label IS NULL "
            "AND zone = 'review'").fetchone()[0]


def recent_inspections(limit=20):
    with db() as c:
        rows = c.execute(
            "SELECT * FROM inspections ORDER BY created_at DESC LIMIT ?",
            (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_setting(key, default):
    with db() as c:
        r = c.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return json.loads(r["value"]) if r else default


def set_setting(key, value):
    with db() as c:
        c.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)",
                  (key, json.dumps(value)))
