"""SQLite storage for labeled photos, inspections, trained models and settings."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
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
    created_at TEXT NOT NULL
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
    created_at TEXT NOT NULL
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


def split_for(product_id: str) -> str:
    """Same product always lands in the same split (prevents data leakage)."""
    bucket = int(hashlib.sha1(product_id.encode()).hexdigest(), 16) % 100
    if bucket < config.SPLIT_TRAIN:
        return "train"
    if bucket < config.SPLIT_TRAIN + config.SPLIT_VAL:
        return "val"
    return "test"


def add_image(image_id, filename, label, product_id, features, source="upload"):
    split = split_for(product_id)
    with db() as c:
        c.execute(
            "INSERT INTO images VALUES (?,?,?,?,?,?,?,?)",
            (image_id, filename, label, product_id, split, source,
             features.astype(np.float32).tobytes(), now()))
    return split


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
            "SELECT label, features FROM images WHERE split = ?", (split,)).fetchall()
    if not rows:
        return np.zeros((0, 1280), np.float32), np.zeros(0, int)
    X = np.stack([np.frombuffer(r["features"], dtype=np.float32) for r in rows])
    y = np.array([1 if r["label"] == "defective" else 0 for r in rows])
    return X, y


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


def add_inspection(row: dict):
    with db() as c:
        c.execute(
            "INSERT INTO inspections VALUES (:id,:filename,:probability,:predicted,"
            ":zone,:model_version,:inference_ms,NULL,:created_at)", row)


def get_inspection(insp_id):
    with db() as c:
        r = c.execute("SELECT * FROM inspections WHERE id = ?", (insp_id,)).fetchone()
        return dict(r) if r else None


def set_feedback(insp_id, label):
    with db() as c:
        c.execute("UPDATE inspections SET feedback_label = ? WHERE id = ?",
                  (label, insp_id))


def review_queue(limit=50):
    """Uncertainty sampling: unlabeled inspections closest to 0.5 first."""
    with db() as c:
        rows = c.execute(
            "SELECT * FROM inspections WHERE feedback_label IS NULL "
            "ORDER BY ABS(probability - 0.5) ASC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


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
