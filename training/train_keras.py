"""Offline experiments for the report (run on a laptop or Google Colab).

Compares, on the SAME product-level split:
  * baseline   : simple CNN trained from scratch (proposal 2.2.2 C)
  * mobilenetv2: transfer learning, frozen backbone then fine-tuning (2.2.2 B)

Dataset folder layout (one sub-folder per class):
    dataset/acceptable/<product-id>__<anything>.jpg
    dataset/defective/<product-id>__<anything>.jpg
Photos whose name has no "__" are treated as their own product.

Example:
    pip install tensorflow scikit-learn
    python training/train_keras.py dataset --model baseline
    python training/train_keras.py dataset --model mobilenetv2
Results (metrics JSON + saved model) go to training/runs/<model>/.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

IMG = 224
CLASSES = ["acceptable", "defective"]


def split_for(product_id: str) -> str:
    """Same rule as the web app: 70/15/15 by product."""
    b = int(hashlib.sha1(product_id.encode()).hexdigest(), 16) % 100
    return "train" if b < 70 else "val" if b < 85 else "test"


def collect(root: Path):
    parts = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for label, cls in enumerate(CLASSES):
        for p in sorted((root / cls).glob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            product = p.stem.split("__")[0] if "__" in p.stem else p.stem
            paths, labels = parts[split_for(f"{cls}/{product}")]
            paths.append(str(p))
            labels.append(label)
    return parts


def make_ds(paths, labels, training, batch):
    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG, IMG))
        return img, tf.cast(label, tf.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels)).map(load, tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(len(paths), seed=42)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def augmentation():
    # Applied to the training set only (inside the model, active only in training)
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomBrightness(0.15),
        tf.keras.layers.RandomContrast(0.15),
    ], name="augmentation")


def build_baseline():
    inp = tf.keras.Input((IMG, IMG, 3))
    x = augmentation()(inp)
    x = tf.keras.layers.Rescaling(1 / 255.0)(x)
    for f in (32, 64, 128):
        x = tf.keras.layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out, name="baseline_cnn"), None


def build_mobilenet(weights):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG, IMG, 3), include_top=False, weights=weights)
    base.trainable = False
    inp = tf.keras.Input((IMG, IMG, 3))
    x = augmentation()(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out, name="mobilenetv2_transfer"), base


def class_weights(y):
    y = np.asarray(y)
    n, pos = len(y), max(1, int(y.sum()))
    neg = max(1, n - pos)
    return {0: n / (2 * neg), 1: n / (2 * pos)}


def evaluate(model, ds, y):
    if not len(y):
        return None
    p = model.predict(ds, verbose=0).ravel()
    pred = (p >= 0.5).astype(int)
    return {"n": len(y), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--model", choices=["baseline", "mobilenetv2"], default="mobilenetv2")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--fine-tune-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--weights", default="imagenet", help="'imagenet' or 'none' (testing only)")
    a = ap.parse_args()

    parts = collect(a.data)
    for k, (p, y) in parts.items():
        print(f"{k:5s}: {len(p)} images ({sum(y)} defective)")
    ds = {k: make_ds(p, y, k == "train", a.batch) for k, (p, y) in parts.items()}
    y_tr = parts["train"][1]

    if a.model == "baseline":
        model, base = build_baseline()
    else:
        model, base = build_mobilenet(None if a.weights == "none" else a.weights)

    callbacks = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True)]
    model.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.Recall(name="recall")])
    model.fit(ds["train"], validation_data=ds["val"], epochs=a.epochs,
              class_weight=class_weights(y_tr), callbacks=callbacks)

    if base is not None and a.fine_tune_epochs > 0:
        # Fine-tuning: unfreeze the top ~30 layers with a much smaller learning rate
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(tf.keras.optimizers.Adam(1e-5), "binary_crossentropy",
                      metrics=["accuracy", tf.keras.metrics.Recall(name="recall")])
        model.fit(ds["train"], validation_data=ds["val"], epochs=a.fine_tune_epochs,
                  class_weight=class_weights(y_tr), callbacks=callbacks)

    results = {k: evaluate(model, ds[k], parts[k][1]) for k in ds}
    one = next(iter(ds["test"].unbatch().batch(1)), None) if parts["test"][0] else None
    if one is not None:
        model.predict(one[0], verbose=0)
        t = time.perf_counter()
        for _ in range(10):
            model.predict(one[0], verbose=0)
        results["inference_ms"] = (time.perf_counter() - t) / 10 * 1000

    out = Path(__file__).parent / "runs" / a.model
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.keras")
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
