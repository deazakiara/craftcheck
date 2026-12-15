"""Classification head, training/evaluation and the decision rule.

The head is one sigmoid neuron on top of the 1280 MobileNetV2 features,
trained with binary cross-entropy (= logistic regression). This is the
"frozen backbone" stage of the transfer-learning plan in the proposal.
Class weights are balanced so a smaller defective class is not ignored.
"""
import json
import time
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.preprocessing import StandardScaler

from . import config

LABELS = ("acceptable", "defective")       # 0, 1  (1 = positive class)
C_CANDIDATES = (0.01, 0.1, 1.0, 10.0)      # regularization strengths to try


@dataclass
class Head:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray      # (1280,)
    intercept: float
    version: int = 0

    def prob(self, feats: np.ndarray) -> np.ndarray:
        """Probability of 'defective' for a (n, 1280) array."""
        z = ((feats - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def cam(self, fmap: np.ndarray) -> np.ndarray:
        """Class activation map: per-region contribution to 'defective'."""
        w = self.coef / self.scale
        return np.tensordot(w, fmap, axes=([0], [0]))  # (7, 7)

    def save(self, path):
        np.savez(path, mean=self.mean, scale=self.scale, coef=self.coef,
                 intercept=np.array([self.intercept]))

    @classmethod
    def load(cls, path, version=0):
        d = np.load(path)
        return cls(d["mean"], d["scale"], d["coef"], float(d["intercept"][0]),
                   version)


def decide(p: float, t_low: float, t_high: float) -> dict:
    """Confidence-based decision rule (proposal 2.2.2 F)."""
    predicted = "defective" if p >= 0.5 else "acceptable"
    if p >= t_high:
        zone = "defective"
    elif p <= t_low:
        zone = "acceptable"
    else:
        zone = "review"
    confidence = p if predicted == "defective" else 1 - p
    return {"probability_defective": round(float(p), 4),
            "predicted": predicted,
            "confidence": round(float(confidence), 4),
            "needs_review": zone == "review",
            "zone": zone}


def metrics(y_true, prob, threshold=0.5) -> dict | None:
    if len(y_true) == 0:
        return None
    y_pred = (np.asarray(prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        # rows = actual (acceptable, defective), cols = predicted
        "confusion_matrix": cm.tolist(),
    }


class NotEnoughData(ValueError):
    pass


def train(X_train, y_train, X_val, y_val):
    """Fit the head; choose C on the validation set (best F1, then recall)."""
    y_train = np.asarray(y_train)
    if len(set(y_train.tolist())) < 2 or min(np.bincount(y_train, minlength=2)) < 3:
        raise NotEnoughData(
            "Need at least 3 training photos of BOTH classes "
            "(acceptable and defective) in the training split.")
    scaler = StandardScaler().fit(X_train)
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    Xs = (X_train - scaler.mean_) / scale

    best = None
    for c in C_CANDIDATES:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
        clf.fit(Xs, y_train)
        if len(y_val) and len(set(np.asarray(y_val).tolist())) == 2:
            pv = clf.predict_proba((X_val - scaler.mean_) / scale)[:, 1]
            m = metrics(y_val, pv)
            score = (m["f1"], m["recall"], -abs(np.log10(c)))
        else:
            score = (0, 0, -abs(np.log10(c)))  # no usable val set: prefer C=1
        if best is None or score > best[0]:
            best = (score, c, clf)
    _, c, clf = best
    head = Head(scaler.mean_.astype(np.float32), scale.astype(np.float32),
                clf.coef_[0].astype(np.float32), float(clf.intercept_[0]))
    return head, c


def summarize(head: Head, splits: dict) -> dict:
    """Metrics for each split + average head inference time."""
    out = {}
    for name, (X, y) in splits.items():
        out[name] = metrics(y, head.prob(X)) if len(y) else None
    return json.loads(json.dumps(out))


def time_inference(fn, n=5) -> float:
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000
