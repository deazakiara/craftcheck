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
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.preprocessing import StandardScaler

from . import config

LABELS = ("acceptable", "defective")       # 0, 1  (1 = positive class)
C_CANDIDATES = (0.01, 0.1, 1.0, 10.0)      # regularization strengths to try
ACCEPTANCE_CAPS = (0.10, 0.05, 0.02, 0.01)  # highest to lowest defect score
FALLBACK_CAP = 0.05
MIN_VALIDATION_PER_CLASS = 5
MAX_VALIDATION_MISS_RATE = 0.05


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _fit_screen(views):
    """Learn the visual range of the enrolled products from training data alone.

    Compare each embedding to the centroid of all OTHER photos in its view.
    Set a conservative lower cosine similarity limit per view. A new photo
    may match any view. This detects unusual inputs, not a product taxonomy.
    """
    centers, limits = [], []
    for features in views:
        vectors = _unit(features)
        total = vectors.sum(axis=0)
        similarities = (vectors * _unit(total - vectors)).sum(axis=1)
        centers.append(_unit(total))
        # Leave some tolerance for valid products unlike the training examples.
        limits.append(max(0.0, float(np.percentile(similarities, 1)) - 0.06))
    return np.stack(centers), np.array(limits, dtype=np.float32)


@dataclass
class Head:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray      # (1280,)
    intercept: float
    version: int = 0
    centers: np.ndarray | None = None
    limits: np.ndarray | None = None
    acceptance_cap: float | None = None

    def prob(self, feats: np.ndarray) -> np.ndarray:
        """Probability of 'defective' for a (n, 1280) array."""
        z = ((feats - self.mean) / self.scale) @ self.coef + self.intercept
        return expit(z)

    def supported(self, feats: np.ndarray) -> np.ndarray:
        """Return one boolean per photo. Legacy heads need retraining for this check."""
        if self.centers is None:
            return np.ones(len(feats), dtype=bool)
        matches = _unit(feats) @ self.centers.T
        return (matches >= self.limits).any(axis=1)

    def cam(self, fmap: np.ndarray) -> np.ndarray:
        """Class activation map: per-region contribution to 'defective'."""
        w = self.coef / self.scale
        return np.tensordot(w, fmap, axes=([0], [0]))  # (7, 7)

    def save(self, path):
        screen = {} if self.centers is None else dict(centers=self.centers, limits=self.limits)
        if self.acceptance_cap is not None:
            screen["acceptance_cap"] = np.array([self.acceptance_cap], dtype=np.float64)
        np.savez(path, mean=self.mean, scale=self.scale, coef=self.coef,
                 intercept=np.array([self.intercept]), **screen)

    @classmethod
    def load(cls, path, version=0):
        with np.load(path, allow_pickle=False) as d:
            cap = float(d["acceptance_cap"][0]) if "acceptance_cap" in d else None
            return cls(d["mean"], d["scale"], d["coef"], float(d["intercept"][0]),
                       version, d.get("centers"), d.get("limits"), cap)


def choose_acceptance_cap(labels, probabilities):
    """Limit approvals using original validation photos, never test data.

    The goal is empirical. Even the strictest cutoff can miss defects.
    A small, fixed grid avoids fitting a boundary to one validation photo.
    """
    y = np.asarray(labels)
    scores = np.asarray(probabilities, dtype=float)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite validation score per label.")
    bad = scores[y == 1]
    if min(len(bad), np.count_nonzero(y == 0)) < MIN_VALIDATION_PER_CLASS:
        return FALLBACK_CAP
    for cap in ACCEPTANCE_CAPS:
        if np.count_nonzero(bad <= cap) <= len(bad) * MAX_VALIDATION_MISS_RATE:
            return cap
    return ACCEPTANCE_CAPS[-1]


def effective_low(head, configured_t_low):
    """A saved user setting can tighten the limit, including for legacy heads."""
    cap = getattr(head, "acceptance_cap", None)
    return min(configured_t_low, FALLBACK_CAP if cap is None else cap)


def acceptance_summary(head, features, labels):
    """Describe the cap independent of operator settings and the product screen."""
    y = np.asarray(labels)
    cap = head.acceptance_cap
    scores = head.prob(features).astype(float) if len(y) else np.empty(0)
    n_bad = int(np.count_nonzero(y == 1))
    n_good = int(np.count_nonzero(y == 0))
    missed = int(np.count_nonzero((y == 1) & (scores <= cap)))
    sufficient = min(n_bad, n_good) >= MIN_VALIDATION_PER_CLASS
    return {"cap": cap, "source": "validation" if sufficient else "fallback",
            "validation_defective": n_bad, "validation_good": n_good,
            "accepted_defective": missed,
            "target_rate": MAX_VALIDATION_MISS_RATE,
            "target_met": missed <= n_bad * MAX_VALIDATION_MISS_RATE if sufficient else None}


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


def train(X_train, y_train, X_val, y_val, *, augmented=None):
    """Fit on originals and optional (views, photos, features) training embeddings."""
    y_train = np.asarray(y_train)
    if len(set(y_train.tolist())) < 2 or min(np.bincount(y_train, minlength=2)) < 3:
        raise NotEnoughData(
            "Need at least 3 training photos of BOTH classes "
            "(acceptable and defective) in the training split.")
    # Validate real sample counts before expanding the training split.
    views = [X_train]
    if augmented is not None:
        if augmented.ndim != 3 or augmented.shape[1:] != X_train.shape:
            raise ValueError("Augmented features do not match the original training photos.")
        views.extend(augmented)
        X_train = np.concatenate(views)
        y_train = np.tile(y_train, len(views))
    centers, limits = _fit_screen(views)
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
                clf.coef_[0].astype(np.float32), float(clf.intercept_[0]),
                centers=centers, limits=limits)
    head.acceptance_cap = choose_acceptance_cap(
        y_val, head.prob(X_val) if len(y_val) else [])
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
