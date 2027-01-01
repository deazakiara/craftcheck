"""Check validation-only acceptance limits, persistence, and review routing."""
import io

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CRAFTCHECK_DATA_DIR", str(tmp_path))


@pytest.mark.parametrize(("defects", "expected"), [
    ([.12] * 5, .10),
    ([.10] + [.9] * 4, .05),
    ([.03] + [.9] * 4, .02),
    ([.02] + [.9] * 4, .01),
    ([.005] + [.9] * 4, .01),
    ([.005] + [.9] * 19, .10),  # one in twenty meets the empirical target
])
def test_highest_cutoff_meeting_target(defects, expected):
    from app.classifier import choose_acceptance_cap
    assert choose_acceptance_cap([0]*5 + [1]*len(defects), [.01]*5 + defects) == expected


def test_empty_small_and_invalid_validation():
    from app.classifier import choose_acceptance_cap
    assert choose_acceptance_cap([], []) == .05
    assert choose_acceptance_cap([1]*10, [.8]*10) == .05
    assert choose_acceptance_cap([0]*5 + [1]*4, [.4]*9) == .05
    with pytest.raises(ValueError):
        choose_acceptance_cap([1], [np.nan])


def test_legacy_load_and_validation_warning(tmp_path):
    from app.classifier import Head, acceptance_summary, effective_low
    head = Head(np.zeros(1), np.ones(1), np.ones(1), 0.)
    head.save(tmp_path / "legacy.npz")
    saved = Head.load(tmp_path / "legacy.npz")
    assert saved.acceptance_cap is None
    assert effective_low(saved, .30) == .05
    assert effective_low(saved, .02) == .02
    head.acceptance_cap = .01
    head.save(tmp_path / "strict.npz")
    strict = Head.load(tmp_path / "strict.npz")
    assert effective_low(strict, .10) == .01
    report = acceptance_summary(strict, np.array([[-8.]]*6 + [[8.]]*4), [0]*5 + [1]*5)
    assert report["target_met"] is False
    assert report["accepted_defective"] == 1


def test_saved_limit_governs_inspection_and_review(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from PIL import Image
    from app import classifier, main, storage, config
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "check.db")
    monkeypatch.setattr(config, "INSPECT_DIR", tmp_path)
    monkeypatch.setattr(config, "ADMIN_KEY", "")
    monkeypatch.setattr(main, "_head", None)
    storage.init()
    head = classifier.Head(np.zeros(1), np.ones(1), np.ones(1), -2.5,
                           acceptance_cap=.05)
    path = tmp_path / "head.npz"
    head.save(path)
    storage.add_model(path, 1., {})
    class Backbone:
        def feature_map(self, image):
            return np.zeros((1, 7, 7), np.float32)
    monkeypatch.setattr(main, "backbone", Backbone)
    img = Image.new("RGB", (224, 224), "gray")
    img.paste("white", (40, 40, 184, 184))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    with TestClient(main.app) as client:
        saved = client.put("/api/settings", json={"t_low": .30, "t_high": .70}).json()
        assert saved["effective_t_low"] == .05
        res = client.post("/api/inspect", files={"file": ("part.png", buf.getvalue())})
        assert res.status_code == 200
        result = res.json()
        assert .05 < result["probability_defective"] < .10
        assert result["zone"] == "review" and result["needs_review"]
        assert result["thresholds"]["t_low"] == .05
        assert [r["id"] for r in client.get("/api/review").json()] == [result["id"]]


def test_low_score_reviews_cannot_be_crowded_out(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from app import config, main, storage
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "queue.db")
    monkeypatch.setattr(config, "ADMIN_KEY", "")
    storage.init()
    with storage.db() as c:
        c.executemany(
            "INSERT INTO inspections (id, filename, probability, predicted, zone, "
            "model_version, inference_ms, created_at) VALUES (?, 'x.jpg', ?, ?, ?, 1, 1, 'now')",
            [(str(i), .75, 'defective', 'defective') for i in range(60)] +
            [(str(i), .02, 'acceptable', 'review') for i in range(60, 115)])
    with TestClient(main.app) as client:
        queue = client.get("/api/review").json()
        assert len(queue) == 50 and all(r["zone"] == "review" for r in queue)
        assert client.get("/api/review/count").json()["pending"] == 55
        assert client.put("/api/settings", json={"t_low": .1, "t_high": .1}).status_code == 400
