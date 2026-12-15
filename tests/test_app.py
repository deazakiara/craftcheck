"""End-to-end test: upload synthetic photos, train, inspect, give feedback."""
import io
import os
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["CRAFTCHECK_DATA_DIR"] = str(tmp_path_factory.mktemp("data"))
    os.environ["CRAFTCHECK_ADMIN_KEY"] = "test-key"
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


ADMIN = {"X-Admin-Key": "test-key"}


def jpg(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


def test_status_empty(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    assert r.json()["model"] is None
    assert client.get("/").status_code == 200


def test_admin_required(client):
    r = client.post("/api/train")
    assert r.status_code == 401


def test_rejects_invalid_image(client):
    r = client.post("/api/images", headers=ADMIN, data={"label": "acceptable"},
                    files=[("files", ("x.jpg", b"not an image", "image/jpeg"))])
    assert r.status_code == 400


def test_train_requires_both_classes(client):
    r = client.post("/api/train", headers=ADMIN)
    assert r.status_code == 400


def test_full_flow(client):
    from make_demo_data import candle
    rng = random.Random(1)
    for i in range(24):
        for label, defect in (("acceptable", None), ("defective", ["crack", "bubbles", "chip"][i % 3])):
            r = client.post("/api/images", headers=ADMIN,
                            data={"label": label, "product_id": f"{label}-{i}"},
                            files=[("files", (f"{i}.jpg", jpg(candle(rng, defect)), "image/jpeg"))])
            assert r.status_code == 200, r.text

    counts = client.get("/api/status").json()["dataset"]
    assert sum(v for s in counts.values() for v in s.values()) == 48

    r = client.post("/api/train", headers=ADMIN)
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["train"]["accuracy"] > 0.8
    assert m["version"] == 1

    r = client.post("/api/inspect",
                    files={"file": ("c.jpg", jpg(candle(rng, "crack")), "image/jpeg")})
    assert r.status_code == 200, r.text
    out = r.json()
    assert 0 <= out["probability_defective"] <= 1
    assert out["zone"] in ("acceptable", "defective", "review")
    assert out["heatmap"].startswith("data:image/png;base64,")
    assert client.get(out["image_url"]).status_code == 200

    r = client.post(f"/api/inspections/{out['id']}/feedback", headers=ADMIN,
                    json={"label": "defective"})
    assert r.status_code == 200
    assert client.post(f"/api/inspections/{out['id']}/feedback", headers=ADMIN,
                       json={"label": "defective"}).status_code == 409


def test_decision_rule():
    from app.classifier import decide
    assert decide(0.9, 0.3, 0.7)["zone"] == "defective"
    assert decide(0.1, 0.3, 0.7)["zone"] == "acceptable"
    assert decide(0.5, 0.3, 0.7)["needs_review"] is True


def test_media_path_traversal(client):
    assert client.get("/media/images/..%2Fcraftcheck.db").status_code == 404


def test_settings_validation(client):
    assert client.put("/api/settings", headers=ADMIN,
                      json={"t_low": 0.8, "t_high": 0.2}).status_code == 400
    assert client.put("/api/settings", headers=ADMIN,
                      json={"t_low": 0.25, "t_high": 0.75}).status_code == 200
