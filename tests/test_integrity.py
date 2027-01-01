"""API and SQLite regression tests, with an independent database per test."""
import io
import random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("CRAFTCHECK_DATA_DIR", str(tmp_path / "bootstrap"))
    monkeypatch.setenv("CRAFTCHECK_ADMIN_KEY", "test-key")
    from app import config, main, storage, vision

    for key in ("IMAGE_DIR", "INSPECT_DIR", "MODEL_DIR"):
        (tmp_path / key).mkdir()
        monkeypatch.setattr(config, key, tmp_path / key)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(config, "ADMIN_KEY", "test-key")
    storage.init()
    # Exercise the real upload, inspection and feedback paths without needing
    # model weights or tying concurrency tests to a particular prediction.
    net = SimpleNamespace(
        feature_map=lambda img: np.ones((1280, 7, 7), np.float32),
        augment=lambda img: np.ones((len(vision.VARIANTS), 1280), np.float32))
    head = SimpleNamespace(
        version=1, supported=lambda x: [True], prob=lambda x: [0.5],
        cam=lambda x: np.ones((7, 7), np.float32))
    monkeypatch.setattr(main, "backbone", lambda: net)
    monkeypatch.setattr(main, "current_head", lambda: head)
    with TestClient(main.app, headers={"X-Admin-Key": "test-key"}) as client:
        yield client, storage, config


def photo(seed):
    from scripts.make_demo_data import candle
    buf = io.BytesIO()
    img = candle(random.Random(seed), None) if seed else Image.new("RGB", (256, 256))
    img.save(buf, "JPEG")
    return buf.getvalue()


def upload(client, *images, product="", label="acceptable"):
    return client.post("/api/images", data={"label": label, "product_id": product},
                       files=[("files", ("x.jpg", img, "image/jpeg")) for img in images])


def inspect(client, img, product=""):
    response = client.post("/api/inspect", data={"product_id": product},
                           files={"file": ("x.jpg", img, "image/jpeg")})
    assert response.status_code == 200, response.text
    return response.json()


def test_bad_batches_and_retries_are_atomic(local):
    client, storage, config = local
    for bad in (b"corrupt", photo(0)):
        assert upload(client, photo(1), bad).status_code == 400
        assert not storage.list_images()
        assert not list(config.IMAGE_DIR.iterdir())

    first = upload(client, photo(1), photo(1)).json()
    assert len(first["added"]) == len(first["skipped"]) == 1
    retry = upload(client, photo(1)).json()
    assert not retry["added"]
    assert retry["skipped"][0]["id"] == first["added"][0]["id"]
    # The second item conflicts inside the transaction, after writing item 1.
    assert upload(client, photo(2), photo(1), label="defective").status_code == 409
    assert len(storage.list_images()) == len(list(config.IMAGE_DIR.iterdir())) == 1


def test_one_feedback_write_per_inspection_and_per_photo(local, monkeypatch):
    client, storage, config = local
    img = photo(3)
    first = inspect(client, img, "item-3")
    url = f"/api/inspections/{first['id']}/feedback"
    assert client.post(url, json={"label": "acceptable", "product_id": "other"}).status_code == 409

    # Both reviewers see an unclaimed inspection before either starts its write.
    ready = Barrier(2, timeout=15)
    commit = storage.add_images

    def race(*args, **kwargs):
        ready.wait()
        return commit(*args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(storage, "add_images", race)
        responses = list(pool.map(lambda _: client.post(url, json={"label": "acceptable"}), range(2)))
    assert sorted(r.status_code for r in responses) == [200, 409]
    assert storage.get_inspection(first["id"])["feedback_label"] == "acceptable"

    second = inspect(client, img)
    assert second["product_id"] == "item-3"
    url = f"/api/inspections/{second['id']}/feedback"
    assert client.post(url, json={"label": "defective"}).status_code == 409
    assert storage.get_inspection(second["id"])["feedback_label"] is None
    assert client.post(url, json={"label": "acceptable"}).json()["added"] is False
    assert len(upload(client, img).json()["skipped"]) == 1
    assert len(storage.list_images()) == len(list(config.IMAGE_DIR.iterdir())) == 1


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_keep_related_views_and_augment_only_training(local, split):
    client, storage, _ = local
    item = next(str(i) for i in range(1000) if storage.split_for(str(i)) == split)
    res = upload(client, photo(4), photo(5), product=item)
    assert len(res.json()["added"]) == 2
    assert upload(client, photo(4), product="other").status_code == 409
    anon = inspect(client, photo(6))
    assert anon["product_id_generated"]
    res = client.post(f"/api/inspections/{anon['id']}/feedback",
                      json={"label": "acceptable", "product_id": item})
    assert res.json()["added"] is True
    assert storage.get_inspection(anon["id"])["product_id"] == item
    rows = storage.list_images()
    assert len(rows) == 3
    assert {(r["split"], r["product_id"]) for r in rows} == {(split, item)}
    for row in rows:
        aug = storage.get_image(row["id"])["augmented"]
        assert (aug is not None) == (split == "train")


def test_legacy_data_migrates_in_place(local, monkeypatch):
    client, storage, config = local
    from app import main, vision
    monkeypatch.setattr(config, "DB_PATH", config.DB_PATH.with_name("legacy.db"))
    img = photo(7)
    jpeg = main.photo_bytes(vision.load_image(img))
    (config.IMAGE_DIR / "old.jpg").write_bytes(jpeg)
    with storage.db() as c:
        c.execute("CREATE TABLE images(id,filename,label,product_id,split,source,features,created_at)")
        c.execute("INSERT INTO images VALUES('old','old.jpg','acceptable','abc','train',"
                  "'upload',?,'2026-01-01')", (np.zeros(1280, np.float32).tobytes(),))
        c.execute("CREATE TABLE inspections(id,filename,probability,predicted,zone,"
                  "model_version,inference_ms,feedback_label,created_at)")
    storage.init()
    storage.init()
    assert storage.training_rows()[0]["augmented"] is None
    assert upload(client, img).json()["skipped"][0]["id"] == "old"
    assert inspect(client, img)["product_id"] == "abc"
    main.training_data()
    assert storage.training_rows()[0]["augmented"] is not None
