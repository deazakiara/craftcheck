"""Regression tests for training-only augmentation and declining unsuitable photos."""
import io

import numpy as np
import pytest
from PIL import Image


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setenv("CRAFTCHECK_DATA_DIR", str(tmp_path))


def test_training_views_preserve_channels_and_original():
    from app.vision import MEAN, STD, training_views
    pixels = np.zeros((1, 3, 12, 12), dtype=np.float32)
    pixels[0, 1, 4, 7] = 1
    offset = MEAN.reshape(1, 3, 1, 1)
    scale = STD.reshape(1, 3, 1, 1)
    x = (pixels - offset) / scale
    original = x.copy()
    dim, blur, turn, mirror, bright, half, clockwise = list(training_views(x))
    np.testing.assert_array_equal(x, original)
    np.testing.assert_allclose(dim * scale + offset, pixels * .70, atol=1e-6)
    assert 0 < (blur * scale + offset)[0, 1, 4, 7] < 1
    np.testing.assert_allclose(blur[:, 0], x[:, 0])
    np.testing.assert_array_equal(turn, np.rot90(x, axes=(2, 3)))
    np.testing.assert_array_equal(mirror, x[..., ::-1])
    np.testing.assert_allclose(bright * scale + offset, pixels, atol=1e-6)
    np.testing.assert_array_equal(half, np.rot90(x, 2, axes=(2, 3)))
    np.testing.assert_array_equal(clockwise, np.rot90(x, 3, axes=(2, 3)))


def test_augmented_copies_do_not_meet_minimum_sample_count():
    from app.classifier import NotEnoughData, train
    features = np.ones((4, 8), dtype=np.float32)
    with pytest.raises(NotEnoughData):
        train(features, [0, 0, 1, 1], features[:0], [],
              augmented=np.stack([features] * 4))


def test_screen_survives_reload_and_legacy_models_still_open(tmp_path):
    from app.classifier import Head, train
    x = np.array([[1, .1, 0], [1, .2, 0], [1, .3, 0],
                  [1, .5, 0], [1, .6, 0], [1, .7, 0]], dtype=np.float32)
    y = np.array([0, 0, 0, 1, 1, 1])
    other = np.array([[0, 0, 1]], dtype=np.float32)
    # Even when validation contains a different subject, the screen learns
    # exclusively from the training set.
    head, _ = train(x, y, other, [1], augmented=np.stack([x * .7]))
    head.save(tmp_path / "new.npz")
    restored = Head.load(tmp_path / "new.npz", 5)
    assert restored.version == 5
    assert restored.supported(x).all()
    assert not restored.supported(other).any()
    np.testing.assert_allclose(restored.prob(x), head.prob(x))
    legacy = Head(head.mean, head.scale, head.coef, head.intercept)
    legacy.save(tmp_path / "legacy.npz")
    old = Head.load(tmp_path / "legacy.npz")
    np.testing.assert_allclose(old.prob(x), head.prob(x))
    assert old.supported(other).all()


def test_exposure_flat_and_defocus_checks():
    from app.vision import quality_issue
    assert "dark" in quality_issue(Image.new("L", (224, 224), 12))
    assert "bright" in quality_issue(Image.new("L", (224, 224), 251))
    assert "contrast" in quality_issue(Image.new("L", (224, 224), 80))
    assert "larger" in quality_issue(Image.new("L", (10, 10)))
    gradient = Image.fromarray(np.tile(np.arange(224, dtype=np.uint8), (224, 1)))
    assert "blurry" in quality_issue(gradient)


def test_refusals_never_create_verdicts_images_or_review_items(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from app import classifier, main

    class Unrelated:
        def feature_map(self, img):
            return np.array([[[0.0]], [[1.0]]], dtype=np.float32)

    head = classifier.Head(np.zeros(2), np.ones(2), np.ones(2), 0, 3,
                           centers=np.array([[1, 0]]), limits=np.array([.8]))
    monkeypatch.setattr(main, "current_head", lambda: head)
    monkeypatch.setattr(main, "backbone", Unrelated)
    monkeypatch.setattr(main.config, "INSPECT_DIR", tmp_path)
    monkeypatch.setattr(main.storage, "add_inspection",
                        lambda *args: pytest.fail("A declined photo was recorded"))
    normal = Image.new("RGB", (224, 224), "black")
    normal.paste("white", (32, 32, 192, 192))
    hidden = normal.copy()
    hidden.putalpha(0)
    with TestClient(main.app) as client:
        for img, zone in [(normal, "unsupported"), (hidden, "retake")]:
            buf = io.BytesIO()
            img.save(buf, "PNG")
            r = client.post("/api/inspect", files={"file": ("fixture.png", buf.getvalue())})
            assert r.status_code == 200
            body = r.json()
            assert body["zone"] == zone and body["message"]
            assert body["predicted"] is body["probability_defective"] is None
            assert not body["needs_review"] and "heatmap" not in body and "id" not in body
    assert not list(tmp_path.glob("*.jpg"))
