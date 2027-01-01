"""Check camera framing before training or recording any inspection."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setenv("CRAFTCHECK_DATA_DIR", str(tmp_path))


def frame():
    # Textured, non-square image with a contrasting product at the center.
    rng = np.random.default_rng(17)
    img = Image.fromarray(rng.integers(80, 155, (280, 460, 3), dtype=np.uint8))
    img.paste("navy", (100, 55, 360, 225))
    return img


@pytest.mark.parametrize("turns, color, width", [
    (0, "black", .10), (1, "white", .25), (2, "maroon", .35), (3, "black", .50),
])
def test_blocked_edges_after_jpeg_resize(turns, color, width):
    from app.vision import load_image, quality_issue
    img = frame()
    img.paste(color, (0, 0, round(width * img.width), img.height))
    buf = io.BytesIO()
    img.rotate(turns * 90, expand=True).save(buf, "JPEG", quality=75)
    assert "blocked" in quality_issue(load_image(buf.getvalue()))


def test_slight_noise_in_cover():
    from app.vision import quality_issue
    img = frame()
    rng = np.random.default_rng(7)
    cover = rng.integers(27, 39, (img.height, 90, 3), dtype=np.uint8)
    img.paste(Image.fromarray(cover))
    assert "blocked" in quality_issue(img)


@pytest.mark.parametrize("shape", ["corner", "slanted", "partial", "curved"])
def test_obstructions_need_not_span_the_whole_frame(shape):
    from app.vision import quality_issue
    img = frame()
    draw = ImageDraw.Draw(img)
    if shape == "corner":
        draw.polygon([(0, 0), (280, 0), (0, 190)], fill="tomato")
    elif shape == "slanted":
        draw.polygon([(0, 0), (460, 0), (460, 130), (0, 25)], fill="black")
    elif shape == "partial":
        draw.rectangle((330, 60, 460, 225), fill="white")
    else:
        draw.ellipse((76, 168, 380, 372), fill="tan")
    assert "blocked" in quality_issue(img)


def test_edge_cover_can_match_backdrop_luminance():
    from app.vision import quality_issue
    img = Image.new("RGB", (224, 224), (76, 76, 76))
    img.paste("white", (70, 60, 154, 164))
    assert quality_issue(img) is None
    # Red and this gray both convert to luma 76.
    img.paste("red", (0, 0, 50, 224))
    assert "blocked" in quality_issue(img)


def test_normal_backdrops_thin_borders_and_gradual_shadows():
    from app.vision import quality_issue
    img = frame()
    assert quality_issue(img) is None
    img.paste("black", (0, 0, 10, img.height))
    assert quality_issue(img) is None
    for background in ("black", "white"):
        img = Image.new("RGB", (320, 320), background)
        img.paste("tomato", (55, 21, 265, 299))
        assert quality_issue(img) is None
    gradient = np.linspace(24, 180, 320, dtype=np.uint8)
    shadow = Image.fromarray(np.tile(gradient, (320, 1)))
    shadow.paste(235, (80, 80, 240, 240))
    assert quality_issue(shadow) is None


def test_blocked_photo_gets_no_score_record_or_training_sample(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main

    def unexpected(*args, **kwargs):
        pytest.fail("A covered frame reached inference or storage")

    monkeypatch.setattr(main.config, "ADMIN_KEY", "")
    monkeypatch.setattr(main, "current_head", lambda: SimpleNamespace(version=2))
    monkeypatch.setattr(main, "backbone", unexpected)
    monkeypatch.setattr(main.storage, "add_inspection", unexpected)
    monkeypatch.setattr(main.storage, "add_images", unexpected)
    img = frame()
    img.paste("white", (0, 0, img.width, 80))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    upload = ("covered.png", buf.getvalue(), "image/png")
    with TestClient(main.app) as client:
        response = client.post("/api/inspect", files={"file": upload})
        assert response.status_code == 200
        body = response.json()
        assert body["zone"] == "retake" and "blocked" in body["message"]
        assert body["predicted"] is body["probability_defective"] is None
        assert not body["needs_review"] and "id" not in body and "heatmap" not in body
        response = client.post("/api/images", files={"files": upload},
                               data={"label": "acceptable"})
        assert response.status_code == 400 and "blocked" in response.json()["detail"]
