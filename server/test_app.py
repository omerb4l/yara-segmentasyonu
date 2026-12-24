import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dfu.data import load_image, load_split
from dfu.tissue import TISSUE_WEIGHTS
from dfu.unet import WEIGHTS
from server.app import app, decode

client = TestClient(app)
needs_model = pytest.mark.skipif(not (WEIGHTS.exists() and TISSUE_WEIGHTS.exists()), reason="model eğitilmedi")


def png(image):
    return cv2.imencode(".png", image)[1].tobytes()


def send(image_bytes):
    return client.post("/segment", files={"photo": ("a.jpg", image_bytes, "image/jpeg")})


def test_rejects_non_image_with_message():
    for raw in (b"not an image", b""):
        r = send(raw)
        assert r.status_code == 400 and r.json()["detail"]


def test_missing_photo():
    assert client.post("/segment").status_code == 400


def test_removed_routes_are_gone():
    assert all(client.get(p).status_code == 404 for p in ("/samples", "/results", "/compare"))


def test_exif_rotation_is_applied():
    # EXIF yön=6: 60x40 kayıtlı görüntü 40x60 (dikey) gösterilmeli.
    jpg = cv2.imencode(".jpg", np.zeros((40, 60, 3), np.uint8))[1].tobytes()
    exif = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0"
    raw = jpg[:2] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif + jpg[2:]
    assert decode(raw).shape[:2] == (60, 40)


@needs_model
def test_no_wound_returns_zero_area():
    r = send(png(np.full((300, 200, 3), 200, np.uint8))).json()
    assert r["found"] is False and r["area_px"] == 0 and r["tissues"] == []


@needs_model
def test_large_photo_is_downscaled():
    r = send(png(np.zeros((3000, 4000, 3), np.uint8))).json()
    assert (r["width"], r["height"]) == (1600, 1200)


@needs_model
def test_wound_photo_returns_tissue_shares():
    r = send(png(load_image(load_split()["test"][0]))).json()
    assert r["found"] and {t["id"] for t in r["tissues"]} == {"granulation", "slough", "necrosis"}
    shares = [t["percent"] for t in r["tissues"]]
    assert shares == sorted(shares, reverse=True) and abs(sum(shares) - 100) < 0.2
