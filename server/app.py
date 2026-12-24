"""Mobil uygulamanın sunucusu. Çalıştır: ./run_server.sh

Yüklenen fotoğraflar yalnızca bellekte işlenir, diske yazılmaz.
"""
import base64
import sys
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from dfu.pipeline import classify_tissue, segment  # noqa: E402
from dfu.tissue import TISSUES  # noqa: E402

MAX_BYTES = 25 * 1024 * 1024
MAX_SIDE = 1600
TISSUE_COLORS = ((75, 43, 217), (5, 183, 242), (219, 91, 59))  # BGR, TISSUES sırasıyla; mobile/src/ui.tsx ile aynı

app = FastAPI(title="Yara segmentasyonu")
model_lock = Lock()  # GPU'da aynı anda tek tahmin


def decode(raw: bytes) -> np.ndarray:
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Fotoğraf çok büyük (en fazla 25 MB).")
    # IMREAD_COLOR, EXIF yönünü uygular; böylece dikey çekimler doğru açılır.
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if image is None:
        raise HTTPException(400, "Dosya okunamadı. JPEG veya PNG bir fotoğraf seç.")
    if min(image.shape[:2]) < 32:
        raise HTTPException(400, "Fotoğraf çok küçük (en az 32 piksel olmalı).")
    scale = MAX_SIDE / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def jpeg(image: np.ndarray) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()


def draw(image: np.ndarray, wound: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    out = image.copy()
    width = max(2, round(max(image.shape[:2]) / 320))
    for code, color in enumerate(TISSUE_COLORS):
        region = wound & (tissue == code)
        out[region] = (0.6 * out[region] + 0.4 * np.array(color)).astype(np.uint8)
    contours, _ = cv2.findContours(wound.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), width, cv2.LINE_AA)
    return out


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/segment")
async def segment_route(photo: UploadFile | None = None):
    if photo is None:
        raise HTTPException(400, "Fotoğraf gönderilmedi.")
    image = decode(await photo.read(MAX_BYTES + 1))
    with model_lock:
        wound, _ = segment(image, "unet")
        tissue = classify_tissue(image, wound) if wound.any() else None
    area = int(wound.sum())
    tissues = []
    if area:
        counts = np.bincount(tissue[wound], minlength=len(TISSUES))
        tissues = sorted(({"id": t, "percent": round(100 * int(n) / area, 1)} for t, n in zip(TISSUES, counts)),
                         key=lambda t: -t["percent"])
    return {"overlay": jpeg(draw(image, wound, tissue) if area else image), "width": image.shape[1],
            "height": image.shape[0], "found": area > 0, "area_px": area,
            "area_percent": round(100 * area / wound.size, 3), "tissues": tissues}
