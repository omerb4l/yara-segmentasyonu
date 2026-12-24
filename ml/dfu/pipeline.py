"""Değerlendirme ve sunucunun ortak kullandığı tek giriş noktası."""
import time
from functools import lru_cache

import cv2
import numpy as np

from .classical import METHODS
from .tissue import TissueClassifier
from .unet import UNetSegmenter

WORK_LONG_SIDE = 640  # tüm yöntemler veri setinin çözünürlüğünde çalışır

LABELS = {
    "unet": "U-Net",
    "grabcut": "GrabCut",
    "active_contour": "Aktif kontur",
    "otsu_morph": "Otsu + morfoloji",
    "otsu": "Otsu",
}


@lru_cache(maxsize=1)
def get_unet() -> UNetSegmenter:
    return UNetSegmenter()


@lru_cache(maxsize=1)
def get_tissue() -> TissueClassifier:
    return TissueClassifier()


def classify_tissue(bgr: np.ndarray, wound: np.ndarray) -> np.ndarray:
    """Doku kodu haritası (bkz. tissue.TISSUES); yalnız wound içinde anlamlıdır."""
    return get_tissue()(bgr, wound)


def segment(bgr: np.ndarray, method: str) -> tuple[np.ndarray, float]:
    """Maskeyi girişin kendi boyutunda ve süreyi milisaniye olarak döndürür."""
    if method not in LABELS:
        raise KeyError(method)
    fn = get_unet() if method == "unet" else METHODS[method]
    h, w = bgr.shape[:2]
    scale = WORK_LONG_SIDE / max(h, w)
    start = time.perf_counter()
    work = bgr
    if scale != 1:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        work = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    mask = fn(work)
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask, (time.perf_counter() - start) * 1000
