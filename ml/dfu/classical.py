"""Klasik görüntü işleme yöntemleri. Hepsi BGR görüntü alır, bool maske döndürür.

Hiçbir yöntem uzman maskesini görmez; GrabCut ve aktif kontur, başlangıç
bölgesini otomatik Otsu + morfoloji adayından alır.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.segmentation import inverse_gaussian_gradient, morphological_geodesic_active_contour


@dataclass(frozen=True)
class Params:
    """Yalnızca eğitim bölümünde seçilen ayarlar (bkz. ml/tune_classical.py)."""
    red_weight: float = 0.3        # kanal karışımı: 0 yalnız koyuluk, 1 yalnız kırmızılık
    background_sigma: float = 0    # aydınlatma tahmini için Gauss genişliği (0: kapalı)
    max_fraction: float = 0.2      # aday, ayağın bu oranından büyükse Otsu yinelenir
    open_size: int = 3
    close_size: int = 25
    center_weight: float = 1.0     # aday seçiminde ayak kenarından uzaklık
    solidity_weight: float = 2.0   # aday seçiminde dolgunluk (parmak arası boşlukları eler)
    grabcut_margin: float = 0.1    # aday kutusunun çevresine eklenen pay
    snake_iterations: int = 60
    snake_balloon: int = -1


PARAMS = Params()
MIN_CONTRAST = 10  # bundan düz bir deride eşiklenecek bir şey yoktur


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _otsu_value(values: np.ndarray) -> float:
    return cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]


def _largest(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _fill(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, cv2.FILLED)
    return out.astype(bool)


def foot_region(bgr: np.ndarray) -> np.ndarray:
    """Ten rengi (YCrCb Cr kanalı) üzerinde Otsu ile ayağı arka plandan ayırır."""
    cr = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[..., 1], (7, 7), 0)
    # Çok kırmızı yara dokusu eşiği yukarı çekip deriyi dışarıda bırakmasın.
    cr = np.minimum(cr, np.uint8(np.percentile(cr, 90)))
    mask = cr > _otsu_value(cr)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(25)) > 0
    return _fill(_largest(mask))


def feature_map(bgr: np.ndarray, foot: np.ndarray, p: Params) -> np.ndarray:
    """Çevresindeki deriden daha koyu/kırmızı pikselleri parlak gösteren 8 bit kanal."""
    lab = cv2.cvtColor(cv2.medianBlur(bgr, 5), cv2.COLOR_BGR2LAB).astype(np.float32)
    f = (1 - p.red_weight) * (255 - lab[..., 0]) + p.red_weight * 3 * lab[..., 1]
    if p.background_sigma:
        # Yalnız ayak piksellerinden hesaplanan yerel ortalama = yavaş değişen aydınlatma.
        # Çok geniş bir bulanıklaştırma olduğu için 1/4 boyutta hesaplanır.
        w = foot.astype(np.float32)
        h0, w0 = foot.shape
        small = (max(1, w0 // 4), max(1, h0 // 4))
        blur = [cv2.GaussianBlur(cv2.resize(x, small, interpolation=cv2.INTER_AREA), (0, 0), p.background_sigma / 4)
                for x in (f * w, w)]
        f = f - cv2.resize(blur[0] / (blur[1] + 1e-3), (w0, h0))
    else:
        f = f - (float(f[foot].mean()) if foot.any() else 0)
    return np.clip(f + 100, 0, 255).astype(np.uint8)


def otsu(bgr: np.ndarray, p: Params = PARAMS) -> np.ndarray:
    """Ham taban çizgisi: gri seviye Otsu, koyu taraf yara kabul edilir."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return gray <= _otsu_value(gray)


def otsu_morph(bgr: np.ndarray, p: Params = PARAMS) -> np.ndarray:
    foot = foot_region(bgr)
    inner = cv2.erode(foot.astype(np.uint8), _ellipse(15), borderValue=0) > 0
    if inner.sum() < 100:
        return np.zeros(foot.shape, bool)
    f = feature_map(bgr, foot, p)
    if np.ptp(f[inner]) < MIN_CONTRAST:
        return np.zeros(foot.shape, bool)
    t = _otsu_value(f[inner])
    while (upper := f[inner & (f > t)]).size > p.max_fraction * inner.sum():
        higher = _otsu_value(upper)
        if higher <= t or not (upper > higher).any():
            break
        t = higher
    mask = (inner & (f > t)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(p.open_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(p.close_size))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros(foot.shape, bool)
    # En iyi aday: büyük, çevresinden belirgin ve ayağın içlerinde olan bileşen.
    depth = cv2.distanceTransform(foot.astype(np.uint8), cv2.DIST_L2, 5)
    depth /= depth.max() + 1e-6
    foot_mean = float(f[inner].mean())
    candidates = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:15]
    scores = []
    for i in candidates:
        region = labels == i
        contrast = max(float(f[region].mean()) - foot_mean, 1.0)
        points = cv2.findNonZero(region.astype(np.uint8))
        hull_area = cv2.contourArea(cv2.convexHull(points)) + 1
        solidity = min(1.0, stats[i, cv2.CC_STAT_AREA] / hull_area)
        scores.append(np.sqrt(stats[i, cv2.CC_STAT_AREA]) * contrast
                      * float(depth[region].mean()) ** p.center_weight * solidity ** p.solidity_weight)
    return _fill(labels == candidates[int(np.argmax(scores))])


def grabcut(bgr: np.ndarray, p: Params = PARAMS) -> np.ndarray:
    seed = otsu_morph(bgr, p)
    if seed.sum() < 20:
        return seed
    h, w = seed.shape
    x, y, bw, bh = cv2.boundingRect(seed.astype(np.uint8))
    mx, my = int(bw * p.grabcut_margin) + 10, int(bh * p.grabcut_margin) + 10
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[max(0, y - my):y + bh + my, max(0, x - mx):x + bw + mx] = cv2.GC_PR_BGD
    gc[seed] = cv2.GC_PR_FGD
    core = cv2.erode(seed.astype(np.uint8), _ellipse(5)) > 0
    gc[core] = cv2.GC_FGD
    if not (gc == cv2.GC_BGD).any():
        return seed
    cv2.setRNGSeed(0)
    cv2.grabCut(bgr, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    mask = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(3))
    return _fill(_largest(mask)) if mask.any() else seed


def active_contour(bgr: np.ndarray, p: Params = PARAMS) -> np.ndarray:
    """Otsu adayından başlayıp kenarlara oturan morfolojik jeodezik aktif kontur."""
    seed = otsu_morph(bgr, p)
    if seed.sum() < 20:
        return seed
    # Hız için yalnızca adayın çevresindeki pencere işlenir.
    x, y, bw, bh = cv2.boundingRect(seed.astype(np.uint8))
    pad = max(bw, bh) // 2 + 30
    window = np.s_[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad]
    f = feature_map(bgr, foot_region(bgr), p)[window].astype(np.float32) / 255
    edges = inverse_gaussian_gradient(f, alpha=200, sigma=2)
    snake = morphological_geodesic_active_contour(
        edges, p.snake_iterations, init_level_set=seed[window], smoothing=2,
        balloon=p.snake_balloon, threshold="auto")
    out = np.zeros(seed.shape, bool)
    out[window] = snake > 0
    return _fill(_largest(out)) if out.any() else seed


METHODS = {"otsu": otsu, "otsu_morph": otsu_morph, "grabcut": grabcut, "active_contour": active_contour}
