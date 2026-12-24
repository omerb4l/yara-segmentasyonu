"""Segmentasyon ölçütleri. Maskeler bool HxW dizilerdir."""
import numpy as np


def score(pred: np.ndarray, gt: np.ndarray) -> dict:
    if pred.shape != gt.shape:
        raise ValueError(f"Maske boyutları farklı: {pred.shape} ve {gt.shape}")
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    p, g = int(pred.sum()), int(gt.sum())
    union = p + g - tp
    return {
        "dice": 2 * tp / (p + g) if p + g else 1.0,
        "iou": tp / union if union else 1.0,
        "precision": tp / p if p else float(g == 0),
        "recall": tp / g if g else 1.0,
        "area_pred": p,
        "area_gt": g,
        "area_abs_error": abs(p - g),
    }
