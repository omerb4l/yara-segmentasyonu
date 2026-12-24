"""Yara maskesinin içindeki dokuyu sınıflandırır: granülasyon, slough, nekroz."""
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from .data import ROOT
from .unet import device, to_tensor

TISSUE_WEIGHTS = ROOT / "artifacts/tissue.pt"
TISSUES = ("granulation", "slough", "necrosis")
SIZE = 256


def build_tissue() -> torch.nn.Module:
    return smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=len(TISSUES))


def crop_box(mask: np.ndarray, pad: float = 0.25) -> tuple[int, int, int]:
    """Maskeyi ortalayan karenin sol üst köşesi ve kenarı; görüntü dışına taşabilir."""
    ys, xs = np.nonzero(mask)
    side = int(max(np.ptp(xs), np.ptp(ys)) * (1 + 2 * pad)) + 17
    return (int(xs.min()) + int(xs.max()) - side) // 2, (int(ys.min()) + int(ys.max()) - side) // 2, side


def crop(image: np.ndarray, box: tuple[int, int, int], interpolation: int, fill=None) -> np.ndarray:
    x, y, side = box
    move = np.array([[SIZE / side, 0, -x * SIZE / side], [0, SIZE / side, -y * SIZE / side]], np.float32)
    if fill is None:
        return cv2.warpAffine(image, move, (SIZE, SIZE), flags=interpolation, borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpAffine(image, move, (SIZE, SIZE), flags=interpolation, borderValue=fill)


@torch.inference_mode()
def predict(model, dev, image: np.ndarray, wound: np.ndarray) -> np.ndarray:
    """Her piksel için sınıf kodu (yalnız wound içinde anlamlı), girişin boyutunda."""
    h, w = wound.shape
    x0, y0, side = crop_box(wound)
    x = to_tensor(crop(image, (x0, y0, side), cv2.INTER_AREA if side > SIZE else cv2.INTER_LINEAR))[None].to(dev)
    p = sum(torch.flip(model(torch.flip(x, d)).softmax(1), d) if d else model(x).softmax(1)
            for d in ((), (3,), (2,), (2, 3)))[0].float().cpu().numpy()
    back = np.array([[side / SIZE, 0, x0], [0, side / SIZE, y0]], np.float32)
    maps = [cv2.warpAffine(c, back, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in p]
    return np.argmax(maps, 0).astype(np.uint8)


class TissueClassifier:
    def __init__(self, weights: Path = TISSUE_WEIGHTS):
        self.device = device()
        self.model = build_tissue()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
        self.model.to(self.device).eval()

    def __call__(self, image: np.ndarray, wound: np.ndarray) -> np.ndarray:
        return predict(self.model, self.device, image, wound)
