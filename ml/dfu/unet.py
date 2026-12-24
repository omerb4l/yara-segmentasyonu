"""U-Net modeli: oluşturma, ağırlık yükleme ve tek görüntüde tahmin."""
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from .data import ROOT

WEIGHTS = ROOT / "artifacts/unet.pt"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
INPUT_LONG, INPUT_SHORT = 640, 480


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build(pretrained: bool = False) -> torch.nn.Module:
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1)


def to_tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1))


class UNetSegmenter:
    def __init__(self, weights: Path = WEIGHTS):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.threshold = float(checkpoint["threshold"])
        self.device = device()
        self.model = build()
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def probability(self, bgr: np.ndarray) -> np.ndarray:
        """Oranı bozmadan 640x480 (veya dikeyde 480x640) çerçeveye yerleştirip tahmin eder."""
        h, w = bgr.shape[:2]
        th, tw = (INPUT_SHORT, INPUT_LONG) if w >= h else (INPUT_LONG, INPUT_SHORT)
        scale = min(tw / w, th / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = bgr if (nw, nh) == (w, h) else cv2.resize(
            bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        top, left = (th - nh) // 2, (tw - nw) // 2
        framed = cv2.copyMakeBorder(resized, top, th - nh - top, left, tw - nw - left, cv2.BORDER_REFLECT_101
                                    if min(nh, nw) > max(th - nh, tw - nw) else cv2.BORDER_REPLICATE)
        x = to_tensor(framed)[None].to(self.device)
        # Yatay çevirmeyle iki tahminin ortalaması
        p = (self.model(x).sigmoid() + self.model(x.flip(3)).sigmoid().flip(3)) / 2
        p = p[0, 0].float().cpu().numpy()[top:top + nh, left:left + nw]
        return p if p.shape == (h, w) else cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        return self.probability(bgr) > self.threshold
