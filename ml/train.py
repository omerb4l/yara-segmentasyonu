"""U-Net eğitimi. Çalıştır: python ml/train.py --epochs 30"""
import argparse
import csv
import time

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dfu.data import ROOT, load_pair, load_split
from dfu.unet import WEIGHTS, build, device, to_tensor

AUGMENT = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(scale=(0.7, 1.5), translate_percent=(-0.1, 0.1), rotate=(-45, 45), border_mode=cv2.BORDER_REFLECT_101, p=0.8),
    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
    A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=25, val_shift_limit=10, p=0.5),
    A.OneOf([A.GaussianBlur(blur_limit=(3, 7)), A.ImageCompression(quality_range=(40, 90))], p=0.3),
])


class Wounds(Dataset):
    def __init__(self, ids, augment):
        self.ids, self.augment = ids, augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        image, mask = load_pair(self.ids[i])
        mask = mask.astype(np.uint8)
        if self.augment:
            out = AUGMENT(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        return to_tensor(image), torch.from_numpy(mask.astype(np.float32))[None]


def loss_fn(logits, y):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = logits.sigmoid()
    inter, total = (p * y).sum((1, 2, 3)), (p + y).sum((1, 2, 3))
    return bce + (1 - (2 * inter + 1) / (total + 1)).mean()


THRESHOLDS = torch.arange(0.2, 0.85, 0.05)


@torch.inference_mode()
def validate(model, loader, dev):
    """Görüntü başına ortalama Dice'ı her eşik için hesaplar."""
    model.eval()
    rows = []
    for x, y in loader:
        p, y = model(x.to(dev)).sigmoid(), y.to(dev)
        dice = []
        for t in THRESHOLDS.tolist():
            b = (p > t).float()
            dice.append((2 * (b * y).sum((1, 2, 3)) / ((b + y).sum((1, 2, 3)) + 1e-6)).cpu())
        rows.append(torch.stack(dice, 1))
    mean = torch.cat(rows).mean(0)
    best = int(mean.argmax())
    return float(mean[best]), float(THRESHOLDS[best])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    dev, split = device(), load_split()
    train = DataLoader(Wounds(split["train"], True), args.batch, shuffle=True, drop_last=True,
                       num_workers=args.workers, persistent_workers=True)
    val = DataLoader(Wounds(split["val"], False), args.batch, num_workers=2, persistent_workers=True)
    model = build(pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(train), pct_start=0.1)
    best = 0.0
    log_path = ROOT / "artifacts/train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_dice", "threshold", "seconds"])
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for step, (x, y) in enumerate(train, 1):
            loss = loss_fn(model(x.to(dev)), y.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            if epoch == 1 and step % 25 == 0:
                print(f"  adım {step}/{len(train)} loss {total / step:.3f} {(time.time() - start) / step:.2f} sn/adım", flush=True)
        dice, threshold = validate(model, val, dev)
        row = [epoch, round(total / len(train), 4), round(dice, 4), round(threshold, 2), round(time.time() - start)]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        saved = dice > best
        if saved:
            best = dice
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "threshold": threshold, "epoch": epoch, "val_dice": dice}, WEIGHTS)
        print(row, "kaydedildi" if saved else "", flush=True)


if __name__ == "__main__":
    main()
