"""Doku modelinin çapraz doğrulaması ve son eğitimi. Çalıştır: python ml/train_tissue.py

Yara U-Net'inin ağırlıklarından başlar. Kat başına epoch seçimi yapılmaz; sabit sayıda epoch eğitilir.
"""
import argparse
import time

import albumentations as A
import cv2
import numpy as np
import torch

from dfu.data import ROOT
from dfu.pipeline import segment
from dfu.tissue import SIZE, TISSUE_WEIGHTS, TISSUES, build_tissue, crop, crop_box, predict
from dfu.tissue_data import FOLDS, IGNORE, fold_of, load_tissue, tissue_ids
from dfu.unet import WEIGHTS, device, to_tensor

AUGMENT = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(scale=(0.6, 1.6), translate_percent=(-0.1, 0.1), rotate=(-90, 90), border_mode=cv2.BORDER_CONSTANT,
             fill=0, fill_mask=IGNORE, p=0.9),
    # Doku türü renge bağlı olduğu için renk oynamaları ölçülü tutulur.
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
    A.HueSaturationValue(hue_shift_limit=4, sat_shift_limit=20, val_shift_limit=0, p=0.4),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2),
])
CV_FILE = ROOT / "artifacts/tissue_cv.npz"


def prepare(ids):
    wound_of = lambda image: segment(image, "unet")[0]
    data = {}
    for i in ids:
        image, label = load_tissue(i, wound_of)
        if (label != IGNORE).any():
            data[i] = image, label
    return data


def batches(data, rng, size):
    crops = []
    for image, label in data.values():
        box = crop_box(label != IGNORE)
        crops.append((crop(image, box, cv2.INTER_LINEAR), crop(label, box, cv2.INTER_NEAREST, IGNORE)))
    # Nekrozlu az sayıdaki fotoğraf her epoch'ta yaklaşık üç kez görülür.
    order = [k for k, (_, y) in enumerate(crops) for _ in range(3 if (y == 2).any() else 1)]
    while True:
        rng.shuffle(order)
        for s in range(0, len(order) - size + 1, size):
            out = [AUGMENT(image=crops[k][0], mask=crops[k][1]) for k in order[s:s + size]]
            yield (torch.stack([to_tensor(o["image"]) for o in out]),
                   torch.from_numpy(np.stack([o["mask"] for o in out]).astype(np.int64)))


def loss_fn(logits, y, weight):
    valid = y != IGNORE
    if not valid.any():
        return logits.sum() * 0
    target = torch.where(valid, y, 0)
    ce = torch.nn.functional.cross_entropy(logits, target, weight=weight, reduction="none")
    ce = (ce * valid).sum() / (weight[target] * valid).sum()
    p = logits.softmax(1) * valid[:, None]
    t = torch.nn.functional.one_hot(target, len(TISSUES)).permute(0, 3, 1, 2) * valid[:, None]
    dice = (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
    return ce + (1 - dice).mean()


def fit(data, steps, batch, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    model = build_tissue()
    start = {k: v for k, v in torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"].items()
             if not k.startswith("segmentation_head")}
    model.load_state_dict(start, strict=False)
    model.to(dev).train()
    pixels = np.array([sum(int((y == c).sum()) for _, y in data.values()) for c in range(len(TISSUES))], float)
    weight = torch.tensor(np.sqrt(pixels.sum() / (len(TISSUES) * pixels)), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=steps, pct_start=0.1)
    source, total, began = batches(data, np.random.default_rng(seed), batch), 0.0, time.time()
    for step in range(1, steps + 1):
        x, y = next(source)
        loss = loss_fn(model(x.to(dev)), y.to(dev), weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total += loss.item()
        if step % 100 == 0:
            print(f"  adım {step}/{steps} loss {total / 100:.3f} {(time.time() - began) / step:.2f} sn/adım", flush=True)
            total = 0.0
    return model.eval(), dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()
    data = prepare(tissue_ids())
    folds = fold_of(tissue_ids())
    print(len(data), "fotoğraf; kat boyutları", np.bincount([folds[i] for i in data]),
          "nekrozlu", np.bincount([folds[i] for i, (_, y) in data.items() if (y == 2).any()], minlength=FOLDS), flush=True)
    saved = {}
    for f in range(FOLDS):
        print("kat", f, flush=True)
        model, dev = fit({i: d for i, d in data.items() if folds[i] != f}, args.steps, args.batch, 42 + f)
        for i in (i for i in data if folds[i] == f):
            image, label = data[i]
            wound = segment(image, "unet")[0]
            saved[f"label_{i}"], saved[f"wound_{i}"] = label, wound
            saved[f"given_{i}"] = predict(model, dev, image, label != IGNORE)
            if wound.any():
                saved[f"auto_{i}"] = predict(model, dev, image, wound)
    np.savez_compressed(CV_FILE, **saved)
    print("son model (tüm DFUTissue)", flush=True)
    model, _ = fit(data, args.steps, args.batch, 42)
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "steps": args.steps}, TISSUE_WEIGHTS)


if __name__ == "__main__":
    main()
