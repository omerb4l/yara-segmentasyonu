"""Doku sınıflandırma sonuçları -> results/doku_tablo.md, results/doku_summary.json

Çapraz doğrulama: her fotoğraf, aynı ayağı görmemiş modelle ölçülür. Bağımsız test: WoundTissue.
Karşılaştırma tabanı: aynı katlarda yalnızca renge bakan Gauss sınıflandırıcı.
"""
import json

import cv2
import numpy as np

from dfu.data import ROOT
from dfu.tissue import TISSUES, TissueClassifier
from dfu.tissue_data import FOLDS, IGNORE, external_set, fold_of, load_tissue, tissue_ids
from train_tissue import CV_FILE

NAMES = {"granulation": "Granülasyon", "slough": "Slough (fibrin)", "necrosis": "Nekroz"}


def confusion(pairs) -> np.ndarray:
    m = np.zeros((3, 3), np.int64)
    for y, p in pairs:
        ok = (y != IGNORE) & (p != IGNORE)
        m += np.bincount(y[ok].astype(int) * 3 + p[ok], minlength=9).reshape(3, 3)
    return m


def shares(a, where) -> np.ndarray:
    return np.bincount(a[where], minlength=3)[:3] / max(1, where.sum())


def report(pairs) -> dict:
    """pairs: (etiket, tahmin). Tahmin edilmeyen pikseller IGNORE olur."""
    m = confusion(pairs)
    used = [(y, p) for y, p in pairs if ((y != IGNORE) & (p != IGNORE)).any()]
    both = [(y != IGNORE) & (p != IGNORE) for y, p in used]
    true = np.array([shares(y, b) for (y, _), b in zip(used, both)])
    pred = np.array([shares(p, b) for (_, p), b in zip(used, both)])
    hit = true.argmax(1) == pred.argmax(1)
    # Wilson aralığı: 13/13 gibi küçük örneklerde yapay olarak sıfır genişlik vermez.
    n, share, z = len(hit), hit.mean(), 1.96
    mid, half = share + z * z / (2 * n), z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    interval = [(mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)]
    out = {"images": len(used), "pixel_accuracy": float(np.trace(m) / m.sum()),
           "dominant_accuracy": float(hit.mean()), "dominant_ci": [float(min(1, v)) for v in interval],
           "share_error_points": float(100 * np.abs(true - pred).mean()), "confusion": m.tolist(), "classes": {}}
    for c, name in enumerate(TISSUES):
        dominant = true.argmax(1) == c
        out["classes"][name] = {
            "dice": float(2 * m[c, c] / max(1, m[c].sum() + m[:, c].sum())),
            "precision": float(m[c, c] / max(1, m[:, c].sum())), "recall": float(m[c, c] / max(1, m[c].sum())),
            "images": int((true[:, c] > 0).sum()), "dominant_images": int(dominant.sum()),
            "dominant_found": int((dominant & hit).sum())}
    return out


def features(image):
    lab = cv2.cvtColor(cv2.medianBlur(image, 5), cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab


class ColorModel:
    def __init__(self, items):
        xs = [np.concatenate([features(i)[y == c] for i, y in items]) for c in range(3)]
        self.params = [(x.mean(0), np.linalg.inv(np.cov(x.T)), np.linalg.slogdet(np.cov(x.T))[1]) for x in xs]
        self.prior = np.log([len(x) / sum(map(len, xs)) for x in xs])

    def __call__(self, image):
        f = features(image)
        s = [p - 0.5 * (np.einsum("...i,ij,...j", f - mu, inv, f - mu) + det)
             for (mu, inv, det), p in zip(self.params, self.prior)]
        return np.argmax(s, 0).astype(np.uint8)


def main():
    cv = np.load(CV_FILE)
    ids = [k[6:] for k in cv.files if k.startswith("label_")]
    folds = fold_of(tissue_ids())
    items = {i: (load_tissue(i, lambda _, i=i: cv[f"wound_{i}"])[0], cv[f"label_{i}"]) for i in ids}
    given = [(cv[f"label_{i}"], cv[f"given_{i}"]) for i in ids]
    auto = []
    for i in ids:
        p = np.full(cv[f"label_{i}"].shape, IGNORE, np.uint8)
        if f"auto_{i}" in cv.files:
            p = np.where(cv[f"wound_{i}"], cv[f"auto_{i}"], IGNORE).astype(np.uint8)
        auto.append((cv[f"label_{i}"], p))
    color = {f: ColorModel([v for i, v in items.items() if folds[i] != f]) for f in range(FOLDS)}
    baseline = [(y, color[folds[i]](im)) for i, (im, y) in items.items()]
    model, full_color, ext = TissueClassifier(), ColorModel(list(items.values())), external_set()
    covered = sum(int(((y != IGNORE) & (p != IGNORE)).sum()) for y, p in auto) / sum(int((y != IGNORE).sum()) for y, _ in auto)
    result = {"cv_given": report(given), "cv_auto": report(auto), "cv_color": report(baseline),
              "external": report([(y, model(im, y != IGNORE)) for _, im, y in ext if (y != IGNORE).any()]),
              "external_color": report([(y, full_color(im)) for _, im, y in ext if (y != IGNORE).any()]),
              "auto_coverage": covered}
    (ROOT / "results/doku_summary.json").write_text(json.dumps(result, indent=1))
    titles = {"cv_given": "Çapraz doğrulama, yara bölgesi verilmiş", "cv_auto": "Çapraz doğrulama, bölgeyi U-Net buluyor",
              "cv_color": "Karşılaştırma: yalnız renk, çapraz doğrulama", "external": "Bağımsız test (WoundTissue)",
              "external_color": "Karşılaştırma: yalnız renk, bağımsız test"}
    lines = ["# Doku türü sonuçları", "", "| Ölçüm | Fotoğraf | Baskın doku doğru (%95 GA) | Piksel doğruluğu | Dice G / S / N | Yüzde hatası |", "|---|---|---|---|---|---|"]
    for k, t in titles.items():
        r = result[k]
        d = " / ".join(f"{v['dice']:.3f}" for v in r["classes"].values())
        lines.append(f"| {t} | {r['images']} | {r['dominant_accuracy']:.3f} ({r['dominant_ci'][0]:.3f}–{r['dominant_ci'][1]:.3f}) | {r['pixel_accuracy']:.3f} | {d} | {r['share_error_points']:.1f} puan |")
    lines += ["", f"G granülasyon, S slough (fibrin), N nekroz. U-Net, etiketli doku piksellerinin %{100 * covered:.1f} kadarını yara olarak bulmuştur.",
              "", "## Dokuya göre baskın doku (çapraz doğrulama)", "", "| Doku | Baskın olduğu fotoğraf | Yara verilmişken bulunan | U-Net bölgesiyle bulunan |", "|---|---|---|---|"]
    for n in TISSUES:
        a, b = result["cv_given"]["classes"][n], result["cv_auto"]["classes"][n]
        lines.append(f"| {NAMES[n]} | {a['dominant_images']} | {a['dominant_found']} | {b['dominant_found']}/{b['dominant_images']} |")
    always = max(v["dominant_images"] for v in result["cv_given"]["classes"].values()) / result["cv_given"]["images"]
    lines += ["", f"Her fotoğrafa granülasyon demek, baskın dokuyu %{100 * always:.0f} oranında doğru bilirdi."]
    lines += ["", "Nekroz etiketleri uzman çizimi değildir: uzmanların yara içinde etiketsiz bıraktığı koyu bölgelerden türetildi ve gözle denetlendi. Ayrıca bu bölgeler koyuluğa göre seçildiği için nekroz sonucu olduğundan iyi görünebilir."]
    (ROOT / "results/doku_tablo.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for k in result:
        if isinstance(result[k], dict): print(k, result[k]["confusion"])


if __name__ == "__main__":
    main()
