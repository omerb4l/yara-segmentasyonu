"""Tüm yöntemleri test bölümünde ölçer; results/ altına tablo, grafik ve örnekler yazar."""
import json

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from dfu.data import ROOT, load_pair, load_split
from dfu.metrics import score
from dfu.pipeline import LABELS, segment

OUT = ROOT / "results"
INK, MUTED, GRID, BLUE, RED = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#e34948"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 180, "savefig.bbox": "tight"})


def measure(ids) -> pd.DataFrame:
    rows = []
    warmup = load_pair(ids[0])[0]
    for method in LABELS:
        segment(warmup, method)
    for n, image_id in enumerate(ids, 1):
        image, gt = load_pair(image_id)
        for method in LABELS:
            pred, ms = segment(image, method)
            rows.append({"image": image_id, "method": method, **score(pred, gt), "ms": ms})
        if n % 50 == 0:
            print(f"{n}/{len(ids)}", flush=True)
    return pd.DataFrame(rows)


def plot_dice(df):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    order = list(LABELS)[::-1]
    ax.boxplot([df[df.method == m].dice for m in order], orientation="horizontal", widths=0.5, patch_artist=True,
               tick_labels=[LABELS[m] for m in order], showmeans=True,
               boxprops={"facecolor": "#cde2fb", "edgecolor": BLUE}, whiskerprops={"color": BLUE}, capprops={"color": BLUE},
               medianprops={"color": BLUE, "linewidth": 2},
               meanprops={"marker": "D", "markerfacecolor": INK, "markeredgecolor": "white", "markersize": 7},
               flierprops={"marker": ".", "markersize": 4, "markerfacecolor": MUTED, "markeredgecolor": "none", "alpha": 0.5})
    ax.set(xlim=(-0.02, 1.02), xlabel="Dice (test görüntüsü başına; çizgi: medyan, karo: ortalama)")
    ax.set_title("Yöntemlerin Dice dağılımı", loc="left", color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "dice_dagilimi.png")


def plot_area(df):
    d = df[(df.method == "unet")]
    shown = d[d.area_pred > 0]
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    lim = (40, 2e5)
    ax.plot(lim, lim, color=MUTED, linewidth=1)
    ax.scatter(shown.area_gt, shown.area_pred, s=26, color=BLUE, edgecolor="white", linewidth=0.6, alpha=0.8)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Uzman alanı (piksel)", ylabel="U-Net alanı (piksel)")
    missed = len(d) - len(shown)
    ax.set_title("Yara alanı: U-Net ve uzman" + (f"\n({missed} görüntüde yara bulunamadı, gösterilmiyor)" if missed else ""),
                 loc="left", color=INK, fontsize=12)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "alan_karsilastirma.png")


def plot_training():
    path = ROOT / "artifacts/train_log.csv"
    if not path.exists():
        return
    log = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, col, title in zip(axes, ("train_loss", "val_dice"), ("Eğitim kaybı (Dice + BCE)", "Doğrulama Dice")):
        ax.plot(log.epoch, log[col], color=BLUE, linewidth=2)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel("Epok")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "egitim.png")


def plot_examples(df):
    """U-Net Dice sıralamasının eşit aralıklı noktaları: en kötüden en iyiye, seçmece değil."""
    u = df[df.method == "unet"].sort_values("dice").reset_index(drop=True)
    picks = [u.iloc[round(q * (len(u) - 1))] for q in (0, 0.1, 0.25, 0.5, 0.75, 1)]
    fig, axes = plt.subplots(len(picks), 1 + len(LABELS), figsize=(15, 2.05 * len(picks)))
    for row, pick in zip(axes, picks):
        image, gt = load_pair(pick.image)
        panels = [("Uzman", gt, None)] + [(LABELS[m], segment(image, m)[0], m) for m in LABELS]
        for ax, (title, mask, method) in zip(row, panels):
            view = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            for region, rgb in ((gt, (46, 190, 100)), (mask if method else None, (235, 40, 75))):
                if region is not None:
                    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(view, contours, -1, rgb, 4)
            ax.imshow(view)
            ax.axis("off")
            ax.set_title(title if method is None else f"{title}  {score(mask, gt)['dice']:.2f}", fontsize=10)
    fig.suptitle("U-Net'in en kötü, %10, %25, medyan, %75 ve en iyi sonuçları (yeşil: uzman, kırmızı: yöntem, sayı: Dice)", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "ornekler.png", dpi=110)


def main():
    OUT.mkdir(exist_ok=True)
    ids = load_split()["test"]
    df = measure(ids)
    df.to_csv(OUT / "test_olcumleri.csv", index=False)
    methods = []
    unet = df[df.method == "unet"].set_index("image").dice
    for m, label in LABELS.items():
        d = df[df.method == m]
        boot = np.random.default_rng(0).choice(d.dice.to_numpy(), (5000, len(d))).mean(1)
        methods.append({
            "method": m, "label": label,
            "dice_mean": d.dice.mean(), "dice_ci_low": np.percentile(boot, 2.5), "dice_ci_high": np.percentile(boot, 97.5),
            "dice_median": d.dice.median(), "iou_mean": d.iou.mean(), "iou_median": d.iou.median(),
            "precision_mean": d.precision.mean(), "recall_mean": d.recall.mean(),
            "area_error_mean": d.area_abs_error.mean(), "area_error_median": d.area_abs_error.median(),
            "missed": int((d.dice == 0).sum()), "ms_median": d.ms.median(),
            "wilcoxon_p_vs_unet": None if m == "unet" else float(wilcoxon(unet, d.set_index("image").dice).pvalue),
        })
    (OUT / "summary.json").write_text(json.dumps({"test_count": len(ids), "methods": methods}, ensure_ascii=False, indent=2))
    lines = [f"# Test sonuçları ({len(ids)} görüntü)", "",
             "| Yöntem | Dice ort. (%95 GA) | Dice medyan | IoU ort. | Kesinlik | Duyarlılık | Alan hatası medyan (px) | Hiç kesişmeyen | Süre medyan (ms) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in methods:
        lines.append(f"| {r['label']} | {r['dice_mean']:.3f} ({r['dice_ci_low']:.3f}–{r['dice_ci_high']:.3f}) | {r['dice_median']:.3f} | "
                     f"{r['iou_mean']:.3f} | {r['precision_mean']:.3f} | {r['recall_mean']:.3f} | {r['area_error_median']:.0f} | "
                     f"{r['missed']} | {r['ms_median']:.0f} |")
    (OUT / "tablo.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot_dice(df)
    plot_area(df)
    plot_training()
    plot_examples(df)


if __name__ == "__main__":
    main()
