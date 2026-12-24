"""Klasik yöntem ayarlarını YALNIZCA eğitim bölümünde seçer."""
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import cv2
import numpy as np

from dfu.classical import Params, active_contour, grabcut, otsu_morph
from dfu.data import load_pair, load_split
from dfu.metrics import score


def mean_dice(job):
    fn, params, ids = job
    cv2.setNumThreads(1)
    return float(np.mean([score(fn(image, params), gt)["dice"] for image, gt in map(load_pair, ids)]))


def search(pool, fn, candidates, ids):
    dice = list(pool.map(mean_dice, [(fn, c, ids) for c in candidates]))
    order = np.argsort(dice)[::-1]
    print(f"\n{fn.__name__}: {len(candidates)} ayar, {len(ids)} görüntü")
    for i in order[:4]:
        print(f"  {dice[i]:.4f}  {candidates[i]}")
    print(f"  en kötü {dice[order[-1]]:.4f}", flush=True)
    return candidates[order[0]]


if __name__ == "__main__":
    ids = list(np.random.default_rng(0).permutation(load_split()["train"])[:150])
    base = Params()
    with ProcessPoolExecutor(3) as pool:
        grid = [replace(base, red_weight=r, background_sigma=s, max_fraction=m)
                for r, s, m in itertools.product([0, 0.3, 0.5, 0.7, 1], [0, 30, 50, 80], [0.05, 0.1, 0.2])]
        best = search(pool, otsu_morph, grid, ids)
        grid = [replace(best, open_size=o, close_size=c, center_weight=w, solidity_weight=q)
                for o, c, w, q in itertools.product([3, 7], [7, 15, 25], [0.5, 1, 2], [0, 2, 4])]
        best = search(pool, otsu_morph, grid, ids)
        best = search(pool, grabcut, [replace(best, grabcut_margin=m) for m in (0.1, 0.3, 0.6, 1.0)], ids)
        best = search(pool, active_contour, [replace(best, snake_iterations=n, snake_balloon=b)
                                             for n in (10, 30, 60) for b in (-1, 0, 1)], ids)
    print("\nSeçilen:", best)
