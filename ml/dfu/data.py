"""DFUC2022 okuma ve kopyaları ayırmayan eğitim/doğrulama/test bölmesi."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/DFUC2022_train_release"
SPLIT_FILE = ROOT / "data/split.json"
DUPLICATE_CORRELATION = 0.93


def all_ids() -> list[str]:
    return sorted(p.stem for p in (RAW / "DFUC2022_train_images").glob("*.jpg"))


def load_image(image_id: str) -> np.ndarray:
    return cv2.imread(str(RAW / "DFUC2022_train_images" / f"{image_id}.jpg"), cv2.IMREAD_COLOR)


def load_mask(image_id: str) -> np.ndarray:
    return cv2.imread(str(RAW / "DFUC2022_train_masks" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE) > 127


def load_pair(image_id: str) -> tuple[np.ndarray, np.ndarray]:
    return load_image(image_id), load_mask(image_id)


def _signature(gray: np.ndarray) -> np.ndarray:
    v = cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def duplicate_groups(ids: list[str]) -> list[list[str]]:
    """Neredeyse aynı görüntüleri (yansıtılmış halleri dahil) birleştirir."""
    grays = [cv2.cvtColor(load_image(i), cv2.COLOR_BGR2GRAY) for i in ids]
    base = np.stack([_signature(g) for g in grays])
    similar = np.zeros((len(ids), len(ids)), bool)
    for flip in (None, 0, 1, -1):
        other = base if flip is None else np.stack([_signature(cv2.flip(g, flip)) for g in grays])
        similar |= base @ other.T > DUPLICATE_CORRELATION
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in np.argwhere(np.triu(similar, 1)):
        parent[find(a)] = find(b)
    groups: dict[int, list[str]] = {}
    for i, image_id in enumerate(ids):
        groups.setdefault(find(i), []).append(image_id)
    return list(groups.values())


def make_split(seed: int = 42) -> dict[str, list[str]]:
    ids = all_ids()
    groups = duplicate_groups(ids)
    np.random.default_rng(seed).shuffle(groups)
    n_test = n_val = round(len(ids) * 0.15)
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for group in groups:
        part = "test" if len(split["test"]) < n_test else "val" if len(split["val"]) < n_val else "train"
        split[part].extend(group)
    return {k: sorted(v) for k, v in split.items()}


def load_split() -> dict[str, list[str]]:
    if not SPLIT_FILE.exists():
        SPLIT_FILE.write_text(json.dumps(make_split(), indent=1))
    return json.loads(SPLIT_FILE.read_text())
