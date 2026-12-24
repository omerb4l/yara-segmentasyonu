"""Doku etiketleri: DFUTissue (eğitim ve çapraz doğrulama) ve WoundTissue (bağımsız test).

Ortak sınıf kodları: 0 granülasyon, 1 slough (DFUTissue'da fibrin), 2 nekroz, IGNORE = değerlendirilmez.
"""
import cv2
import numpy as np

from .data import ROOT

TISSUE = ROOT / "data/tissue"
IGNORE = 255
FOLDS = 5

# DFUTissue'nun açık maskelerinde nekroz yoktur: uzmanların yara içinde etiketsiz bıraktığı koyu bölgelerdir.
# Adaylar gözle denetlendi; yalnızca açıkça siyah nekrotik doku görünen fotoğraflar kullanılır.
NECROSIS_IDS = {"0904", "0912", "0920", "0936", "0940", "0941", "0945", "0951", "0952", "0955", "0984", "0986",
                "0990", "1007"}
NECROSIS_MAX_L = 105

# Veri setinde hasta kimliği yok. Aynı ayağa ait görünen fotoğraflar gözle gruplandı, aynı katta tutulur.
SAME_FOOT = ["0916 0922 0939 0941 0965 0973 0984", "0900 0902 0908 0925 0935 0996 1003 1005 1007",
             "0918 0920 0936 0940 0990", "0946 0994 0999", "0942 0958 0959 0964 0970 0988 0993 1006",
             "0923 0952 0986", "0910 0933 0937 0968 0997", "0901 0954 0961 0966 0972 0987", "0934 0976", "0906 0974",
             "0917 0924 0929 0978", "0960 0977", "0963 0980 1000", "0903 0943 0975 0985 0989 1002", "0909 0913 0953",
             "0915 0992 1009", "0919 0998 1001"]


def tissue_ids() -> list[str]:
    return sorted(p.stem for p in (TISSUE / "dfutissue/Original/Images").glob("*/*.png"))


def _read(kind: str, image_id: str, flag: int) -> np.ndarray:
    return cv2.imread(str(next((TISSUE / "dfutissue/Original" / kind).glob(f"*/{image_id}.png"))), flag)


def load_tissue(image_id: str, wound_of) -> tuple[np.ndarray, np.ndarray]:
    """wound_of: yara maskesi üreten işlev; yalnızca nekroz bölgelerinin sınırı için kullanılır."""
    image, raw = _read("Images", image_id, cv2.IMREAD_COLOR), _read("Annotations", image_id, cv2.IMREAD_GRAYSCALE)
    label = np.full(raw.shape, IGNORE, np.uint8)
    label[raw == 2], label[raw == 1] = 0, 1
    if image_id in NECROSIS_IDS:
        contours, _ = cv2.findContours((raw > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        inside = np.zeros_like(raw)
        cv2.drawContours(inside, contours, -1, 1, cv2.FILLED)
        light = cv2.cvtColor(cv2.medianBlur(image, 5), cv2.COLOR_BGR2LAB)[..., 0]
        dark = (raw == 0) & ((inside > 0) | wound_of(image)) & (light < NECROSIS_MAX_L)
        dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        label[dark > 0] = 2
    return image, label


def external_set() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """WoundTissue'nun açık örnekleri; uzman etiketli, eğitimde hiç kullanılmaz."""
    out = []
    for path in sorted((TISSUE / "woundtissue/label").glob("*.png")):
        colors = cv2.imread(str(path))[..., ::-1]
        label = np.full(colors.shape[:2], IGNORE, np.uint8)
        for value, rgb in enumerate([(255, 0, 0), (255, 255, 0), (0, 0, 0)]):
            label[(colors == rgb).all(2)] = value
        out.append((path.stem, cv2.imread(str(TISSUE / "woundtissue/image" / path.name)), label))
    return out


def fold_of(ids: list[str]) -> dict[str, int]:
    """Grupları katlara dağıtır: önce nekrozlular, sonra büyükten küçüğe, en boş kata."""
    groups = [g.split() for g in SAME_FOOT]
    seen = {i for g in groups for i in g}
    groups += [[i] for i in ids if i not in seen]
    load = np.zeros((FOLDS, 2))
    folds = {}
    key = lambda g: (len(NECROSIS_IDS & set(g)), len(g))
    for g in sorted(groups, key=key, reverse=True):
        necrosis = len(NECROSIS_IDS & set(g))
        f = min(range(FOLDS), key=lambda k: (load[k, 0] if necrosis else 0, load[k, 1]))
        load[f] += necrosis, len(g)
        folds.update(dict.fromkeys(g, f))
    return folds
