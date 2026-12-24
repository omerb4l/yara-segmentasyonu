import cv2
import numpy as np
import pytest

from dfu.classical import METHODS
from dfu.data import duplicate_groups, all_ids, load_split
from dfu.metrics import score


def square(x, size=10, shape=(40, 40)):
    m = np.zeros(shape, bool)
    m[10:10 + size, x:x + size] = True
    return m


def test_score_known_overlap():
    s = score(square(10), square(15))  # kesişim 50, birleşim 150
    assert s["dice"] == pytest.approx(0.5)
    assert s["iou"] == pytest.approx(1 / 3)
    assert s["area_pred"] == s["area_gt"] == 100 and s["area_abs_error"] == 0


def test_score_empty_masks():
    empty = np.zeros((40, 40), bool)
    assert score(empty, empty)["dice"] == 1.0
    assert score(empty, square(5))["dice"] == 0.0
    assert score(square(5), empty)["iou"] == 0.0


def test_score_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        score(np.zeros((4, 4), bool), np.zeros((5, 5), bool))


def test_split_is_disjoint_and_keeps_duplicates_together():
    split = load_split()
    assert sorted(sum(split.values(), [])) == all_ids()
    assert abs(len(split["test"]) - 300) <= 2 and abs(len(split["val"]) - 300) <= 2
    where = {i: part for part, ids in split.items() for i in ids}
    for group in duplicate_groups(all_ids()):
        assert len({where[i] for i in group}) == 1


def synthetic_foot():
    img = np.full((480, 640, 3), (225, 225, 220), np.uint8)
    cv2.ellipse(img, (320, 240), (220, 170), 0, 0, 360, (150, 175, 225), -1)
    gt = np.zeros((480, 640), np.uint8)
    cv2.circle(gt, (330, 230), 35, 1, -1)
    img[gt > 0] = (40, 40, 140)
    return img, gt > 0


@pytest.mark.parametrize("name", ["otsu_morph", "grabcut", "active_contour"])
def test_classical_finds_obvious_wound(name):
    img, gt = synthetic_foot()
    pred = METHODS[name](img)
    assert pred.dtype == bool and pred.shape == gt.shape
    assert score(pred, gt)["dice"] > 0.85


@pytest.mark.parametrize("name", list(METHODS))
@pytest.mark.parametrize("value", [0, 128, 255])
def test_classical_survives_flat_image(name, value):
    img = np.full((120, 90, 3), value, np.uint8)
    assert METHODS[name](img).shape == (120, 90)
