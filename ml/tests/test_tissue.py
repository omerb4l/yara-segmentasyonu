import cv2
import numpy as np

from dfu.tissue import SIZE, build_tissue, crop, crop_box, predict
from dfu.tissue_data import FOLDS, SAME_FOOT, fold_of


def test_same_foot_stays_in_one_fold():
    ids = [f"{i:04d}" for i in range(900, 1010)]
    folds = fold_of(ids)
    assert set(folds) == set(ids) and set(folds.values()) == set(range(FOLDS))
    assert all(len({folds[i] for i in g.split()}) == 1 for g in SAME_FOOT)
    listed = " ".join(SAME_FOOT).split()
    assert len(listed) == len(set(listed))


def test_crop_keeps_whole_wound_even_at_the_border():
    mask = np.zeros((480, 640), np.uint8)
    mask[0:30, 600:640] = 1
    c = crop(mask, crop_box(mask), cv2.INTER_NEAREST, 0)
    assert c.shape == (SIZE, SIZE)
    side = crop_box(mask)[2]
    assert abs(c.sum() * (side / SIZE) ** 2 - mask.sum()) < 0.1 * mask.sum()


def test_prediction_is_mapped_back_to_the_right_place():
    class Red:  # kırmızı piksele 0, diğerine 2 der
        def __call__(self, x):
            red = (x[:, 0] - x[:, 2]) * 10
            import torch
            return torch.stack([red, red * 0 - 99, -red], 1)

    import torch
    image = np.zeros((200, 300, 3), np.uint8)
    image[..., 0] = 255
    image[60:100, 200:260] = (0, 0, 255)
    wound = np.zeros((200, 300), bool)
    wound[40:120, 180:280] = True
    out = predict(Red(), torch.device("cpu"), image, wound)
    assert ((out == 0)[wound] == (image[..., 2] == 255)[wound]).mean() > 0.97


def test_model_has_one_output_per_tissue():
    assert build_tissue().segmentation_head[0].out_channels == 3
