import numpy as np
from medpy.metric.binary import assd

EMPTY_ASSD = 80.0


def compute_metrics(pred, gt, num_classes=4, smooth=1e-5):
    pred_fg = np.stack([pred == c for c in range(1, num_classes)])
    gt_fg = np.stack([gt == c for c in range(1, num_classes)])

    inter = np.logical_and(pred_fg, gt_fg).sum()
    dice = (2 * inter + smooth) / (pred_fg.sum() + gt_fg.sum() + smooth)
    iou = dice / (2 - dice)

    if pred_fg.any() and gt_fg.any():
        dist = float(assd(pred_fg, gt_fg))
    else:
        dist = EMPTY_ASSD
    return float(dice), float(iou), dist
