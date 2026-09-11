import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

CLASS_COLORS = {1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255)}


def bezier_points(ctrl, num_samples=200):
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float32).reshape(-1, 1)
    omt = 1.0 - t
    bern = np.concatenate([omt ** 4, 4 * omt ** 3 * t, 6 * omt ** 2 * t ** 2, 4 * omt * t ** 3, t ** 4], axis=1)
    return np.clip(bern @ ctrl.astype(np.float32), 0.0, 1.0)


def draw_curves(image_rgb, ctrl_pts, scores=None, topk=10, thickness=2):
    H, W = image_rgb.shape[:2]
    out = image_rgb.copy()
    ctrl_np = ctrl_pts[0].detach().cpu().numpy()
    sc_np = scores[0].detach().cpu().numpy() if scores is not None else None
    M, K = ctrl_np.shape[:2]
    for m in range(M):
        sel = np.argsort(-sc_np[m])[:topk] if sc_np is not None else range(min(topk, K))
        color = CLASS_COLORS.get(m + 1, (255, 255, 255))
        for k in sel:
            pts = bezier_points(ctrl_np[m, k])
            pts_px = np.stack([pts[:, 0] * (W - 1), pts[:, 1] * (H - 1)], axis=1).round().astype(np.int32)
            cv2.polylines(out, [pts_px], isClosed=False, color=color, thickness=thickness)
    return out


def colorize_mask(pred):
    vis = np.zeros((*pred.shape, 3), dtype=np.uint8)
    for cls, color in CLASS_COLORS.items():
        vis[pred == cls] = color
    return vis


def _write_rgb(path, rgb):
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def save_case(case_dir, image, pred, outputs):
    os.makedirs(case_dir, exist_ok=True)
    img_np = (image[0].detach().cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
    H, W = pred.shape
    _write_rgb(os.path.join(case_dir, "image.png"), img_np)
    _write_rgb(os.path.join(case_dir, "pred_mask.png"), colorize_mask(pred))

    for i in range(1, 5):
        curve = outputs[f"curve_output_{i}"]
        _write_rgb(os.path.join(case_dir, f"curve_stage{i}.png"), draw_curves(img_np, curve["ctrl_pts"], curve.get("scores")))
        curve_map = F.interpolate(outputs[f"curve_map_{i}"][0:1], size=(H, W), mode="bilinear", align_corners=False)[0]
        for m in range(curve_map.shape[0]):
            heat = (curve_map[m].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(case_dir, f"curve_map_stage{i}_cls{m + 1}.png"), cv2.applyColorMap(heat, cv2.COLORMAP_JET))
