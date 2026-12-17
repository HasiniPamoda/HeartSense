"""Segmentation scores, all measured on the original scan grid."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def surface_distances(pred: np.ndarray, truth: np.ndarray, spacing) -> np.ndarray:
    """Distances in mm from each outline to the other, both directions pooled."""
    edge = lambda m: m & ~binary_erosion(m)  # noqa: E731
    box = np.argwhere(pred | truth)
    cut = tuple(slice(max(0, a - 2), b + 3) for a, b in zip(box.min(0), box.max(0)))
    p, t = edge(pred[cut]), edge(truth[cut])
    return np.concatenate([distance_transform_edt(~t, sampling=spacing)[p],
                           distance_transform_edt(~p, sampling=spacing)[t]])


def score(pred: np.ndarray, truth: np.ndarray, spacing) -> dict:
    pred, truth = pred.astype(bool), truth.astype(bool)
    overlap, total = int((pred & truth).sum()), int(pred.sum() + truth.sum())
    ml = float(np.prod(spacing)) / 1000
    out = {
        "dice": 2 * overlap / total if total else 1.0,
        "iou": overlap / max(int((pred | truth).sum()), 1),
        "precision": overlap / max(int(pred.sum()), 1),
        "recall": overlap / max(int(truth.sum()), 1),
        "volume_ml": float(pred.sum()) * ml, "truth_ml": float(truth.sum()) * ml,
        "hd95_mm": None, "mean_surface_mm": None,
    }
    if pred.any() and truth.any():
        d = surface_distances(pred, truth, spacing)
        out["hd95_mm"], out["mean_surface_mm"] = float(np.percentile(d, 95)), float(d.mean())
    return out
