"""Turn scan slices into pictures: blue-grey MRI, red-to-yellow prediction, pale expert outline."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

BLUE_GREY = np.array([[12, 21, 31], [52, 74, 95], [126, 150, 170], [240, 245, 248]], float)
HEAT = np.array([[200, 32, 30], [240, 122, 30], [255, 225, 90]], float)


def _colour(v: np.ndarray, stops: np.ndarray) -> np.ndarray:
    at = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(v, at, stops[:, c]) for c in range(3)], axis=-1)


def _view(a: np.ndarray, k: int) -> np.ndarray:
    """Slice k turned upright: head end at the top, front of the chest on the left.

    The file headers describe the slices as axial, but the anatomy shows side views (the aortic
    arch at the top, the descending aorta behind the heart), so the picture is what we go by.
    The outer 15% on each side holds no heart, so it is trimmed off.
    """
    m = int(a.shape[0] * 0.15)
    return a[m : a.shape[0] - m, m : a.shape[1] - m, k][::-1, ::-1].T


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(pixels.round().astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def image_png(volume: np.ndarray, k: int, limits: tuple[float, float]) -> bytes:
    v = np.clip((_view(volume, k) - limits[0]) / (limits[1] - limits[0]), 0, 1) ** 0.8
    return _png(_colour(v, BLUE_GREY))


def mask_png(prob: np.ndarray, k: int) -> bytes:
    p = _view(prob, k)
    rgba = np.zeros((*p.shape, 4))
    rgba[..., :3] = _colour(np.clip((p - 0.5) * 2, 0, 1), HEAT)
    rgba[..., 3] = 255 * (p > 0.5)
    return _png(rgba)


def outline_png(mask: np.ndarray, k: int) -> bytes:
    m = np.kron(_view(mask, k) > 0, np.ones((3, 3), bool))  # 3x finer so the line stays thin
    edge = m & ~binary_erosion(m, iterations=2)
    rgba = np.zeros((*m.shape, 4))
    rgba[edge] = (225, 247, 255, 255)
    return _png(rgba)
