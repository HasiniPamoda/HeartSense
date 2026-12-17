"""Web endpoints for the MRI viewer. Predictions come from the trained U-Net on request."""
from __future__ import annotations

from functools import lru_cache
from threading import Lock

import nibabel as nib
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from ..config import MODELS, SAMPLES
from .metrics import score
from .pipeline import AtriumSegmenter
from .render import image_png, mask_png, outline_png

router = APIRouter(prefix="/api/mri")
FOLDER = SAMPLES / "mri"
_results: dict[str, tuple[np.ndarray, dict]] = {}
_lock = Lock()


def scan_ids() -> list[str]:
    return sorted(p.name.removesuffix(".nii.gz") for p in FOLDER.glob("la_*.nii.gz") if "_label" not in p.name)


@lru_cache(maxsize=4)
def load(scan: str) -> dict:
    image, label = nib.load(FOLDER / f"{scan}.nii.gz"), nib.load(FOLDER / f"{scan}_label.nii.gz")
    volume, truth = np.asarray(image.dataobj, np.float32), np.asarray(label.dataobj) > 0
    return {"volume": volume, "truth": truth, "spacing": [float(z) for z in image.header.get_zooms()[:3]],
            "limits": tuple(np.percentile(volume, [1, 99.5])), "middle": int(truth.sum((0, 1)).argmax())}


@lru_cache(maxsize=1)
def segmenter() -> AtriumSegmenter:
    return AtriumSegmenter(MODELS / "mri_unet")


def known(scan: str) -> dict:
    if scan not in scan_ids():
        raise HTTPException(404, "That scan doesn't exist.")
    return load(scan)


@router.get("/scans")
def scans():
    if not (MODELS / "mri_unet" / "model.pt").exists():
        return {"available": False, "scans": [], "reason": "The MRI model hasn't been trained yet. The README "
                "explains how: python -m heartsense.mri.train"}
    out = []
    for i, s in enumerate(scan_ids()):
        d = load(s)
        out.append({"id": s, "title": f"Scan {i + 1}", "slices": d["volume"].shape[2], "middle": d["middle"],
                    "done": s in _results, "metrics": _results[s][1] if s in _results else None})
    return {"available": True, "scans": out}


@router.post("/segment")
def segment(scan: str):
    d = known(scan)
    with _lock:  # one scan at a time keeps memory use low
        if scan not in _results:
            prob = segmenter().predict(FOLDER / f"{scan}.nii.gz")
            _results[scan] = (prob, score(prob > 0.5, d["truth"], d["spacing"]))
    return _results[scan][1]


@router.get("/slice")
def slice_png(scan: str, k: int, layer: str = "image"):
    d = known(scan)
    if not 0 <= k < d["volume"].shape[2]:
        raise HTTPException(404, "That slice doesn't exist.")
    if layer == "image":
        png = image_png(d["volume"], k, d["limits"])
    elif layer == "truth":
        png = outline_png(d["truth"], k)
    elif layer == "mask" and scan in _results:
        png = mask_png(_results[scan][0], k)
    else:
        raise HTTPException(404, "Run the segmentation first.")
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})
