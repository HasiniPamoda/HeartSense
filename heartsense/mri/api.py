"""Web endpoints for the MRI viewer. Predictions come from the trained U-Net on request.

Scans are either the samples in samples/mri, which come with an expert outline, or files that
people upload. Uploads live in a temporary folder, at most five at a time, and are deleted when
newer ones arrive or the app stops.
"""
from __future__ import annotations

import atexit
import gzip
import io
import shutil
import tempfile
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

import nibabel as nib
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from ..config import MODELS, SAMPLES
from .metrics import score
from .pipeline import AtriumSegmenter
from .render import image_png, mask_png, outline_png

router = APIRouter(prefix="/api/mri")
FOLDER = SAMPLES / "mri"
MAX_MB = 200
# Where the model was unsure on all 21 suitable scans it was checked on: at most 27% of the outline in
# the doubtful band, one connected region, 69-139 ml. Clearly unsuitable scans went far outside this.
DOUBTFUL_ABOVE, CONNECTED_BELOW, VOLUME_ML = 0.40, 0.90, (30, 250)
KEEP_UPLOADS = 5

_lock = Lock()
_loaded: OrderedDict[str, dict] = OrderedDict()          # scan id -> volume and facts, newest last
_results: dict[str, tuple[np.ndarray, dict]] = {}         # scan id -> (probability, scores)
_uploads: OrderedDict[str, Path] = OrderedDict()         # upload id -> file in the temporary folder
_temp = Path(tempfile.mkdtemp(prefix="heartsense_"))
atexit.register(shutil.rmtree, _temp, ignore_errors=True)


def scan_ids() -> list[str]:
    return sorted(p.name.removesuffix(".nii.gz") for p in FOLDER.glob("la_*.nii.gz") if "_label" not in p.name)


def image_path(scan: str) -> Path:
    if scan in _uploads:
        return _uploads[scan]
    if scan in scan_ids():
        return FOLDER / f"{scan}.nii.gz"
    raise HTTPException(404, "That scan isn't available any more. Please choose or upload it again.")


def load(scan: str) -> dict:
    """Volume, voxel size and display range. Expert outline only for the samples."""
    if scan in _loaded:
        _loaded.move_to_end(scan)
        return _loaded[scan]
    image = nib.load(image_path(scan))
    volume = np.asarray(image.dataobj, np.float32).reshape(image.shape[:3])
    truth = None
    if scan not in _uploads:
        truth = np.asarray(nib.load(FOLDER / f"{scan}_label.nii.gz").dataobj) > 0
    d = {"volume": volume, "truth": truth, "spacing": [float(z) for z in image.header.get_zooms()[:3]],
         "limits": tuple(np.percentile(volume, [1, 99.5])),
         "middle": int(truth.sum((0, 1)).argmax()) if truth is not None else volume.shape[2] // 2}
    _loaded[scan] = d
    while len(_loaded) > 4:
        _loaded.popitem(last=False)
    return d


@lru_cache(maxsize=1)
def segmenter() -> AtriumSegmenter:
    return AtriumSegmenter(MODELS / "mri_unet")


def entry(scan: str, title: str) -> dict:
    d = load(scan)
    return {"id": scan, "title": title, "slices": d["volume"].shape[2], "middle": d["middle"],
            "expert": d["truth"] is not None, "done": scan in _results,
            "metrics": _results[scan][1] if scan in _results else None}


@router.get("/scans")
def scans():
    if not (MODELS / "mri_unet" / "model.pt").exists():
        return {"available": False, "scans": [], "reason": "The MRI model hasn't been trained yet. The README "
                "explains how: python -m heartsense.mri.train"}
    return {"available": True, "max_mb": MAX_MB,
            "scans": [entry(s, f"Scan {i + 1}") for i, s in enumerate(scan_ids())]}


def check_upload(raw: bytes, name: str) -> Path:
    """Save an uploaded file if it is a single 3D scan; otherwise explain what is wrong."""
    if not raw:
        raise HTTPException(422, "This file is empty.")
    if raw[:4] in (b"\x89PNG", b"%PDF") or raw[:3] == b"\xff\xd8\xff" or raw[:2] == b"BM":
        raise HTTPException(422, "This is a picture or a PDF. The model needs a whole 3D scan, saved as a "
                                 ".nii or .nii.gz file, not a single image.")
    if raw[128:132] == b"DICM":
        raise HTTPException(422, "This is a DICOM file, which holds one slice. Convert the whole series to "
                                 "a single .nii.gz file first, for example with the free tool dcm2niix.")
    gz = raw[:2] == b"\x1f\x8b"
    try:
        head = gzip.GzipFile(fileobj=io.BytesIO(raw)).read(352) if gz else raw[:352]
    except OSError:
        raise HTTPException(422, "This file looks compressed but couldn't be opened. It may be damaged.") from None
    if len(head) < 348 or head[344:347] not in (b"n+1", b"ni1", b"n+2", b"ni2"):
        raise HTTPException(422, "This isn't a NIfTI scan. Please upload a 3D MRI saved as .nii or .nii.gz.")

    path = _temp / f"{uuid4().hex}.nii{'.gz' if gz else ''}"
    path.write_bytes(raw)
    try:
        image = nib.load(path)
        shape, zooms = image.shape, image.header.get_zooms()
        if len(shape) == 4 and shape[3] > 1:
            raise HTTPException(422, f"This file holds {shape[3]} scans over time, such as a cine MRI. Please "
                                     "upload a single 3D scan.")
        if len(shape) < 3 or min(shape[:3]) < 16:
            raise HTTPException(422, "This scan is flat or very small. The model needs a 3D stack of slices, "
                                     "at least 16 in each direction.")
        if max(shape[:3]) > 1024:
            raise HTTPException(422, "This scan is too large to process here.")
        if not all(0.2 <= z <= 10 for z in zooms[:3]):
            raise HTTPException(422, "The file doesn't say a believable size for its voxels, so the volume "
                                     "couldn't be measured.")
        np.asarray(image.dataobj[..., :1])  # make sure the image data can actually be read
        # Turn the scan to the same axis order as the scans the model learned from.
        target = nib.aff2axcodes(nib.load(FOLDER / f"{scan_ids()[0]}.nii.gz").affine)
        if nib.aff2axcodes(image.affine) != target or len(shape) == 4:
            data = np.asarray(image.dataobj).reshape(shape[:3])
            image = nib.Nifti1Image(data, image.affine).as_reoriented(
                nib.orientations.ornt_transform(nib.io_orientation(image.affine), nib.orientations.axcodes2ornt(target)))
            nib.save(image, path)
    except HTTPException:
        path.unlink(missing_ok=True)
        raise
    except Exception:
        path.unlink(missing_ok=True)
        raise HTTPException(422, f"'{name}' couldn't be read as a scan. It may be damaged.") from None
    return path


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read(MAX_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_MB * 1024 * 1024:
        raise HTTPException(422, f"This file is larger than {MAX_MB} MB.")
    path = await run_in_threadpool(check_upload, raw, Path(file.filename or "scan").name)
    scan = f"upload_{path.name.split('.')[0][:12]}"
    _uploads[scan] = path
    while len(_uploads) > KEEP_UPLOADS:
        old, old_path = _uploads.popitem(last=False)
        _loaded.pop(old, None), _results.pop(old, None)
        old_path.unlink(missing_ok=True)
    return await run_in_threadpool(entry, scan, "Your scan")


@router.post("/segment")
def segment(scan: str):
    d = load(scan)
    with _lock:  # one scan at a time keeps memory use low
        if scan not in _results:
            prob = segmenter().predict(image_path(scan))
            found = prob > 0.5
            if d["truth"] is not None:
                facts = score(found, d["truth"], d["spacing"])
            else:
                facts = {"dice": None, "hd95_mm": None, "truth_ml": None,
                         "volume_ml": float(found.sum()) * float(np.prod(d["spacing"])) / 1000}
            facts["found"] = bool(found.any())
            check = segmenter().last_check
            facts["unsure"] = bool(found.any()) and (check["doubtful"] > DOUBTFUL_ABOVE or check["connected"] < CONNECTED_BELOW
                                                     or not VOLUME_ML[0] <= facts["volume_ml"] <= VOLUME_ML[1])
            facts["doubtful_share"] = round(check["doubtful"], 3)
            facts["best_slice"] = int(found.sum((0, 1)).argmax()) if found.any() else d["middle"]
            _results[scan] = (prob, facts)
    return _results[scan][1]


@router.get("/slice")
def slice_png(scan: str, k: int, layer: str = "image"):
    d = load(scan)
    if not 0 <= k < d["volume"].shape[2]:
        raise HTTPException(404, "That slice doesn't exist.")
    if layer == "image":
        png = image_png(d["volume"], k, d["limits"])
    elif layer == "truth" and d["truth"] is not None:
        png = outline_png(d["truth"], k)
    elif layer == "mask" and scan in _results:
        png = mask_png(_results[scan][0], k)
    else:
        raise HTTPException(404, "That layer isn't available for this scan.")
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})
