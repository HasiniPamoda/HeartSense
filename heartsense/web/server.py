"""HeartSense web app: a small FastAPI server in front of the trained models.

    python -m heartsense.web        # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import csv
import io
import json
import logging
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ..config import FIGURES, MODELS, REPORTS, SAMPLES, load_config
from ..ecg.labels import CLASSES, NAMES
from ..ecg.predict import BeatClassifier
from ..ecg.upload import Recording, UploadError, read_upload

log = logging.getLogger("heartsense")
CFG = load_config("ecg")
STATIC = Path(__file__).parent / "static"
DISCLAIMER = ("HeartSense is an educational and research application. Its predictions are not medical diagnoses "
              "and should not be used to make healthcare decisions.")

app = FastAPI(title="HeartSense", docs_url="/api/docs", openapi_url="/api/openapi.json")

# Uploads live in memory only, newest 20, and vanish when the server stops.
_uploads: OrderedDict[str, tuple[str, Recording]] = OrderedDict()


@app.exception_handler(UploadError)
async def upload_error(_, exc: UploadError):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(FileNotFoundError)
async def missing_file(_, exc: FileNotFoundError):
    log.error("%s", exc)
    return JSONResponse({"detail": f"Something HeartSense needs is missing. {exc}"}, status_code=503)


@lru_cache(maxsize=4)
def classifier(name: str) -> BeatClassifier:
    return BeatClassifier(MODELS / f"ecg_{name}", CFG["app"]["unsure_below"])


@lru_cache(maxsize=1)
def sample_index() -> list[dict]:
    return json.loads((SAMPLES / "ecg" / "index.json").read_text())


def report(name: str) -> dict | None:
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_recording(source: str) -> tuple[str, Recording, dict | None]:
    """``source`` is ``sample:<id>`` or ``upload:<id>``."""
    kind, _, key = source.partition(":")
    if kind == "sample":
        meta = next((s for s in sample_index() if s["id"] == key), None)
        if meta is None:
            raise HTTPException(404, "That sample doesn't exist.")
        raw = (SAMPLES / "ecg" / f"{key}.csv").read_bytes()
        rec = read_upload(raw, None)
        rec.notes = []
        return meta["title"], rec, meta
    if kind == "upload" and key in _uploads:
        name, rec = _uploads[key]
        return name, rec, None
    raise HTTPException(404, "That recording is no longer available. Please upload it again.")


def preview(rec: Recording) -> dict:
    if rec.kind == "strip":
        return {"kind": "strip", "fs": 125, "signal": [round(float(v), 3) for v in rec.signal],
                "seconds": round(len(rec.signal) / 125, 1), "notes": rec.notes}
    show = rec.beats[:12]
    return {"kind": "beats", "fs": 125, "count": len(rec.beats), "notes": rec.notes,
            "signal": [round(float(v), 3) for b in show for v in b[: max(40, int((b != 0).nonzero()[0].max()) + 1)]]}


@app.get("/api/info")
def info():
    """Everything the pages need to explain themselves: classes, typical beats, test results."""
    typical = SAMPLES / "ecg" / "typical_beats.json"
    names = ("wide", "patientwise_rhythm", "patientwise", "beatwise", "kaggle")
    return {"classes": CLASSES, "names": NAMES, "disclaimer": DISCLAIMER,
            "typical": json.loads(typical.read_text()) if typical.exists() else {},
            "results": {n: r for n in names if (r := report(f"ecg_{n}"))},
            "figures": sorted(p.name for p in FIGURES.glob("*.png")), "mri": report("mri"),
            "mri_cv": report("mri_crossval")}


@app.get("/api/samples")
def samples():
    out = []
    for s in sample_index():
        _, rec, _ = load_recording(f"sample:{s['id']}")
        out.append({k: s[k] for k in ("id", "title", "text", "record", "seconds", "lead")}
                   | {"spark": [round(float(v), 3) for v in rec.signal[: 5 * 125 : 2]]})
    return out


@app.get("/api/preview")
def get_preview(source: str):
    name, rec, meta = load_recording(source)
    return {"source": source, "name": name, "sample": meta is not None, **preview(rec)}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), sampling_rate: float | None = Form(None)):
    limit = CFG["app"]["max_upload_mb"]
    raw = await file.read(limit * 1024 * 1024 + 1)
    if len(raw) > limit * 1024 * 1024:
        raise UploadError(f"This file is larger than {limit} MB. Please upload a shorter recording.")
    rec = await run_in_threadpool(read_upload, raw, sampling_rate, CFG["app"]["max_minutes"])
    key = uuid4().hex
    _uploads[key] = (Path(file.filename or "Your recording").name, rec)
    while len(_uploads) > 20:
        _uploads.popitem(last=False)
    return get_preview(f"upload:{key}")


@app.post("/api/analyse")
def analyse(source: str = Query(...)):
    name, rec, meta = load_recording(source)
    # Cut-out beats carry no timing, so they go to the model trained on beat shape alone.
    model = CFG["app"]["default_model"] if rec.kind == "strip" else "patientwise"
    result = classifier(model).analyse(rec)
    if meta:  # samples come with the cardiologists' labels: attach the nearest one to each beat
        for beat in result["beats"]:
            pos, label = min(meta["expert"], key=lambda e: abs(e[0] - beat["r"]))
            if abs(pos - beat["r"]) <= 19:
                beat["expert"] = label
    return {"source": source, "name": name, "sample": meta is not None, "model": model, **result}


@app.get("/api/explain")
def explain(source: str, i: int):
    """Where the model looked for one beat, and whether its timing mattered."""
    _, rec, _ = load_recording(source)
    model = CFG["app"]["default_model"] if rec.kind == "strip" else "patientwise"
    return classifier(model).explain(rec, i)


@app.get("/api/template/{kind}")
def template(kind: str):
    """Example files showing the two layouts the upload box accepts."""
    if kind == "beats":
        return FileResponse(SAMPLES / "ecg" / "single_beats_kaggle_layout.csv", filename="heartsense_single_beats.csv")
    if kind == "strip":
        return FileResponse(SAMPLES / "ecg" / "mixed.csv", filename="heartsense_continuous.csv")
    raise HTTPException(404, "No such example file.")


@app.post("/api/export")
def export(source: str = Query(...)):
    """The per-beat results as a CSV file."""
    r = analyse(source)
    buf = io.StringIO()
    buf.write(f"# {DISCLAIMER}\n")
    w = csv.writer(buf)
    w.writerow(["beat", "time_s", "predicted_class", "confidence", "potentially_abnormal", *[f"p_{c}" for c in CLASSES]])
    for b in r["beats"]:
        w.writerow([b["i"] + 1, b["t"], b["cls"], max(b["p"]), b["flagged"], *b["p"]])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=heartsense_beats.csv"})


try:  # Part 2 is optional: without MONAI installed the ECG app still runs.
    from ..mri.api import router as mri_router

    app.include_router(mri_router)
    MRI_READY = True
except Exception as exc:  # whatever is wrong with the MRI libraries, the ECG pages should still start
    MRI_READY = False
    log.warning("The heart MRI part is switched off: %s", exc)
    # Windows can refuse to load a library file; reinstalling packages would not help then.
    MRI_REASON = ("Windows security settings blocked a library that the heart MRI part needs. The ECG pages still work."
                  if "policy" in str(exc).lower() else
                  "The heart MRI part needs a few extra packages. Install them with: "
                  "pip install -r requirements-mri.txt")

    @app.get("/api/mri/scans")
    def mri_unavailable():
        return {"available": False, "scans": [],
                "reason": MRI_REASON}


if FIGURES.exists():
    app.mount("/figures", StaticFiles(directory=FIGURES), name="figures")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")
