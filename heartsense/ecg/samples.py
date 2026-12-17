"""Cut the sample recordings used in the app and the typical beat for each class.

    python -m heartsense.ecg.samples

All strips come from test patients, so the app's model has never seen these people. Each
strip is chosen by the cardiologists' labels alone (the 60 seconds richest in the class of
interest), never by how well the model does on it.
"""
from __future__ import annotations

import json

import numpy as np

from ..config import ROOT, SAMPLES, load_config
from .data import build_mitbih, find_mitbih, read_record
from .labels import CLASSES, INDEX

SECONDS = 60
STRIPS = [
    ("steady", 103, "N", "A steady rhythm", "Regular beats with very little change from one to the next."),
    ("early-upper", 232, "S", "Early beats from the upper heart", "Many beats arrive sooner than expected."),
    ("extra-lower", 233, "V", "Extra beats from the lower heart", "Wide, tall beats appear between the normal ones."),
    ("mixed", 213, "F", "A mix of beat shapes", "Normal, wide and in-between beats in one minute."),
    ("pacemaker", 217, "Q", "A heart with a pacemaker", "Many of these beats are started by a pacemaker."),
]


def main() -> None:
    cfg = load_config("ecg")
    fs, folder = cfg["data"]["sampling_rate"], find_mitbih(ROOT / cfg["data"]["raw_dir"])
    out = SAMPLES / "ecg"
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for key, rec, focus, title, text in STRIPS:
        assert rec in cfg["split"]["test_records"], f"Record {rec} is not a test patient"
        x, peaks, y, lead = read_record(folder, rec, fs, False)
        n = SECONDS * fs
        starts = np.arange(0, len(x) - n, 5 * fs)
        hits = [int(((peaks >= s) & (peaks < s + n) & (y == INDEX[focus])).sum()) for s in starts]
        s = int(starts[int(np.argmax(hits))])
        inside = (peaks >= s) & (peaks < s + n)
        np.savetxt(out / f"{key}.csv", np.column_stack([np.arange(n) / fs, x[s : s + n]]),
                   delimiter=",", fmt=["%.3f", "%.4f"], header=f"time_s,{lead}_mV", comments="")
        index.append({"id": key, "title": title, "text": text, "record": rec, "lead": lead, "seconds": SECONDS,
                      "start_s": s / fs, "expert": [[int(p - s), CLASSES[k]] for p, k in zip(peaks[inside], y[inside])]})
    (out / "index.json").write_text(json.dumps(index))

    # A small file in the Kaggle one-beat-per-row layout, for trying the upload box.
    d = build_mitbih(cfg)
    test = np.isin(d["record"], cfg["split"]["test_records"])
    rng = np.random.default_rng(cfg["train"]["seed"])
    rows = np.concatenate([rng.choice(np.flatnonzero(test & (d["y"] == k)), 5, replace=False) for k in range(5)])
    np.savetxt(out / "single_beats_kaggle_layout.csv", np.column_stack([d["x"][rows], d["y"][rows]]),
               delimiter=",", fmt="%.4f")

    # Median training beat per class, drawn beside results as a visual reference.
    train = np.isin(d["record"], cfg["split"]["train_records"])
    typical = {c: np.median(d["x"][train & (d["y"] == i)], axis=0).round(3).tolist() for i, c in enumerate(CLASSES)}
    (out / "typical_beats.json").write_text(json.dumps(typical))
    for r in index:
        counts = {c: sum(1 for _, k in r["expert"] if k == c) for c in CLASSES}
        print(f"{r['id']:12s} record {r['record']}  {counts}")


if __name__ == "__main__":
    main()
