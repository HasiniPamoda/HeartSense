"""Score the app's whole chain on the test patients: find beats, cut them out, classify them.

    python -m heartsense.ecg.pipeline_test

``evaluate`` starts from beat positions marked by cardiologists. The app has to find beats
itself, so here a beat the finder misses counts as missed, and a beat it invents counts as a
false alarm if it gets flagged. Each recording is scored whole and in one-minute pieces,
because short uploads leave less rhythm to compare with.
"""
from __future__ import annotations

import json

import numpy as np

from ..config import MODELS, REPORTS, ROOT, load_config
from .data import find_mitbih, read_record
from .labels import CLASSES
from .predict import BeatClassifier
from .upload import Recording, UploadError

TOLERANCE = 19  # samples at 125 Hz, about 150 ms


def pair(found: np.ndarray, truth: np.ndarray) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match detected and annotated beats one to one. Returns pairs, missed and invented."""
    i = j = 0
    pairs, missed, extra = [], [], []
    while i < len(found) and j < len(truth):
        d = found[i] - truth[j]
        if abs(d) <= TOLERANCE:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif d < 0:
            extra.append(i)
            i += 1
        else:
            missed.append(j)
            j += 1
    return pairs, missed + list(range(j, len(truth))), extra + list(range(i, len(found)))


def score(model: BeatClassifier, records: list[int], folder, seconds: int | None) -> dict:
    table = np.zeros((6, 6), int)  # rows: true class + "no beat"; columns: answer + "not found"
    unreadable = 0
    for rec in records:
        x, peaks, y, _ = read_record(folder, rec, 125, False)
        size = len(x) if seconds is None else seconds * 125
        for start in range(0, len(x) - size + 1, size):
            end = start + size
            # the last 1.5 s cannot hold a full beat, so it is left out of the count
            inside = (peaks >= start) & (peaks < end - 188)
            truth, labels = peaks[inside] - start, y[inside]
            try:
                beats = model.analyse(Recording("strip", signal=x[start:end]))["beats"]
            except UploadError:
                unreadable += 1
                np.add.at(table, (labels, 5), 1)
                continue
            found = np.array([b["r"] for b in beats])
            answer = np.array([CLASSES.index(b["cls"]) for b in beats])
            keep = found < size - 188
            found, answer = found[keep], answer[keep]
            pairs, missed, extra = pair(found, truth)
            for i, j in pairs:
                table[labels[j], answer[i]] += 1
            np.add.at(table, (labels[missed], 5), 1)
            np.add.at(table, (5, answer[extra]), 1)
    real, hit = table[:5].sum(1), np.diag(table)[:5]
    recall, precision = hit / real, hit / np.maximum(table[:, :5].sum(0), 1)
    flagged_right = table[1:5, 1:5].sum()
    return {
        "beats": int(real.sum()), "not_found": int(table[:5, 5].sum()), "invented": int(table[5].sum()),
        "unreadable_pieces": unreadable, "accuracy": float(hit.sum() / real.sum()),
        "macro_f1": float(np.mean(2 * recall * precision / np.maximum(recall + precision, 1e-9))),
        "recall": dict(zip(CLASSES, recall.round(4).tolist())),
        "precision": dict(zip(CLASSES, precision.round(4).tolist())),
        "sensitivity": float(flagged_right / real[1:].sum()),
        "flag_precision": float(flagged_right / max(table[:, 1:5].sum(), 1)),
        "table": table.tolist(),
    }


def main() -> None:
    cfg = load_config("ecg")
    folder = find_mitbih(ROOT / cfg["data"]["raw_dir"])
    model = BeatClassifier(MODELS / f"ecg_{cfg['app']['default_model']}")
    out = {}
    for name, seconds in (("whole_recording", None), ("five_minute_pieces", 300), ("one_minute_pieces", 60)):
        r = out[name] = score(model, cfg["split"]["test_records"], folder, seconds)
        print(f"{name}: accuracy {r['accuracy']:.3f}, macro-F1 {r['macro_f1']:.3f}, sensitivity "
              f"{r['sensitivity']:.3f}, not found {r['not_found']}, invented {r['invented']}, recall {r['recall']}", flush=True)
    (REPORTS / "ecg_pipeline.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
