"""Compare preprocessing and class-weight settings on the validation patients.

    python -m heartsense.ecg.compare

The test patients are never looked at here. Results go to reports/ecg_settings.json.
"""
from __future__ import annotations

import copy
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score

from ..config import REPORTS, load_config
from .data import make_split
from .model import predict_logits
from .train import fit


GRID = [  # (rhythm, bandpass, weight_power, shape_dropout)
    (False, False, 0.0, 0.0), (False, False, 0.5, 0.0), (False, False, 1.0, 0.0), (False, True, 0.5, 0.0),
    (True, False, 0.0, 0.0), (True, False, 0.5, 0.0), (True, False, 1.0, 0.0),
    (True, True, 0.5, 0.0), (True, True, 1.0, 0.0), (True, True, 0.5, 0.3), (True, True, 1.0, 0.3),
]


def run(setting: tuple) -> dict:
    """Train one setting twice (two seeds) on a single processor core."""
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    rhythm, bandpass, power, hide = setting
    base = load_config("ecg")
    cfg = copy.deepcopy(base)
    cfg["data"]["bandpass"], cfg["train"]["weight_power"] = bandpass, power
    cfg["model"]["shape_dropout"] = hide
    parts = make_split("patientwise", cfg)
    val, scores, recalls = parts["val"], [], []
    for seed in (1, 2):
        cfg["train"]["seed"] = seed
        model, _ = fit(parts, cfg, rhythm, verbose=False)
        pred = predict_logits(model, val["x"], val["rhythm"]).argmax(1)
        seen = np.unique(val["y"])
        scores.append(f1_score(val["y"], pred, labels=seen, average="macro", zero_division=0))
        recalls.append(recall_score(val["y"], pred, labels=seen, average=None, zero_division=0))
    row = {"rhythm": rhythm, "bandpass": bandpass, "weight_power": power, "shape_dropout": hide,
           "val_macro_f1": float(np.mean(scores)), "val_macro_f1_runs": [float(s) for s in scores],
           "val_recall_NSVF": [round(float(r), 3) for r in np.mean(recalls, axis=0)]}
    print(row, flush=True)
    return row


def main() -> None:
    cfg = load_config("ecg")
    for bandpass in (False, True):  # build the cached beats once, before the workers start
        cfg["data"]["bandpass"] = bandpass
        make_split("patientwise", cfg)
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(run, GRID))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "ecg_settings.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
