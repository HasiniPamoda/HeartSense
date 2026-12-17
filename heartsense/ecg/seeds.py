"""Repeat training with several random seeds, and fit a confidence correction for each run.

    python -m heartsense.ecg.seeds

The confidence correction (temperature scaling, Guo et al., 2017) is one number fitted on the
validation patients. It changes how sure the model sounds, never which group it picks.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from ..config import REPORTS, load_config, with_rhythm
from .data import make_split
from .labels import CLASSES
from .model import predict_logits


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """The divisor for the logits that makes the validation answers most likely."""
    def loss(t):
        return -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()

    return float(minimize_scalar(loss, bounds=(0.5, 10), method="bounded").x)


def run(seed: int) -> dict:
    from .evaluate import summarise
    from .train import fit

    torch.set_num_threads(1)
    cfg = with_rhythm(load_config("ecg"))
    cfg["train"]["seed"] = seed
    parts = make_split("patientwise", cfg)
    model, _ = fit(parts, cfg, True, verbose=False)
    val, test = (predict_logits(model, parts[p]["x"], parts[p]["rhythm"]) for p in ("val", "test"))
    t = fit_temperature(val, parts["val"]["y"])
    plain, corrected = (summarise(parts["test"]["y"], softmax(test / k, axis=1)) for k in (1.0, t))
    out = {"seed": seed, "accuracy": plain["accuracy"], "macro_f1": plain["macro_f1"],
           "sensitivity": plain["flagging"]["sensitivity"], "specificity": plain["flagging"]["specificity"],
           **{f"recall_{c}": plain["per_class"][c]["recall"] for c in CLASSES},
           **{f"precision_{c}": plain["per_class"][c]["precision"] for c in CLASSES}, "temperature": t,
           "calibration_error": plain["expected_calibration_error"],
           "calibration_error_corrected": corrected["expected_calibration_error"]}
    print({k: round(v, 3) for k, v in out.items()}, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = p.parse_args()
    make_split("patientwise", with_rhythm(load_config("ecg")))  # build the cached beats once
    with ProcessPoolExecutor(a.workers) as pool:
        runs = list(pool.map(run, a.seeds))
    summary = {k: {"mean": float(np.mean([r[k] for r in runs])), "min": min(r[k] for r in runs),
                   "max": max(r[k] for r in runs)} for k in runs[0] if k != "seed"}
    (REPORTS / "ecg_seeds.json").write_text(json.dumps({"runs": runs, "summary": summary}, indent=2))
    for k, v in summary.items():
        print(f"{k:28s} {v['mean']:.3f}  ({v['min']:.3f} to {v['max']:.3f})")


if __name__ == "__main__":
    main()
