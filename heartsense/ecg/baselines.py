"""Simpler models on the same data and tests, to show what each part of the final model adds.

    python -m heartsense.ecg.baselines

    always normal       answers "normal" for every beat
    timing only         gradient boosting on the four beat-timing numbers
    shape only          the CNN on single beats, no timing, no usual beat
    shape + timing      the CNN with the timing branch
    final model         shape + timing + the person's usual beat (the app's model, seed 42)

All are trained on the same recordings with seed 42 and tested once on the MIT-BIH test
patients and on INCART.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix

from ..config import MODELS, REPORTS, load_config
from .model import load_model, predict_logits
from .wide import build, configure, from_confusion, parts_for


def table(y, pred) -> list:
    return confusion_matrix(y, pred, labels=range(5)).tolist()


def train_cnn(rhythm: bool) -> dict:
    from .train import fit

    torch.set_num_threads(1)
    cfg, _, _ = configure("usual beat, two databases, softer weights", 42)
    parts = parts_for(cfg, True, False)
    model, _ = fit(parts, cfg, rhythm, verbose=False)
    inc = build("incartdb", cfg)
    out = {}
    for name, x, r, y in (("mitbih", parts["test"]["x"], parts["test"]["rhythm"], parts["test"]["y"]),
                          ("incart", inc["single"], inc["rhythm"], inc["y"])):
        out[name] = table(y, predict_logits(model, x, r if rhythm else None).argmax(1))
    print("shape + timing" if rhythm else "shape only", "done", flush=True)
    return out


def main() -> None:
    cfg, _, _ = configure("usual beat, two databases, softer weights", 42)
    single, context, inc = parts_for(cfg, True, False), parts_for(cfg, True, True), build("incartdb", cfg)
    tests = {"mitbih": (context["test"], single["test"]), "incart": ({"x": inc["context"], "rhythm": inc["rhythm"], "y": inc["y"]}, None)}
    results: dict[str, dict] = {}

    with ProcessPoolExecutor(2) as pool:
        cnn = {name: pool.submit(train_cnn, rhythm) for name, rhythm in (("shape only", False), ("shape + timing", True))}

        results["always normal"] = {k: table(t[0]["y"], np.zeros_like(t[0]["y"])) for k, t in tests.items()}

        train = single["train"]
        n = np.bincount(train["y"], minlength=5)
        weight = (n.sum() / np.maximum(n, 1)) ** cfg["train"]["weight_power"]
        timing = HistGradientBoostingClassifier(random_state=42).fit(train["rhythm"], train["y"], sample_weight=weight[train["y"]])
        results["timing only"] = {k: table(t[0]["y"], timing.predict(t[0]["rhythm"])) for k, t in tests.items()}

        final, _ = load_model(MODELS / "ecg_wide")
        results["final model"] = {k: table(t[0]["y"], predict_logits(final, t[0]["x"], t[0]["rhythm"]).argmax(1))
                                  for k, t in tests.items()}
        for name, job in cnn.items():
            results[name] = job.result()

    order = ["always normal", "timing only", "shape only", "shape + timing", "final model"]
    out = {name: {k: from_confusion(np.array(results[name][k])) for k in ("mitbih", "incart")} for name in order}
    (REPORTS / "ecg_baselines.json").write_text(json.dumps(out, indent=2))
    for name in order:
        for k in ("mitbih", "incart"):
            r = out[name][k]
            print(f"{name:15s} {k:7s} acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}  "
                  f"S Se {r['per_class']['S']['recall']:.2f} +P {r['per_class']['S']['precision']:.2f}  "
                  f"V Se {r['per_class']['V']['recall']:.2f} +P {r['per_class']['V']['precision']:.2f}")


if __name__ == "__main__":
    main()
