"""Why did the model give this answer? Two simple explanations for one beat.

1. Where it looked: Grad-CAM (Selvaraju et al., 2017) on the last convolutional block,
   stretched back to the 187 input samples. High values mark the parts of the beat that pushed
   the model towards its answer.
2. Whether timing mattered: the same beat scored again as if it had arrived exactly on time.

    python -m heartsense.ecg.explain     # check that the highlighted parts really matter

The check replaces the most highlighted fifth of each beat with the person's usual beat and
compares the drop in confidence with replacing a random fifth (the "deletion" test).
"""
from __future__ import annotations

import json

import numpy as np
import torch
from scipy.special import softmax

from ..config import MODELS, REPORTS, load_config
from .model import BeatCNN, load_model
from .preprocess import to_model_input


def grad_cam(model: BeatCNN, x: np.ndarray, rhythm: np.ndarray | None, cls: np.ndarray) -> np.ndarray:
    """Attention maps for a batch: (beats, 187), each scaled so its maximum is 1."""
    model.eval()
    xt = torch.from_numpy(to_model_input(x))
    with torch.enable_grad():
        a = model.features(xt)
        a.retain_grad()
        z = model.head(a.flatten(1))
        if model.timing is not None:
            z = torch.cat([z, model.timing(torch.from_numpy(np.asarray(rhythm, np.float32)))], dim=1)
        logits = model.output(z)
        logits.gather(1, torch.as_tensor(cls).long()[:, None]).sum().backward()
    weights = a.grad.mean(2, keepdim=True)
    cam = torch.relu((weights * a).sum(1)).detach().numpy()
    n = x.shape[-1]
    centres = (np.arange(cam.shape[1]) + 0.5) * n / cam.shape[1]
    cam = np.stack([np.interp(np.arange(n), centres, c) for c in cam])
    return cam / np.maximum(cam.max(1, keepdims=True), 1e-9)


def scores(model, x, rhythm) -> np.ndarray:
    from .model import predict_logits

    return softmax(predict_logits(model, x, rhythm), axis=1)


def explain_beat(model: BeatCNN, x: np.ndarray, rhythm: np.ndarray | None) -> dict:
    """Explanation for one beat; ``x`` is (channels, 187), ``rhythm`` four numbers or None."""
    x = np.asarray(x, np.float32)[None]
    r = None if rhythm is None else np.asarray(rhythm, np.float32)[None]
    p = scores(model, x, r)[0]
    cls = int(p.argmax())
    out = {"cls": cls, "cam": grad_cam(model, x, r, np.array([cls]))[0].round(3).tolist(),
           "beat": x[0, 0].round(3).tolist(), "usual": x[0, 1].round(3).tolist() if x.shape[1] > 1 else None,
           "start_ms": -500 if x.shape[1] > 1 else 0, "p": float(p[cls]), "p_on_time": None}
    if r is not None:
        out["p_on_time"] = float(scores(model, x, np.zeros_like(r))[0][cls])
    return out


def main() -> None:
    from .wide import build, parts_for, configure

    cfg = load_config("ecg")
    model, _ = load_model(MODELS / "ecg_wide")
    wcfg, _, _ = configure("usual beat, two databases, softer weights", 42)
    test, inc = parts_for(wcfg, True, True)["test"], build("incartdb", cfg)
    x = np.concatenate([test["x"], inc["context"]]).astype(np.float32)
    r = np.concatenate([test["rhythm"], inc["rhythm"]])
    rng = np.random.default_rng(42)
    p = scores(model, x, r)
    pred = p.argmax(1)
    pick = rng.choice(np.flatnonzero(pred != 0), 2000, replace=False)  # beats the model flagged
    x, r, pred, base = x[pick], r[pick], pred[pick], p[pick, pred[pick]]
    cam = grad_cam(model, x, r, pred)
    k = x.shape[-1] // 5
    drops = {}
    for name, where in (("highlighted", np.argsort(-cam, axis=1)[:, :k]),
                        ("random", np.stack([rng.choice(x.shape[-1], k, replace=False) for _ in x]))):
        changed = x.copy()
        rows = np.arange(len(x))[:, None]
        changed[rows, 0, where] = x[rows, 1, where]  # swap in the usual beat there
        drops[name] = float((base - scores(model, changed, r)[np.arange(len(x)), pred]).mean())
    on_time = scores(model, x, np.zeros_like(r))[np.arange(len(x)), pred]
    out = {"beats": len(x), "share_replaced": 0.2, "confidence_drop": drops,
           "timing_mattered_share": float(((base - on_time) > 0.15).mean())}
    (REPORTS / "ecg_explain_check.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
