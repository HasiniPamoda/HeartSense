"""Train the heartbeat classifier.

    python -m heartsense.ecg.train --split patientwise
    python -m heartsense.ecg.train --split patientwise --rhythm   # adds beat timing
    python -m heartsense.ecg.train --split beatwise
    python -m heartsense.ecg.train --split kaggle      # needs the Kaggle CSV files
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from ..config import MODELS, load_config, set_seed, with_rhythm
from .data import make_split
from .labels import CLASSES
from .model import BeatCNN, save_model
from .preprocess import to_model_input


def class_weights(y: np.ndarray, power: float) -> torch.Tensor:
    """Weights that rise as a class gets rarer, scaled so the average beat weighs 1."""
    n = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = np.where(n > 0, (n.sum() / np.maximum(n, 1)) ** power, 0.0)
    return torch.tensor(w / (w * n).sum() * n.sum(), dtype=torch.float32)


def augment(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Small, realistic changes: start up to 3 samples early/late, slight noise and scale."""
    shift = int(torch.randint(-3, 4, (1,), generator=rng))
    if shift > 0:
        x = nn.functional.pad(x[..., shift:], (0, shift))
    elif shift < 0:
        x = torch.cat([x[..., :1].expand(-1, -1, -shift), x[..., :shift]], dim=-1)
    real = (x != 0).float()  # keep the zero padding exactly zero
    noise = torch.randn(x.shape, generator=rng) * 0.01
    scale = 1 + (torch.rand(x.shape[0], 1, 1, generator=rng) - 0.5) * 0.1
    return (x * scale + noise) * real


@torch.no_grad()
def predict_logits(model: nn.Module, x: np.ndarray, rhythm: np.ndarray | None = None,
                   batch: int = 4096) -> np.ndarray:
    model.eval()
    xt = torch.from_numpy(to_model_input(x))
    rt = None
    if model.settings["rhythm"]:
        if rhythm is None:
            raise ValueError("This model needs beat timing, which single cut-out beats do not have.")
        rt = torch.from_numpy(np.asarray(rhythm, np.float32))
    parts = [model(xt[i : i + batch], None if rt is None else rt[i : i + batch])
             for i in range(0, len(xt), batch)]
    return torch.cat(parts).numpy()


def fit(parts: dict, cfg: dict, rhythm: bool = False, verbose: bool = True):
    """Train and return (best model, history). Best = highest macro-F1 on validation."""
    t = cfg["train"]
    set_seed(t["seed"])
    rng = torch.Generator().manual_seed(t["seed"])
    x, y, xv, yv = parts["train"]["x"], parts["train"]["y"], parts["val"]["x"], parts["val"]["y"]
    rv = parts["val"]["rhythm"] if rhythm else None
    rt = torch.from_numpy(parts["train"]["rhythm"]) if rhythm else None
    model = BeatCNN(**cfg["model"], beat_length=cfg["data"]["beat_length"], rhythm=rhythm)
    weights = class_weights(y, t["weight_power"])
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    steps = int(np.ceil(len(y) / t["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3 * t["learning_rate"], total_steps=steps * t["epochs"])
    xt, yt = torch.from_numpy(to_model_input(x)), torch.from_numpy(y).long()
    present = np.unique(yv)

    best, best_state, history = -1.0, None, []
    for epoch in range(1, t["epochs"] + 1):
        start, total = time.time(), 0.0
        model.train()
        order = torch.randperm(len(yt), generator=rng)
        for i in range(0, len(order), t["batch_size"]):
            idx = order[i : i + t["batch_size"]]
            xb = augment(xt[idx], rng) if t["augment"] else xt[idx]
            loss = loss_fn(model(xb, rt[idx] if rhythm else None), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        logits = predict_logits(model, xv, rv)
        val_loss = float(loss_fn(torch.from_numpy(logits), torch.from_numpy(yv).long()))
        f1 = f1_score(yv, logits.argmax(1), labels=present, average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": total / len(yt), "val_loss": val_loss,
                        "val_macro_f1": float(f1)})
        if verbose:
            print(f"epoch {epoch:2d}  train loss {total/len(yt):.4f}  val loss {val_loss:.4f}  "
                  f"val macro-F1 {f1:.4f}  ({time.time()-start:.0f}s)", flush=True)
        if f1 > best:
            best, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), history


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="patientwise", choices=["patientwise", "beatwise", "kaggle"])
    p.add_argument("--rhythm", action="store_true", help="also give the model beat timing")
    p.add_argument("--epochs", type=int, help="override the number of epochs in configs/ecg.toml")
    args = p.parse_args()
    cfg = load_config("ecg")
    if args.rhythm:
        cfg = with_rhythm(cfg)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs

    if args.rhythm and args.split == "kaggle":
        p.error("The Kaggle files hold single beats without timing, so --rhythm cannot be used with them.")
    parts = make_split(args.split, cfg)
    print({k: len(v["y"]) for k, v in parts.items()})
    model, history = fit(parts, cfg, args.rhythm)
    name = args.split + ("_rhythm" if args.rhythm else "")
    folder = MODELS / f"ecg_{name}"
    save_model(model, folder, {k: cfg["data"][k] for k in ("sampling_rate", "beat_length", "bandpass")})
    (folder / "history.json").write_text(json.dumps({"train": cfg["train"], "epochs": history}, indent=2))
    print(f"Saved to {folder}. Next: python -m heartsense.ecg.evaluate --model {name}")


if __name__ == "__main__":
    main()
