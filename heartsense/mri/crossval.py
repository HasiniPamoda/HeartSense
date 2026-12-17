"""Five-fold cross-validation: every labelled scan is tested once by a model that never saw it.

    python -m heartsense.mri.crossval          # about 2.5 hours without a GPU; safe to stop and restart

Nothing is chosen on held-out scans. Every fold trains for the configured number of epochs
and its final weights are used. Finished folds are kept in models/mri_folds.
"""
from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import torch
from monai.data import CacheDataset, DataLoader
from monai.losses import DiceCELoss
from monai.utils import set_determinism

from ..config import MODELS, REPORTS, load_config
from .data import split_files
from .metrics import score
from .pipeline import AtriumSegmenter, build_unet, choose_profile, train_transforms

FOLDS = 5


def train_fold(files: list[dict], profile: dict, cfg: dict, checkpoint) -> torch.nn.Module:
    t = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_determinism(t["seed"])
    loader = DataLoader(CacheDataset(files, train_transforms(profile), num_workers=2, progress=False),
                        batch_size=profile["batch_scans"], shuffle=True)
    model = build_unet(profile["channels"]).to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, batch=True)
    opt = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=profile["epochs"], power=0.9)
    start = 1
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start = ck["epoch"] + 1
        print(f"  continuing at epoch {start}", flush=True)
    for epoch in range(start, profile["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in loader:
            opt.zero_grad()
            loss = loss_fn(model(batch["image"].to(device)), batch["label"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
            opt.step()
            total += loss.item()
        sched.step()
        if epoch % 10 == 0:
            print(f"  epoch {epoch}, average loss {total / len(loader):.3f}", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": epoch}, checkpoint)
    return model


def main() -> None:
    cfg = load_config("mri")
    name, profile = choose_profile(cfg)
    files = sorted(sum(split_files(cfg).values(), []), key=lambda f: f["id"])
    order = np.random.default_rng(cfg["train"]["seed"]).permutation(len(files))
    root = MODELS / "mri_folds"
    cases = []
    for k in range(FOLDS):
        held_out = [files[i] for i in order[k::FOLDS]]
        folder = root / f"fold_{k + 1}"
        folder.mkdir(parents=True, exist_ok=True)
        done = folder / "scores.json"
        if not done.exists():
            print(f"Fold {k + 1} of {FOLDS}, held out: {[f['id'] for f in held_out]}", flush=True)
            model = train_fold([f for f in files if f not in held_out], profile, cfg, folder / "last.ckpt")
            torch.save(model.state_dict(), folder / "model.pt")
            (folder / "config.json").write_text(json.dumps({"profile": profile, "profile_name": name}))
            segmenter, rows = AtriumSegmenter(folder), []
            for f in held_out:
                label = nib.load(f["label"])
                rows.append({"id": f["id"], "fold": k + 1, **score(
                    segmenter.predict(f["image"]) > 0.5, np.asarray(label.dataobj) > 0, label.header.get_zooms()[:3])})
                print(f"  {f['id']}  Dice {rows[-1]['dice']:.3f}", flush=True)
            done.write_text(json.dumps(rows))
        cases += json.loads(done.read_text())
    dice = np.array([c["dice"] for c in cases])
    error = np.array([abs(c["volume_ml"] - c["truth_ml"]) / c["truth_ml"] for c in cases])
    hd = np.array([c["hd95_mm"] for c in cases if c["hd95_mm"] is not None])
    out = {"cases": sorted(cases, key=lambda c: c["id"]), "dice_mean": float(dice.mean()), "dice_sd": float(dice.std(ddof=1)),
           "dice_min": float(dice.min()), "dice_max": float(dice.max()), "hd95_median_mm": float(np.median(hd)),
           "volume_error_mean": float(error.mean()), "volume_error_max": float(error.max()), "epochs": profile["epochs"]}
    (REPORTS / "mri_crossval.json").write_text(json.dumps(out, indent=2))
    print({k: v for k, v in out.items() if k != "cases"})


if __name__ == "__main__":
    main()
