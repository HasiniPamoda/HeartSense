"""Train the left atrium segmentation model.

    python -m heartsense.mri.train                    # picks GPU or CPU settings itself
    python -m heartsense.mri.train --profile gpu      # force the full-size settings
    python -m heartsense.mri.train --resume           # continue from the last checkpoint
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.transforms import Compose
from monai.utils import set_determinism

from ..config import MODELS, load_config
from .data import split_files
from .pipeline import build_unet, choose_profile, preprocess, train_transforms


@torch.no_grad()
def validate(model, loader, profile, device) -> float:
    model.eval()
    scores = []
    for batch in loader:
        out = sliding_window_inference(batch["image"].to(device), profile["patch"], 2, model, overlap=0.25)
        pred, truth = out.argmax(1).cpu().bool(), batch["label"][:, 0].bool()
        scores.append(2 * (pred & truth).sum().item() / max((pred.sum() + truth.sum()).item(), 1))
    return sum(scores) / len(scores)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=["auto", "cpu", "gpu"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = load_config("mri")
    name, profile = choose_profile(cfg, args.profile)
    epochs, t = args.epochs or profile["epochs"], cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_determinism(t["seed"])
    folder = MODELS / "mri_unet"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Profile '{name}' on {device}, {epochs} epochs")

    files = split_files(cfg)
    train = CacheDataset(files["train"], train_transforms(profile), num_workers=2)  # caches the fixed steps
    val = CacheDataset(files["val"], Compose(preprocess(profile["spacing"])), num_workers=2)
    train_loader = DataLoader(train, batch_size=profile["batch_scans"], shuffle=True)
    val_loader = DataLoader(val, batch_size=1)

    model = build_unet(profile["channels"]).to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, batch=True)
    opt = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=epochs, power=0.9)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    start, best, history = 1, 0.0, []
    if args.resume and (folder / "last.ckpt").exists():
        ck = torch.load(folder / "last.ckpt", map_location=device, weights_only=True)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"Resuming at epoch {start}, best validation Dice so far {best:.3f}")

    for epoch in range(start, epochs + 1):
        tick, total = time.time(), 0.0
        model.train()
        for batch in train_loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            opt.zero_grad()
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        row = {"epoch": epoch, "train_loss": total / len(train_loader)}
        if epoch % profile["validate_every"] == 0 or epoch == epochs:
            row["val_dice"] = validate(model, val_loader, profile, device)
            if row["val_dice"] > best:
                best = row["val_dice"]
                torch.save(model.state_dict(), folder / "model.pt")
                info = {"profile": profile, "profile_name": name, "best_epoch": epoch, "val_dice": best,
                        "train_scans": len(files["train"])}
                (folder / "config.json").write_text(json.dumps(info, indent=2))
        history.append(row)
        print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items())
              + f"  ({time.time() - tick:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "history": history}, folder / "last.ckpt")
        (folder / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best validation Dice {best:.3f}. Next: python -m heartsense.mri.evaluate")


if __name__ == "__main__":
    main()
