"""Score the model on the test scans and copy demo scans into samples/mri.

    python -m heartsense.mri.evaluate
"""
from __future__ import annotations

import json
import shutil

import nibabel as nib
import numpy as np

from ..config import FIGURES, MODELS, REPORTS, SAMPLES, load_config
from ..style import CORAL, MUTED, TEAL, use_style
from .data import split_files
from .metrics import score
from .pipeline import AtriumSegmenter
from .render import BLUE_GREY, _colour, _view


def main() -> None:
    cfg = load_config("mri")
    model, files = AtriumSegmenter(MODELS / "mri_unet"), split_files(cfg)["test"]
    demo = SAMPLES / "mri"
    demo.mkdir(parents=True, exist_ok=True)
    plt = use_style()
    fig, axes = plt.subplots(2, len(files), figsize=(3.1 * len(files), 6.4), squeeze=False)
    cases = []
    for col, f in enumerate(files):
        image, label = nib.load(f["image"]), nib.load(f["label"])
        truth, volume = np.asarray(label.dataobj) > 0, np.asarray(image.dataobj)
        prob = model.predict(f["image"])
        cases.append({"id": f["id"], **score(prob > 0.5, truth, image.header.get_zooms()[:3])})
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in cases[-1].items()}, flush=True)

        k = int(truth.sum((0, 1)).argmax())  # the slice with the most atrium in the expert's drawing
        lo, hi = np.percentile(volume, [1, 99.5])
        grey = _colour(np.clip((_view(volume, k) - lo) / (hi - lo), 0, 1) ** 0.8, BLUE_GREY) / 255
        for row in (0, 1):
            ax = axes[row, col]
            ax.imshow(grey)
            ax.set_axis_off()
        p = np.ma.masked_less(_view(prob, k), 0.5)
        axes[1, col].imshow(p, cmap="autumn", vmin=0.5, vmax=1, alpha=0.75)
        axes[1, col].contour(_view(truth.astype(float), k), [0.5], colors=["#E1F7FF"], linewidths=1.2)
        axes[0, col].set_title(f["id"], fontsize=10)
        axes[1, col].set_title(f"Dice {cases[-1]['dice']:.2f}", fontsize=10)
        if f["id"] in cfg["data"]["demo_scans"]:
            shutil.copyfile(f["image"], demo / f"{f['id']}.nii.gz")
            shutil.copyfile(f["label"], demo / f"{f['id']}_label.nii.gz")
    fig.suptitle("Test scans: model in red to yellow, expert outline in white", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "mri_test_scans.png")

    h = json.loads((MODELS / "mri_unet" / "history.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    a.plot([r["epoch"] for r in h], [r["train_loss"] for r in h], color=MUTED)
    a.set(title="Training loss (Dice + cross-entropy)", xlabel="Epoch")
    v = [(r["epoch"], r["val_dice"]) for r in h if "val_dice" in r]
    b.plot(*zip(*v), color=TEAL)
    b.plot(*max(v, key=lambda r: r[1]), "o", color=CORAL, ms=8)
    b.set(title="Validation Dice (dot: epoch kept)", xlabel="Epoch")
    fig.tight_layout()
    fig.savefig(FIGURES / "mri_training.png")

    keys = [k for k in cases[0] if k != "id"]
    info = model.info
    found = {k: [c[k] for c in cases if c[k] is not None] for k in keys}  # no distance if nothing was drawn
    mean = {k: float(np.mean(v)) if v else None for k, v in found.items()}
    note = ("This is a small version trained on a laptop-class processor." if info["profile_name"] == "cpu" else "")
    out = {"cases": cases, "mean": mean, "dice_range": [min(c["dice"] for c in cases), max(c["dice"] for c in cases)],
           "model": info, "note": note}
    (REPORTS / "mri.json").write_text(json.dumps(out, indent=2))
    print(f"Mean Dice {mean['dice']:.3f} over {len(cases)} test scans")


if __name__ == "__main__":
    main()
