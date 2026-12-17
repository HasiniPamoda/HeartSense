"""The 1D convolutional network and saving/loading of trained models."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .labels import CLASSES
from .preprocess import to_model_input


class BeatCNN(nn.Module):
    """Three Conv1D blocks (32 filters, kernel 5), a 64-unit dense layer, five outputs.

    With ``rhythm=True`` four timing numbers (see ``preprocess.rhythm_features``) pass through
    a small branch of their own and join just before the output. Feeding them in among the 736
    convolutional features did not work: the network ignored them. Without ``rhythm`` the
    network sees exactly what the Kaggle dataset offers: the shape of one beat.

    ``channels=2`` shows each beat next to the person's usual beat (``preprocess.context_windows``).

    ``shape_dropout`` hides the whole shape branch for that share of beats during training,
    so the timing branch has to learn something useful on its own.

    Returns logits. Softmax is applied by the loss in training and by the predictor later.
    """

    def __init__(self, filters=32, kernel_size=5, dense_units=64, dropout=0.3,
                 beat_length=187, classes=len(CLASSES), rhythm=False,
                 shape_dropout=0.0, channels=1):
        super().__init__()
        self.settings = dict(filters=filters, kernel_size=kernel_size, dense_units=dense_units,
                             dropout=dropout, beat_length=beat_length, classes=classes,
                             rhythm=rhythm, shape_dropout=shape_dropout,
                             channels=channels)

        def block(c_in):
            return nn.Sequential(
                nn.Conv1d(c_in, filters, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(filters), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(dropout / 2))

        self.features = nn.Sequential(block(channels), block(filters), block(filters))
        self.head = nn.Sequential(
            nn.Linear(filters * (beat_length // 8), dense_units), nn.ReLU(), nn.Dropout(dropout))
        self.timing = nn.Sequential(nn.BatchNorm1d(4), nn.Linear(4, 16), nn.ReLU(),
                                    nn.Linear(16, 16), nn.ReLU()) if rhythm else None
        self.output = nn.Linear(dense_units + (16 if rhythm else 0), classes)

    def forward(self, x, rhythm=None):
        z = self.head(self.features(x).flatten(1))
        if self.timing is not None:
            hide = self.settings["shape_dropout"]
            if self.training and hide:
                z = z * (torch.rand(len(z), 1, device=z.device) >= hide)
            z = torch.cat([z, self.timing(rhythm)], dim=1)
        return self.output(z)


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


def save_model(model: BeatCNN, folder: Path, preprocessing: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    info = {"model": model.settings, "classes": CLASSES, "preprocessing": preprocessing}
    (folder / "config.json").write_text(json.dumps(info, indent=2))


def load_model(folder: Path) -> tuple[BeatCNN, dict]:
    if not (folder / "model.pt").exists():
        raise FileNotFoundError(
            f"No trained model in {folder}. Train one with: python -m heartsense.ecg.train")
    info = json.loads((folder / "config.json").read_text())
    model = BeatCNN(**info["model"])
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return model.eval(), info
