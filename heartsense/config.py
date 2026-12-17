"""Project paths and configuration. Everything is relative to the project folder."""
from __future__ import annotations

import copy
import os
import random
import tomllib
from pathlib import Path

ROOT = Path(os.environ.get("HEARTSENSE_HOME", Path(__file__).resolve().parent.parent))
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SAMPLES = ROOT / "samples"


def load_config(name: str) -> dict:
    """Read ``configs/<name>.toml``."""
    path = ROOT / "configs" / f"{name}.toml"
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("rb") as fh:
        return tomllib.load(fh)


def with_rhythm(cfg: dict) -> dict:
    """Settings for the model that also sees beat timing (the ``[rhythm]`` section)."""
    out = copy.deepcopy(cfg)
    out["data"]["bandpass"] = cfg["rhythm"]["bandpass"]
    out["train"]["weight_power"] = cfg["rhythm"]["weight_power"]
    return out


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
