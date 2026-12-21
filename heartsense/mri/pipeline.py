"""Transforms, network and prediction for the left atrium model.

Adapted from MONAI's spleen_segmentation_3d tutorial. What had to change for this dataset:

* CT window (-57 to 164 HU)     -> per-scan percentile scaling, as MRI has no fixed units
* CropForeground on air         -> dropped; MRI background is noisy, not a clean zero
* 1.5 x 1.5 x 2 mm spacing      -> 2 mm cubes (CPU) or the native 1.25 x 1.25 x 1.37 mm (GPU)
* batch norm                    -> instance norm, because batches hold only a few patches
* Dice loss                     -> Dice + cross-entropy; the atrium fills about 0.4% of a scan
* no augmentation               -> small rotations, zoom, contrast and noise for 13 scans
* (new) keep only the largest connected region, since there is one left atrium
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from monai.data import MetaTensor
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet
from monai.transforms import (
    Compose, EnsureChannelFirstd, EnsureTyped, LoadImage, LoadImaged,
    NormalizeIntensityd, Orientationd, RandAdjustContrastd, RandAffined, RandCropByPosNegLabeld,
    RandGaussianNoised, RandScaleIntensityd, ResampleToMatch, ScaleIntensityRangePercentilesd, Spacingd,
    SpatialPadd,
)
from scipy.ndimage import label


def preprocess(spacing, keys=("image", "label")):
    keys = list(keys)
    modes = ["bilinear", "nearest"][: len(keys)]
    return [
        LoadImaged(keys),
        EnsureChannelFirstd(keys),
        Orientationd(keys, axcodes="RAS", labels=None),
        Spacingd(keys, pixdim=spacing, mode=modes),
        ScaleIntensityRangePercentilesd("image", lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
        NormalizeIntensityd("image"),
        EnsureTyped(keys),
    ]


def train_transforms(profile):
    patch = profile["patch"]
    return Compose([
        *preprocess(profile["spacing"]),
        SpatialPadd(["image", "label"], patch),
        RandCropByPosNegLabeld(["image", "label"], label_key="label", spatial_size=patch, pos=2, neg=1,
                               num_samples=profile["patches_per_scan"]),
        RandAffined(["image", "label"], prob=0.6, rotate_range=(0.15, 0.15, 0.25), scale_range=(0.12, 0.12, 0.12),
                    mode=("bilinear", "nearest"), padding_mode="border"),
        RandScaleIntensityd("image", factors=0.2, prob=0.5),
        RandAdjustContrastd("image", gamma=(0.75, 1.4), prob=0.3),
        RandGaussianNoised("image", std=0.05, prob=0.2),
    ])


def build_unet(channels) -> UNet:
    return UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=tuple(channels),
                strides=(2,) * (len(channels) - 1), num_res_units=2, norm="INSTANCE", dropout=0.1)


def largest_region(mask: np.ndarray) -> np.ndarray:
    """Keep only the biggest connected blob. Voxels touching at a corner count as connected.

    Done with SciPy because MONAI's own version needs scikit-image, an extra package.
    """
    regions, count = label(mask, structure=np.ones((3,) * mask.ndim))
    if count < 2:
        return mask
    return regions == np.bincount(regions.ravel())[1:].argmax() + 1


def choose_profile(cfg: dict, name: str | None = None) -> tuple[str, dict]:
    name = name or cfg["train"]["profile"]
    if name == "auto":
        name = "gpu" if torch.cuda.is_available() else "cpu"
    return name, cfg["profile"][name]


class AtriumSegmenter:
    """A trained U-Net plus everything needed to map its answer back onto the original scan."""

    def __init__(self, folder: Path):
        if not (folder / "model.pt").exists():
            raise FileNotFoundError(f"No trained MRI model in {folder}. Train one with: python -m heartsense.mri.train")
        self.info = json.loads((folder / "config.json").read_text())
        self.profile = self.info["profile"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_unet(self.profile["channels"]).to(self.device)
        self.model.load_state_dict(torch.load(folder / "model.pt", map_location=self.device, weights_only=True))
        self.model.eval()
        self.pre = Compose(preprocess(self.profile["spacing"], keys=("image",)))
        self.last_check: dict = {}
        self.load = LoadImage(ensure_channel_first=True)
        self.to_original = ResampleToMatch(mode="bilinear", padding_mode="zeros")

    @torch.no_grad()
    def predict(self, image: str | Path) -> np.ndarray:
        """Probability of left atrium per voxel, on the original scan's grid.

        Voxels outside the largest connected region above 0.5 are set to zero.
        """
        small = self.pre({"image": str(image)})["image"]  # resampled to the training spacing
        logits = sliding_window_inference(small.as_tensor()[None].to(self.device), self.profile["patch"], 2,
                                          self.model, overlap=0.4, mode="gaussian")
        prob = MetaTensor(torch.softmax(logits, dim=1)[0, 1:2].cpu(), affine=small.affine)
        # Both grids know where they sit in the scanner, so this lines them up in millimetres.
        prob = self.to_original(prob, self.load(str(image))).as_tensor()
        prob = prob.squeeze(0).numpy().astype(np.float32)
        keep = largest_region(prob > 0.5)
        found = int((prob > 0.5).sum())
        # How sure the model was: share of the outline in the doubtful 0.2-0.8 band, and how
        # much of what it marked formed one connected region.
        self.last_check = {"doubtful": float(((prob > 0.2) & (prob < 0.8)).sum() / max(found, 1)),
                           "connected": float(keep.sum() / max(found, 1)) if found else 0.0}
        return prob * keep
