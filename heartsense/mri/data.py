"""Find, inspect and split the Task02_Heart scans.

    python -m heartsense.mri.data        # check the dataset before training
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

from ..config import ROOT, load_config

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar"


def find_dataset(raw_dir: Path) -> Path:
    """Return the Task02_Heart folder, unpacking the tar file if needed."""
    folder = raw_dir / "Task02_Heart"
    if not (folder / "dataset.json").exists():
        archive = raw_dir / "Task02_Heart.tar"
        if not archive.exists():
            raise FileNotFoundError(f"Task02_Heart not found. Download {URL} (about 435 MB) into {raw_dir}.")
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if not Path(m.name).name.startswith("._")]
            tar.extractall(raw_dir, members=members, filter="data")
    return folder


def split_files(cfg: dict) -> dict[str, list[dict]]:
    """train/val/test lists of {"image", "label", "id"}. Only labelled scans are used."""
    folder = find_dataset(ROOT / cfg["data"]["raw_dir"])
    parts: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for image in sorted((folder / "imagesTr").glob("la_*.nii.gz")):
        key = image.name.removesuffix(".nii.gz")
        part = next((p for p in ("val", "test") if key in cfg["data"][f"{p}_scans"]), "train")
        parts[part].append({"image": str(image), "label": str(folder / "labelsTr" / image.name), "id": key})
    return parts


def inspect(cfg: dict) -> None:
    import nibabel as nib
    import numpy as np

    folder = find_dataset(ROOT / cfg["data"]["raw_dir"])
    meta = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    print(f"{meta['name']}: {meta['modality']}, labels {meta['labels']}, licence {meta['licence']}")
    for part, files in split_files(cfg).items():
        print(f"{part}: {len(files)} scans")
        for f in files:
            image, label = nib.load(f["image"]), nib.load(f["label"])
            mask = np.asarray(label.dataobj)
            assert image.shape == label.shape, f"{f['id']}: image and label sizes differ"
            assert set(np.unique(mask)) <= {0, 1}, f"{f['id']}: unexpected label values"
            mm = image.header.get_zooms()
            print(f"  {f['id']}  {image.shape}  {mm[0]:.2f}x{mm[1]:.2f}x{mm[2]:.2f} mm  "
                  f"{''.join(nib.aff2axcodes(image.affine))}  atrium {mask.sum() * np.prod(mm) / 1000:.0f} ml "
                  f"({mask.mean():.2%} of the scan)")


if __name__ == "__main__":
    inspect(load_config("mri"))
