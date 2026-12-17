"""Load heartbeats from the raw MIT-BIH recordings or from the Kaggle CSV files.

    python -m heartsense.ecg.data            # build data/processed/mitbih_beats.npz
"""
from __future__ import annotations

import argparse
import warnings
import zipfile
from pathlib import Path

import numpy as np

from ..config import ROOT, load_config
from .labels import CLASSES, INDEX, SYMBOL_TO_CLASS
from .preprocess import bandpass, cut_beats, fill_missing, resample, rhythm_features

RECORDS = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115, 116,
           117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210,
           212, 213, 214, 215, 217, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, 234]

DOWNLOAD_HELP = (
    "MIT-BIH recordings not found. Download the zip from "
    "https://physionet.org/content/mitdb/get-zip/1.0.0/ and save it, still zipped, in data/raw."
)


def find_mitbih(raw_dir: Path) -> Path:
    """Return the folder holding 100.dat etc., unpacking the PhysioNet zip if needed."""
    hit = next(raw_dir.rglob("100.dat"), None)
    if hit is None:
        for archive in sorted(raw_dir.glob("*.zip")):
            with zipfile.ZipFile(archive) as z:
                names = z.namelist()
                if not any(n.endswith("/100.dat") or n == "100.dat" for n in names):
                    continue
                target = raw_dir / "mitdb"
                target.mkdir(exist_ok=True)
                for n in names:  # flat extraction of record files only
                    p = Path(n)
                    if p.suffix in {".dat", ".hea", ".atr"} and p.stem.isdigit() and "x_" not in n:
                        (target / p.name).write_bytes(z.read(n))
        hit = next(raw_dir.rglob("100.dat"), None)
    if hit is None:
        raise FileNotFoundError(DOWNLOAD_HELP)
    return hit.parent


def read_record(folder: Path, record: int, fs_out: int, use_bandpass: bool):
    """Return (signal at fs_out, R-peak samples, class indices, lead name)."""
    import wfdb

    path = str(folder / str(record))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # wfdb 6 renames these two calls
        sig, meta = wfdb.rdsamp(path)
        ann = wfdb.rdann(path, "atr")
    lead = meta["sig_name"].index("MLII") if "MLII" in meta["sig_name"] else 0
    fs_in = meta["fs"]
    x = resample(fill_missing(sig[:, lead]), fs_in, fs_out)
    if use_bandpass:
        x = bandpass(x, fs_out, 0.5, 40)

    keep = [i for i, s in enumerate(ann.symbol) if s in SYMBOL_TO_CLASS]
    peaks = np.round(np.asarray(ann.sample)[keep] * fs_out / fs_in).astype(int)
    y = np.array([INDEX[SYMBOL_TO_CLASS[ann.symbol[i]]] for i in keep])

    # Annotations sit near, not always on, the R peak. Nudge to the local extreme so that
    # training beats start where the app's own peak detector would start them.
    half = int(0.05 * fs_out)
    for i, p in enumerate(peaks):
        a, b = max(0, p - half), min(len(x), p + half + 1)
        if b <= a:
            continue
        seg = x[a:b] - np.median(x[max(0, p - fs_out) : p + fs_out])
        up, down = int(np.argmax(seg)), int(np.argmin(seg))
        peaks[i] = a + (up if seg[up] >= 0.5 * -seg[down] else down)
    return x, peaks, y, meta["sig_name"][lead]


def build_mitbih(cfg: dict, force: bool = False) -> dict[str, np.ndarray]:
    """Beats from all 48 recordings: arrays ``x`` (beats), ``rhythm``, ``y`` (class), ``record``."""
    d = cfg["data"]
    suffix = "_bp" if d["bandpass"] else ""
    cache = ROOT / d["processed_dir"] / f"mitbih_beats{suffix}.npz"
    if cache.exists() and not force:
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    folder = find_mitbih(ROOT / d["raw_dir"])
    xs, ts, ys, recs = [], [], [], []
    for rec in RECORDS:
        x, peaks, y, _ = read_record(folder, rec, d["sampling_rate"], d["bandpass"])
        beats, kept = cut_beats(x, peaks, d["sampling_rate"], d["beat_length"])
        xs.append(beats)
        ts.append(rhythm_features(peaks, d["sampling_rate"])[kept])
        ys.append(y[kept])
        recs.append(np.full(len(kept), rec))
    out = {"x": np.concatenate(xs), "rhythm": np.concatenate(ts), "y": np.concatenate(ys),
           "record": np.concatenate(recs)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def load_kaggle(cfg: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read mitbih_train.csv and mitbih_test.csv (187 samples + label per row)."""
    import pandas as pd

    raw = ROOT / cfg["data"]["raw_dir"]
    out = {}
    for part in ("train", "test"):
        path = next(raw.rglob(f"mitbih_{part}.csv"), None)
        if path is None:
            raise FileNotFoundError(
                f"mitbih_{part}.csv not found in {raw}. Download it from "
                "https://www.kaggle.com/datasets/shayanfazeli/heartbeat"
            )
        table = pd.read_csv(path, header=None)
        if table.shape[1] != cfg["data"]["beat_length"] + 1:
            raise ValueError(f"{path.name} should have 188 columns, found {table.shape[1]}.")
        table = table.dropna(subset=[table.columns[-1]])
        x = table.iloc[:, :-1].interpolate(axis=1, limit_direction="both").to_numpy(np.float32)
        out[part] = (x, table.iloc[:, -1].to_numpy().astype(int))
    return out


def make_split(name: str, cfg: dict) -> dict[str, dict[str, np.ndarray]]:
    """Return train/val/test parts, each with ``x``, ``y`` and (if known) ``rhythm``.

    patientwise  no person appears in more than one part
    beatwise     random beats, so the same people appear everywhere (like Kaggle)
    kaggle       the original Kaggle CSV files, which carry no timing information
    """
    from sklearn.model_selection import train_test_split

    s, seed = cfg["split"], cfg["train"]["seed"]

    def take(d, idx):
        return {k: d[k][idx] for k in ("x", "y", "rhythm") if k in d}

    if name == "patientwise":
        d = build_mitbih(cfg)
        return {p: take(d, np.isin(d["record"], s[f"{p}_records"])) for p in ("train", "val", "test")}
    if name == "beatwise":
        d = build_mitbih(cfg)
        rest, test = train_test_split(np.arange(len(d["y"])), test_size=s["beatwise_test_fraction"],
                                      stratify=d["y"], random_state=seed)
        d, test = take(d, rest), take(d, test)
    elif name == "kaggle":
        k = load_kaggle(cfg)
        d, test = ({"x": k[p][0], "y": k[p][1]} for p in ("train", "test"))
    else:
        raise ValueError(f"Unknown split '{name}'. Use patientwise, beatwise or kaggle.")
    fit, val = train_test_split(np.arange(len(d["y"])), test_size=s["beatwise_val_fraction"],
                                stratify=d["y"], random_state=seed)
    return {"train": take(d, fit), "val": take(d, val), "test": test}


def main() -> None:
    argparse.ArgumentParser(description="Cut MIT-BIH recordings into labelled beats.").parse_args()
    cfg = load_config("ecg")
    d = build_mitbih(cfg, force=True)
    print(f"{len(d['y']):,} beats from {len(np.unique(d['record']))} recordings")
    for part in ("train", "val", "test"):
        m = np.isin(d["record"], cfg["split"][f"{part}_records"])
        counts = np.bincount(d["y"][m], minlength=5)
        print(f"  {part:5s} " + "  ".join(f"{c}={n:,}" for c, n in zip(CLASSES, counts)))


if __name__ == "__main__":
    main()
