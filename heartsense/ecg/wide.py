"""Train on two databases, choose settings on validation patients, test on a third.

    python -m heartsense.ecg.wide compare     # settings, validation patients only
    python -m heartsense.ecg.wide final       # five runs of the chosen setting, then the tests
    python -m heartsense.ecg.wide report      # summary, figures, and the app's model (run 42)

Training     MIT-BIH training recordings and 62 of the 78 supraventricular recordings
Validation   MIT-BIH validation recordings and the other 16 (every fifth)
Testing      MIT-BIH test recordings (as before), and all of INCART: other people, another
             country, other equipment. INCART is read only by ``final``.
"""
from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score, recall_score

from ..config import MODELS, REPORTS, ROOT, load_config
from .data import RECORDS, find_mitbih, read_record
from .labels import CLASSES
from .model import predict_logits, save_model
from .preprocess import context_windows, cut_beats, rhythm_features

FS = 125
SETTINGS = {  # name: (use SVDB, show the person's usual beat, class-weight power)
    "timing, one database": (False, False, 1.0),
    "timing, two databases": (True, False, 1.0),
    "usual beat, one database": (False, True, 1.0),
    "usual beat, two databases": (True, True, 1.0),
    "usual beat, two databases, softer weights": (True, True, 0.5),
}


def source_folder(name: str, cfg: dict) -> tuple[Path, list[str]]:
    raw = ROOT / cfg["data"]["raw_dir"]
    if name == "mitbih":
        return find_mitbih(raw), [str(r) for r in RECORDS]
    folder = raw / name
    records = sorted(p.stem for p in folder.glob("*.hea"))
    if not records:
        raise FileNotFoundError(f"No recordings in {folder}. The README lists where to download them.")
    return folder, records


def build(name: str, cfg: dict) -> dict[str, np.ndarray]:
    """Beats of one database in both input styles, with drift removed. Cached on disk."""
    cache = ROOT / cfg["data"]["processed_dir"] / f"wide_{name}.npz"
    if not cache.exists():
        folder, records = source_folder(name, cfg)
        rows = {k: [] for k in ("single", "context", "rhythm", "y", "record")}
        for rec in records:
            x, peaks, y, _ = read_record(folder, rec, FS, True)
            single, a = cut_beats(x, peaks)
            context, b = context_windows(x, peaks)
            both, ia, ib = np.intersect1d(a, b, return_indices=True)
            for k, v in (("single", single[ia]), ("context", context[ib].astype(np.float16)),
                         ("rhythm", rhythm_features(peaks)[both]), ("y", y[both]), ("record", np.full(len(both), rec))):
                rows[k].append(v)
        np.savez(cache, **{k: np.concatenate(v) for k, v in rows.items()})
    with np.load(cache) as z:
        return {k: z[k] for k in z.files}


def parts_for(cfg: dict, two: bool, context: bool) -> dict:
    s, key = cfg["split"], "context" if context else "single"
    mit, sv = build("mitbih", cfg), build("svdb", cfg)
    ids = np.unique(sv["record"])
    sv_val = np.isin(sv["record"], ids[::5])
    masks = {p: np.isin(mit["record"], [str(r) for r in s[f"{p}_records"]]) for p in ("train", "val", "test")}

    def join(pieces):
        return {"x": np.concatenate([d[key][m] for d, m in pieces]),
                "rhythm": np.concatenate([d["rhythm"][m] for d, m in pieces]),
                "y": np.concatenate([d["y"][m] for d, m in pieces])}

    return {"train": join([(mit, masks["train"])] + ([(sv, ~sv_val)] if two else [])),
            "val": join([(mit, masks["val"]), (sv, sv_val)]), "test": join([(mit, masks["test"])])}


def configure(name: str, seed: int) -> tuple[dict, bool, bool]:
    two, context, power = SETTINGS[name]
    cfg = copy.deepcopy(load_config("ecg"))
    cfg["train"].update(seed=seed, weight_power=power)
    cfg["data"]["bandpass"] = True
    return cfg, two, context


def try_setting(job: tuple[str, int]) -> dict:
    from .train import fit

    torch.set_num_threads(1)
    name, seed = job
    cfg, two, context = configure(name, seed)
    parts = parts_for(cfg, two, context)
    model, _ = fit(parts, cfg, True, verbose=False)
    v = parts["val"]
    pred = predict_logits(model, v["x"], v["rhythm"]).argmax(1)
    seen = np.unique(v["y"])
    row = {"setting": name, "seed": seed, "val_macro_f1": f1_score(v["y"], pred, labels=seen, average="macro"),
           "val_recall": dict(zip([CLASSES[i] for i in seen], recall_score(v["y"], pred, labels=seen, average=None).round(3).tolist()))}
    print(row, flush=True)
    return row


def final_run(job: tuple[str, int]) -> dict:
    from .evaluate import summarise
    from .train import fit

    torch.set_num_threads(1)
    name, seed = job
    cfg, two, context = configure(name, seed)
    parts = parts_for(cfg, two, context)
    model, history = fit(parts, cfg, True, verbose=False)
    folder = MODELS / "wide_runs" / f"seed_{seed}"
    save_model(model, folder, {"sampling_rate": FS, "beat_length": 187, "bandpass": True, "context": context})
    (folder / "history.json").write_text(json.dumps({"setting": name, "train": cfg["train"], "epochs": history}, indent=2))
    inc, t = build("incartdb", cfg), parts["test"]
    out = {"seed": seed}
    for label, x, r, y in (("mitbih", t["x"], t["rhythm"], t["y"]),
                           ("incart", inc["context" if context else "single"], inc["rhythm"], inc["y"])):
        out[label] = summarise(y, softmax(predict_logits(model, x, r), axis=1))
        print(seed, label, round(out[label]["accuracy"], 3), round(out[label]["macro_f1"], 3),
              {c: round(v["recall"], 2) for c, v in out[label]["per_class"].items()}, flush=True)
    return out


def from_confusion(cm: np.ndarray) -> dict:
    """All scores that follow from a table of true class (rows) against answer (columns)."""
    hit, real, said = np.diag(cm), cm.sum(1), cm.sum(0)
    recall, precision = hit / np.maximum(real, 1), hit / np.maximum(said, 1)
    f1 = 2 * recall * precision / np.maximum(recall + precision, 1e-12)
    flagged = cm[1:, 1:].sum()
    return {"beats": int(cm.sum()), "accuracy": float(hit.sum() / cm.sum()), "macro_f1": float(f1.mean()),
            "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                              "support": int(real[i])} for i, c in enumerate(CLASSES)},
            "confusion": cm.tolist(),
            "flagging": {"true_positive": int(flagged), "false_negative": int(cm[1:, 0].sum()),
                         "false_positive": int(cm[0, 1:].sum()), "true_negative": int(cm[0, 0]),
                         "sensitivity": float(flagged / cm[1:].sum()), "specificity": float(cm[0, 0] / real[0]),
                         "precision": float(flagged / cm[:, 1:].sum())}}


def report() -> None:
    """The app uses run 42: the project's fixed seed, decided before any result was seen."""
    import shutil

    from ..config import FIGURES
    from ..style import CLASS_COLOURS, MUTED, TEAL, use_style
    from .evaluate import plot_confusion

    saved = json.loads((REPORTS / "ecg_wide_runs.json").read_text())
    runs = saved["runs"]
    app_run = next(r for r in runs if r["seed"] == 42)
    tables = {k: np.array(app_run[k]["confusion"]) for k in ("mitbih", "incart")}
    out = {"model": "wide", "setting": saved["setting"], **from_confusion(sum(tables.values()))}
    out["tests"] = {k: from_confusion(t) for k, t in tables.items()}
    out["five_runs"] = {}
    for k in tables:
        rows = [r[k] for r in runs]
        cols = {m: [r[m] for r in rows] for m in ("accuracy", "macro_f1")}
        cols |= {m: [r["flagging"][m] for r in rows] for m in ("sensitivity", "specificity", "precision")}
        cols |= {f"recall_{c}": [r["per_class"][c]["recall"] for r in rows] for c in CLASSES}
        cols |= {f"precision_{c}": [r["per_class"][c]["precision"] for r in rows] for c in CLASSES}
        cols["calibration_error"] = [r["expected_calibration_error"] for r in rows]
        out["five_runs"][k] = {m: {"mean": float(np.mean(v)), "min": min(v), "max": max(v)} for m, v in cols.items()}
    (REPORTS / "ecg_wide.json").write_text(json.dumps(out, indent=2))
    shutil.copytree(MODELS / "wide_runs" / "seed_42", MODELS / "ecg_wide", dirs_exist_ok=True)

    plt = use_style()
    plot_confusion(tables["mitbih"], "wide_mitbih", plt)
    plot_confusion(tables["incart"], "wide_incart", plt)
    before = json.loads((REPORTS / "ecg_seeds.json").read_text())["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, kind, title in ((axes[0], "recall", "Beats found (recall)"), (axes[1], "precision", "Answers that were right (precision)")):
        for i, c in enumerate(CLASSES):
            series = [(before[f"{kind}_{c}"], -0.2, MUTED, "o", "First model, MIT-BIH"),
                      (out["five_runs"]["mitbih"][f"{kind}_{c}"], 0, TEAL, "o", "New model, MIT-BIH")]
            if c != "Q":  # INCART has only 6 Q beats
                series.append((out["five_runs"]["incart"][f"{kind}_{c}"], 0.2, TEAL, "D", "New model, INCART"))
            for v, dy, colour, marker, label in series:
                ax.plot([v["min"], v["max"]], [i + dy] * 2, color=colour, lw=2, alpha=0.5)
                ax.plot(v["mean"], i + dy, marker, color=colour, ms=7, mfc="white" if marker == "D" else colour,
                        mew=2, label=label if i == 0 else None)
        ax.set(title=title, xlim=(-0.02, 1.02))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(5), [c for c in CLASSES])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURES / "five_runs.png")
    for k, v in out["five_runs"].items():
        print(k, {m: f"{x['mean']:.3f} ({x['min']:.3f}-{x['max']:.3f})" for m, x in v.items()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["compare", "final", "report"])
    p.add_argument("--setting", default="usual beat, two databases, softer weights", choices=list(SETTINGS))
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.step == "report":
        return report()
    cfg = load_config("ecg")
    for name in ("mitbih", "svdb") + (("incartdb",) if a.step == "final" else ()):
        d = build(name, cfg)
        print(name, len(np.unique(d["record"])), "recordings", dict(zip(CLASSES, np.bincount(d["y"], minlength=5).tolist())), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        if a.step == "compare":
            rows = list(pool.map(try_setting, [(n, s) for n in SETTINGS for s in (1, 2)]))
            (REPORTS / "ecg_wide_settings.json").write_text(json.dumps(rows, indent=2))
        else:
            rows = list(pool.map(final_run, [(a.setting, s) for s in (42, 1, 2, 3, 4)]))
            (REPORTS / "ecg_wide_runs.json").write_text(json.dumps({"setting": a.setting, "runs": rows}, indent=2))
            report()


if __name__ == "__main__":
    main()
