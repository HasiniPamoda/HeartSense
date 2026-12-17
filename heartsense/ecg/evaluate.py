"""Evaluate a trained model on its held-out test beats.

    python -m heartsense.ecg.evaluate --model patientwise

Writes reports/ecg_<model>.json and a confusion matrix, training curve and
confidence-check figure to reports/figures.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from ..config import FIGURES, MODELS, REPORTS, ROOT, load_config, with_rhythm
from ..style import CORAL, MUTED, TEAL, use_style
from .data import RECORDS, find_mitbih, make_split, read_record
from .labels import CLASSES, NAMES
from .model import load_model, predict_logits
from .rpeaks import detect_r_peaks, match_peaks


def summarise(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = prob.argmax(1)
    report = classification_report(y, pred, labels=range(5), target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(5))
    ab_true, ab_pred = y != 0, pred != 0
    tp = int((ab_true & ab_pred).sum())
    fn, fp = int((ab_true & ~ab_pred).sum()), int((~ab_true & ab_pred).sum())
    tn = int((~ab_true & ~ab_pred).sum())

    conf, right = prob.max(1), pred == y
    bins = np.clip((conf * 10).astype(int), 0, 9)
    calibration = [{"confidence": float(conf[bins == b].mean()), "accuracy": float(right[bins == b].mean()),
                    "beats": int((bins == b).sum())} for b in range(10) if (bins == b).sum() >= 20]
    ece = sum(c["beats"] * abs(c["confidence"] - c["accuracy"]) for c in calibration) / len(y)
    return {
        "beats": len(y),
        "accuracy": accuracy_score(y, pred),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {c: {"precision": report[c]["precision"], "recall": report[c]["recall"],
                          "f1": report[c]["f1-score"], "support": int(report[c]["support"])} for c in CLASSES},
        "confusion": cm.tolist(),
        "flagging": {"true_positive": tp, "false_negative": fn, "false_positive": fp, "true_negative": tn,
                     "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
                     "precision": tp / max(tp + fp, 1)},
        "calibration": calibration,
        "expected_calibration_error": ece,
    }


PLAIN = {"patientwise_rhythm": "people the model never saw", "patientwise": "people the model never saw, shape only",
         "wide_mitbih": "new model, MIT-BIH test patients", "wide_incart": "new model, INCART (other country and devices)",
         "beatwise": "same people in training and test", "kaggle": "original Kaggle test file"}


def plot_confusion(cm, name, plt):
    import seaborn as sns
    from matplotlib.colors import LinearSegmentedColormap

    cm = np.array(cm)
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    text = np.array([[f"{s:.0%}\n{n:,}" for s, n in zip(a, b)] for a, b in zip(share, cm)])
    cmap = LinearSegmentedColormap.from_list("teal", ["#F6FAF9", "#8CC4C0", "#1B5F66"])
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    sns.heatmap(share, annot=text, fmt="", cmap=cmap, vmin=0, vmax=1, linewidths=2, linecolor="white",
                xticklabels=CLASSES, yticklabels=[f"{c}  {NAMES[c]}" for c in CLASSES],
                cbar_kws={"label": "Share of the true class"}, ax=ax)
    ax.set(title=f"Test beats: {PLAIN[name]}", xlabel="Model's answer", ylabel="Cardiologists' label")
    ax.tick_params(axis="y", rotation=0)
    fig.savefig(FIGURES / f"confusion_{name}.png")


def plot_training(name, plt):
    h = json.loads((MODELS / f"ecg_{name}" / "history.json").read_text())["epochs"]
    e = [r["epoch"] for r in h]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    a.plot(e, [r["train_loss"] for r in h], color=MUTED, label="Training")
    a.plot(e, [r["val_loss"] for r in h], color=TEAL, label="Validation")
    a.set(title="Weighted loss", xlabel="Epoch")
    a.legend()
    f1 = [r["val_macro_f1"] for r in h]
    k = int(np.argmax(f1))
    b.plot(e, f1, color=TEAL)
    b.plot(e[k], f1[k], "o", color=CORAL, ms=8)
    b.annotate(f"kept: epoch {e[k]}", (e[k], f1[k]), textcoords="offset points", xytext=(9, -3), ha="left")
    b.set(title="Validation macro-F1", xlabel="Epoch")
    fig.tight_layout()
    fig.savefig(FIGURES / f"training_{name}.png")


def plot_calibration(result, name, plt):
    c = result["calibration"]
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.plot([0.2, 1], [0.2, 1], color=MUTED, ls="--", lw=1.2, label="If confidence equalled accuracy")
    ax.plot([r["confidence"] for r in c], [r["accuracy"] for r in c], "o-", color=TEAL, ms=8, label="This model")
    ax.set(title="Is a confident answer a correct one?", xlabel="Model's stated confidence",
           ylabel="How often it was right", xlim=(0.2, 1.02), ylim=(0, 1.02))
    ax.legend(loc="upper left")
    fig.savefig(FIGURES / f"calibration_{name}.png")


def evaluate_detector(cfg) -> dict:
    """Compare the R-peak detector with the cardiologists' beat positions (150 ms window)."""
    folder = find_mitbih(ROOT / cfg["data"]["raw_dir"])
    total = np.zeros(3, int)
    worst = []
    for rec in RECORDS:
        x, peaks, _, _ = read_record(folder, rec, cfg["data"]["sampling_rate"], cfg["data"]["bandpass"])
        hit, miss, extra = match_peaks(detect_r_peaks(x), peaks, int(0.15 * 125))
        total += (hit, miss, extra)
        worst.append((miss + extra, rec))
    hit, miss, extra = map(int, total)
    return {"matched": hit, "missed": miss, "extra": extra, "sensitivity": hit / (hit + miss),
            "precision": hit / (hit + extra), "hardest_records": [r for _, r in sorted(worst, reverse=True)[:3]]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="patientwise",
                   choices=["patientwise", "patientwise_rhythm", "beatwise", "kaggle"])
    args = p.parse_args()
    cfg = load_config("ecg")
    if args.model.endswith("_rhythm"):
        cfg = with_rhythm(cfg)
    FIGURES.mkdir(parents=True, exist_ok=True)
    name = args.model
    model, _ = load_model(MODELS / f"ecg_{name}")
    test = make_split(name.removesuffix("_rhythm"), cfg)["test"]
    logits = predict_logits(model, test["x"], test.get("rhythm"))
    result = {"model": name, **summarise(test["y"], softmax(logits, axis=1))}
    if name == "patientwise_rhythm":
        result["r_peak_detector"] = evaluate_detector(cfg)

    (REPORTS / f"ecg_{name}.json").write_text(json.dumps(result, indent=2))
    plt = use_style()
    plot_confusion(result["confusion"], name, plt)
    plot_training(name, plt)
    plot_calibration(result, name, plt)

    print(f"{name}: {result['beats']:,} test beats, accuracy {result['accuracy']:.3f}, "
          f"macro-F1 {result['macro_f1']:.3f}")
    for c, r in result["per_class"].items():
        print(f"  {c}  precision {r['precision']:.3f}  recall {r['recall']:.3f}  F1 {r['f1']:.3f}  n={r['support']:,}")
    f = result["flagging"]
    print(f"  any abnormal beat: sensitivity {f['sensitivity']:.3f}, specificity {f['specificity']:.3f}, "
          f"precision {f['precision']:.3f}; calibration error {result['expected_calibration_error']:.3f}")
    if "r_peak_detector" in result:
        print("  beat finder:", result["r_peak_detector"])


if __name__ == "__main__":
    main()
