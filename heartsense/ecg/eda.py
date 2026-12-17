"""Exploratory figures for the heartbeat data, saved to reports/figures.

    python -m heartsense.ecg.eda
"""
from __future__ import annotations

import numpy as np

from ..config import FIGURES, load_config
from ..style import CLASS_COLOURS, MUTED, use_style
from .data import build_mitbih
from .labels import CLASSES, INDEX, NAMES

FS = 125
T = np.arange(187) / FS * 1000  # milliseconds after the R peak


def _title(c: str) -> str:
    return f"{c}: {NAMES[c]}"


def class_distribution(d, plt):
    n = np.bincount(d["y"], minlength=5)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.barh([_title(c) for c in CLASSES], n, color=[CLASS_COLOURS[c] for c in CLASSES], height=0.6)
    for b, v in zip(bars, n):
        ax.text(v + n.max() * 0.01, b.get_y() + b.get_height() / 2, f"{v:,} ({v/n.sum():.1%})", va="center")
    ax.invert_yaxis()
    ax.set(title="Five out of six beats are normal" if 0.80 < n[0] / n.sum() < 0.86 else "Beats per class",
           xlabel="Number of beats", xlim=(0, n.max() * 1.2))
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "class_distribution.png")


def twenty_beats(d, plt, c: str, rng):
    """20 beats of one class, each from a randomly chosen person where possible."""
    idx = np.flatnonzero(d["y"] == INDEX[c])
    people = rng.permutation(np.unique(d["record"][idx]))
    picks = [rng.choice(idx[d["record"][idx] == people[i % len(people)]]) for i in range(20)]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for k in picks:
        wave = d["x"][k]
        end = np.flatnonzero(wave)[-1] + 1  # leave out the zero padding after the beat
        ax.plot(T[:end], wave[:end], color=CLASS_COLOURS[c], alpha=0.45, lw=1.2)
    shown = len(np.unique(d["record"][picks]))
    ax.set(title=f"20 {NAMES[c].lower()} beats from {shown} recordings",
           xlabel="Time after the R peak (ms)", ylabel="Scaled voltage (0 to 1)")
    fig.savefig(FIGURES / f"twenty_{c}_beats.png")


def compare_classes(d, plt):
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9), sharey=True)
    for c, ax in zip(CLASSES, axes):
        x = d["x"][d["y"] == INDEX[c]]
        lo, mid, hi = np.percentile(x, [25, 50, 75], axis=0)
        ax.fill_between(T, lo, hi, color=CLASS_COLOURS[c], alpha=0.2, lw=0)
        ax.plot(T, mid, color=CLASS_COLOURS[c])
        ax.set_title(_title(c), fontsize=9.5)
        ax.set_xlabel("ms after R peak")
    axes[0].set_ylabel("Scaled voltage")
    fig.suptitle("Typical beat per class: median line, shaded middle half", x=0.01, ha="left", y=0.99,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "class_comparison.png")


def waveform_characteristics(d, plt):
    """Two simple shape measurements: beat spacing and QRS width after the R peak."""
    x = d["x"]
    length = (x != 0).cumsum(1).argmax(1) / FS * 1000 / 1.2  # recovers the local R-R interval
    early = np.where(x[:, :1] < 0.5, 1 - x[:, :60], x[:, :60])  # turn downward beats upright first
    below = early < 0.5
    k = np.where(below.any(1), below.argmax(1), 59).clip(1)
    a, b = early[np.arange(len(x)), k - 1], early[np.arange(len(x)), k]
    width = (k - 1 + np.clip((a - 0.5) / np.maximum(a - b, 1e-6), 0, 1)) / FS * 1000  # between samples
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, v, title, label in ((axes[0], length, "Local beat spacing", "Median R-R interval (ms)"),
                                (axes[1], width, "Time for the R wave to fall by half", "ms after the R peak")):
        box = ax.boxplot([v[d["y"] == i] for i in range(5)], orientation="horizontal", showfliers=False, widths=0.55,
                         patch_artist=True, medianprops=dict(color="white", lw=2),
                         whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        for patch, c in zip(box["boxes"], CLASSES):
            patch.set(facecolor=CLASS_COLOURS[c], edgecolor="none")
        ax.set_yticklabels([_title(c) for c in CLASSES])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set(title=title, xlabel=label)
    fig.tight_layout()
    fig.savefig(FIGURES / "waveform_characteristics.png")
    return {c: {"rr_ms": float(np.median(length[d["y"] == i])), "half_fall_ms": float(np.median(width[d["y"] == i]))}
            for i, c in enumerate(CLASSES)}


def main() -> None:
    cfg = load_config("ecg")
    plt = use_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    d = build_mitbih(cfg)
    rng = np.random.default_rng(cfg["train"]["seed"])
    class_distribution(d, plt)
    twenty_beats(d, plt, "N", rng)
    twenty_beats(d, plt, "V", rng)
    compare_classes(d, plt)
    for c, v in waveform_characteristics(d, plt).items():
        print(f"{c}: median R-R {v['rr_ms']:.0f} ms, half-fall {v['half_fall_ms']:.0f} ms")
    print(f"Figures saved in {FIGURES}")


if __name__ == "__main__":
    main()
