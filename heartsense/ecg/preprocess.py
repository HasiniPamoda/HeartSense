"""Signal preprocessing shared by training and the app.

Beats follow the format of the Kaggle heartbeat dataset (Kachuee et al., 2018):
125 Hz, starting at the R peak, 1.2 x the local median R-R interval long, scaled to
0-1 and padded with zeros to 187 samples. Because training and the app both call
:func:`cut_beats`, the model always sees the same kind of input.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

FS = 125
BEAT_LENGTH = 187


def fill_missing(x: np.ndarray) -> np.ndarray:
    """Replace NaN/inf with values interpolated from their neighbours."""
    x = np.asarray(x, dtype=np.float64).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        raise ValueError("The signal contains no usable numbers.")
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def resample(x: np.ndarray, fs_in: float, fs_out: float = FS) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(x, dtype=np.float64)
    ratio = Fraction(fs_out / fs_in).limit_denominator(1000)
    offset = np.median(x)  # removing the offset avoids ringing at the edges
    return resample_poly(x - offset, ratio.numerator, ratio.denominator) + offset


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 2) -> np.ndarray:
    sos = butter(order, [low, min(high, 0.45 * fs)], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def normalise(beat: np.ndarray) -> np.ndarray:
    """Scale to 0-1. A perfectly flat beat becomes all zeros instead of dividing by zero."""
    lo, hi = float(np.min(beat)), float(np.max(beat))
    if hi - lo < 1e-9:
        return np.zeros_like(beat, dtype=np.float32)
    return ((beat - lo) / (hi - lo)).astype(np.float32)


def cut_beats(x: np.ndarray, r_peaks: np.ndarray, fs: int = FS, length: int = BEAT_LENGTH):
    """Cut one normalised, zero-padded beat per R peak.

    Returns ``(beats, kept)``; ``kept`` holds the positions in ``r_peaks`` that were
    usable. Beats running past the end of the recording are dropped.
    """
    r_peaks = np.asarray(r_peaks, dtype=int)
    beats, kept = [], []
    for i, r in enumerate(r_peaks):
        near = r_peaks[(r_peaks >= r - 5 * fs) & (r_peaks <= r + 5 * fs)]
        rr = np.median(np.diff(near)) if len(near) > 1 else 0.8 * fs
        n = int(np.clip(1.2 * rr, 0.3 * fs, length))
        if r < 0 or r + n > len(x):
            continue
        out = np.zeros(length, dtype=np.float32)
        out[:n] = normalise(x[r : r + n])
        beats.append(out)
        kept.append(i)
    if not beats:
        return np.zeros((0, length), np.float32), np.zeros(0, int)
    return np.stack(beats), np.array(kept, int)


def rhythm_features(r_peaks: np.ndarray, fs: int = FS) -> np.ndarray:
    """Four timing numbers per beat, each 0 when the rhythm is perfectly steady.

    1. gap before this beat compared with the local typical gap (negative = early beat)
    2. gap after this beat compared with the local typical gap (positive = pause)
    3. gap before this beat compared with the previous gap
    4. gap before this beat compared with the typical gap over several minutes, because a run
       of early beats drags the local typical gap (1) down with it
    """
    r = np.asarray(r_peaks, dtype=float)
    if len(r) < 3:
        return np.zeros((len(r), 4), np.float32)
    gaps = np.diff(r)
    before = np.concatenate([[gaps[0]], gaps])
    after = np.concatenate([gaps, [gaps[-1]]])
    previous = np.concatenate([[before[0]], before[:-1]])
    typical = np.array([np.median(gaps[max(0, i - 10) : i + 10]) for i in range(len(r))])
    usual = np.array([np.median(gaps[max(0, i - 150) : i + 150]) for i in range(len(r))])
    out = np.column_stack([before / typical, after / typical, before / np.maximum(previous, 1), before / usual])
    return (np.clip(out, 0, 3) - 1).astype(np.float32)


def context_windows(x: np.ndarray, r_peaks: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """Each beat next to the same person's usual beat, as two channels of 187 samples.

    Channel 1 runs from 0.5 s before the R peak to 1 s after it, so the P wave is included.
    Channel 2 is the median of about 100 neighbouring beats over the same window. Both are
    scaled by this recording's typical beat height, so relative size is kept.
    """
    r = np.asarray(r_peaks, dtype=int)
    before = fs // 2
    kept = np.flatnonzero((r >= before) & (r + BEAT_LENGTH - before <= len(x)))
    if len(kept) == 0:
        return np.zeros((0, 2, BEAT_LENGTH), np.float32), kept
    w = np.stack([x[p - before : p - before + BEAT_LENGTH] for p in r[kept]])
    w = w - np.median(w, axis=1, keepdims=True)
    core = w[:, before - 12 : before + 13]
    height = max(float(np.median(core.max(1) - core.min(1))), 1e-6)
    w = np.clip(w / height, -5, 5).astype(np.float32)
    usual = np.empty_like(w)
    for a in range(0, len(w), 25):  # one reference per 25 beats, from 50 beats either side
        usual[a : a + 25] = np.median(w[max(0, a - 50) : a + 75], axis=0)
    return np.stack([w, usual], axis=1), kept


def to_model_input(beats: np.ndarray) -> np.ndarray:
    """(beats, samples) -> (beats, channels, samples), the shape a 1D CNN expects."""
    beats = np.asarray(beats, dtype=np.float32)
    return beats if beats.ndim == 3 else beats[:, None, :]
