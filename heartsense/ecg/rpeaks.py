"""R-peak detection in the style of Pan and Tompkins (1985).

Used when no expert annotations exist, which is the case for every uploaded file.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from .preprocess import bandpass


def detect_r_peaks(x: np.ndarray, fs: int = 125) -> np.ndarray:
    """Return sample positions of R peaks in a continuous ECG."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2 * fs or np.ptp(x) < 1e-9:
        return np.zeros(0, int)

    qrs = bandpass(x, fs, 5, 18)
    energy = uniform_filter1d(np.gradient(qrs) ** 2, int(0.12 * fs))

    # Local threshold: a fraction of the typical beat energy over the surrounding ~8 s,
    # so quiet stretches and a single huge beat do not upset each other.
    beat_max = maximum_filter1d(energy, int(1.2 * fs))
    typical = uniform_filter1d(np.sqrt(beat_max), int(8 * fs), mode="nearest") ** 2
    floor = 0.02 * np.median(beat_max)
    threshold = np.maximum(0.18 * typical, floor)
    candidates, _ = find_peaks(energy, height=threshold, distance=int(0.24 * fs))

    # Move each candidate onto the actual peak of the QRS complex.
    half = int(0.09 * fs)
    peaks = []
    for c in candidates:
        a, b = max(0, c - half), min(len(x), c + half + 1)
        seg = x[a:b] - np.median(x[max(0, c - fs) : c + fs])
        up, down = int(np.argmax(seg)), int(np.argmin(seg))
        # Prefer the upward peak unless the complex is clearly inverted.
        peaks.append(a + (up if seg[up] >= 0.5 * -seg[down] else down))
    peaks = np.unique(peaks)
    if len(peaks) < 2:
        return peaks.astype(int)
    keep = [peaks[0]]
    for p in peaks[1:]:
        if p - keep[-1] >= int(0.2 * fs):
            keep.append(p)
        elif abs(qrs[p]) > abs(qrs[keep[-1]]):
            keep[-1] = p
    return np.array(keep, int)


def match_peaks(found: np.ndarray, truth: np.ndarray, tolerance: int) -> tuple[int, int, int]:
    """Count (matched, missed, extra) peaks, pairing each annotation at most once."""
    found, truth = np.sort(found), np.sort(truth)
    i = j = hit = 0
    while i < len(found) and j < len(truth):
        d = found[i] - truth[j]
        if abs(d) <= tolerance:
            hit, i, j = hit + 1, i + 1, j + 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return hit, len(truth) - hit, len(found) - hit
