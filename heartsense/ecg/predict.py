"""Run a trained model on a recording and describe every beat."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import softmax

from .labels import CLASSES
from .model import load_model, predict_logits
from .preprocess import FS, bandpass, context_windows, cut_beats, rhythm_features
from .rpeaks import detect_r_peaks
from .upload import Recording, UploadError


class BeatClassifier:
    def __init__(self, folder: Path, unsure_below: float = 0.6):
        self.model, self.info = load_model(folder)
        self.unsure_below = unsure_below

    def probabilities(self, beats: np.ndarray, rhythm: np.ndarray | None = None) -> np.ndarray:
        return softmax(predict_logits(self.model, beats, rhythm), axis=1)

    def inputs(self, rec: Recording):
        """(display signal, cut-out beats, model input, timing or None, R-peak positions)."""
        rhythm = None
        if rec.kind == "beats":
            beats = rec.beats
            used = np.maximum((beats != 0).cumsum(1).argmax(1) + 1, 40)
            signal = np.concatenate([b[:n] for b, n in zip(beats, used)])
            return signal, beats, beats, None, np.concatenate([[0], np.cumsum(used)[:-1]])
        signal = rec.signal
        x = bandpass(signal, FS, 0.5, 40) if self.info["preprocessing"]["bandpass"] else signal
        found = detect_r_peaks(signal)
        beats, kept = cut_beats(x, found)
        r_peaks, rhythm = found[kept], rhythm_features(found)[kept]
        seen = beats
        if self.info["preprocessing"].get("context") and len(kept):
            pad = FS  # repeat the edge values so the first and last beats get a full window
            seen = context_windows(np.pad(x, pad, mode="edge"), found + pad)[0][kept]
        if len(beats) < 3:
            raise UploadError("We couldn't find clear heartbeats in this recording. Check that the column "
                              "holds ECG values and that the sampling rate is right.")
        rate = 60 * FS / np.median(np.diff(r_peaks))
        if not 20 <= rate <= 300:
            raise UploadError(f"The beats come out at {rate:.0f} per minute, which isn't believable. "
                              "The sampling rate is probably wrong. Check it and try again.")
        if not self.info["model"].get("rhythm"):
            rhythm = None
        return signal, beats, seen, rhythm, r_peaks

    def explain(self, rec: Recording, i: int) -> dict:
        from .explain import explain_beat

        _, beats, seen, rhythm, _ = self.inputs(rec)
        if not 0 <= i < len(beats):
            raise UploadError("That beat doesn't exist.")
        x = seen[i] if seen.ndim == 3 else seen[i][None]
        return explain_beat(self.model, x, None if rhythm is None else rhythm[i])

    def analyse(self, rec: Recording) -> dict:
        """Return the display signal, one entry per beat, and a summary."""
        signal, beats, seen, rhythm, r_peaks = self.inputs(rec)
        prob = self.probabilities(seen, rhythm)
        order = prob.argmax(1)
        out = []
        for i, (r, p, k) in enumerate(zip(r_peaks, prob, order)):
            out.append({
                "i": i, "r": int(r), "t": round(int(r) / FS, 3), "cls": CLASSES[k],
                "p": [round(float(v), 4) for v in p],
                "flagged": bool(k != 0), "unsure": bool(p[k] < self.unsure_below),
                "wave": [round(float(v), 3) for v in beats[i]],
            })
        counts = np.bincount(order, minlength=5)
        summary = {
            "beats": len(out), "flagged": int((order != 0).sum()),
            "unsure": sum(b["unsure"] for b in out),
            "counts": {c: int(n) for c, n in zip(CLASSES, counts)},
            "seconds": round(len(signal) / FS, 1),
            "rate": None if rec.kind == "beats" else int(round(60 * FS / np.median(np.diff(r_peaks)))),
        }
        if rec.labels is not None:
            for b, y in zip(out, rec.labels):
                b["expert"] = CLASSES[int(y)]
        return {"kind": rec.kind, "fs": FS, "signal": [round(float(v), 3) for v in signal],
                "beats": out, "summary": summary, "notes": rec.notes}
