"""Read ECG files that people upload. Every problem becomes a message they can act on."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .preprocess import BEAT_LENGTH, FS, fill_missing, resample

TIME_NAMES = re.compile(r"^(time|t|sec|secs|seconds|ms|msec|milliseconds|timestamp|elapsed)(?![a-z])", re.I)
INDEX_NAMES = re.compile(r"^(index|idx|sample.*|#|n|unnamed.*)$", re.I)
ECG_NAMES = re.compile(r"(mlii|lead.?ii\b|\bii\b|ecg|ekg|signal|value|voltage|mv)", re.I)


class UploadError(ValueError):
    """A problem with the file, worded for the person who uploaded it."""


@dataclass
class Recording:
    kind: str                          # "strip" (continuous) or "beats" (one beat per row)
    signal: np.ndarray | None = None   # continuous signal at 125 Hz
    beats: np.ndarray | None = None    # (n, 187) beats, already 0-1 and padded
    labels: np.ndarray | None = None   # class numbers when the file contains them
    notes: list[str] = field(default_factory=list)


def _read_table(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        raise UploadError("This file is empty. Please choose a CSV file that contains ECG values.")
    if raw[:2] == b"PK" or raw[:4] in (b"%PDF", b"\x89PNG", b"\xff\xd8\xff\xe0"):
        raise UploadError("This isn't a CSV file. If you have a spreadsheet, open it and choose "
                          "'Save as CSV' first. Pictures and PDFs of an ECG can't be read.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    first = next(line for line in text.splitlines() if line.strip())
    sep = next((s for s in (",", ";", "\t") if s in first), r"\s+" if " " in first.strip() else ",")
    cells = [c.strip().strip("'\"") for c in re.split(sep, first.strip())]

    def is_number(c):
        try:
            float(c)
            return True
        except ValueError:
            return c == ""

    has_header = not all(is_number(c) for c in cells)
    try:
        table = pd.read_csv(io.StringIO(text), sep=sep, header=0 if has_header else None, skipinitialspace=True,
                            quotechar="'" if first.lstrip().startswith("'") else '"')
    except Exception as exc:
        raise UploadError("We couldn't read the rows in this file. Check that every row has the same "
                          "number of columns, separated by commas.") from exc
    table.columns = [str(c).strip().strip("'\"") for c in table.columns]
    numbers = table.apply(pd.to_numeric, errors="coerce")
    numbers = numbers.loc[:, numbers.notna().mean() > 0.5]
    if numbers.empty:
        raise UploadError("We couldn't find any columns of numbers. The file should contain ECG voltages, "
                          "one value per row.")
    return numbers.dropna(how="all").reset_index(drop=True)


def _read_beats(table: pd.DataFrame) -> Recording:
    values = table.to_numpy(np.float64)
    labels = None
    if values.shape[1] == BEAT_LENGTH + 1:
        last = values[:, -1]
        if np.isin(last, range(5)).all():
            labels = last.astype(int)
        values = values[:, :-1]
    if values.shape[1] != BEAT_LENGTH:
        raise UploadError(f"This looks like a file with one heartbeat per row, but the rows have "
                          f"{values.shape[1]} values. HeartSense expects 187, as in the Kaggle heartbeat dataset.")
    if len(values) > 2000:
        raise UploadError(f"This file has {len(values):,} heartbeats. Please keep it to 2,000 rows or fewer.")
    values = np.nan_to_num(values)
    lo, hi = values.min(1, keepdims=True), values.max(1, keepdims=True)
    if (lo < -0.01).any() or (hi > 1.01).any():
        values = np.divide(values - lo, hi - lo, out=np.zeros_like(values), where=hi > lo)
    return Recording("beats", beats=values.astype(np.float32), labels=labels,
                     notes=["One heartbeat per row, as in the Kaggle heartbeat dataset. The beats are shown side "
                            "by side; they may not have followed each other in real life."])


def read_upload(raw: bytes, sampling_rate: float | None, max_minutes: float = 30) -> Recording:
    """Turn an uploaded CSV into a :class:`Recording`.

    ``sampling_rate`` is what the person typed in. A time column, if there is one, wins.
    """
    table = _read_table(raw)
    if table.shape[1] >= 100 and len(table) == 1 and table.shape[1] not in (BEAT_LENGTH, BEAT_LENGTH + 1):
        table = table.T.reset_index(drop=True).set_axis(["signal"], axis=1)  # one long row
    if table.shape[1] >= 100:
        return _read_beats(table)

    notes: list[str] = []
    fs = sampling_rate
    time_col = next((c for c in table.columns if TIME_NAMES.match(c)), None)
    if time_col is not None and table.shape[1] > 1:
        step = float(np.nanmedian(np.diff(table[time_col])))
        if step > 0:
            in_ms = step >= 1 or "ms" in time_col.lower() or "milli" in time_col.lower()
            rate = 1000 / step if in_ms else 1 / step
            if 50 <= rate <= 5000:
                fs = rate
                notes.append(f"The time column shows {rate:.0f} samples per second, so we used that.")
    rest = [c for c in table.columns if c != time_col and not INDEX_NAMES.match(c)]
    if not rest:
        raise UploadError("We found a time column but no ECG values next to it.")
    column = next((c for c in rest if ECG_NAMES.search(c)), None)
    if column is None:  # no helpful name: skip a plain 0, 1, 2, ... counter
        steps = {c: np.diff(table[c].to_numpy(float)) for c in rest}
        rest = [c for c in rest if len(rest) == 1 or not np.allclose(steps[c], steps[c][:1])] or rest
        column = rest[0]
    if len(rest) > 1:
        notes.append(f"The file has several signal columns. We used '{column}'.")

    if fs is None:
        raise UploadError("How many samples per second does this recording have? Enter the sampling rate and "
                          "try again. It's usually in the device settings or the file description.")
    if not 50 <= fs <= 5000:
        raise UploadError("The sampling rate should be between 50 and 5,000 samples per second.")

    x = table[column].to_numpy(float)
    missing = float(np.mean(~np.isfinite(x)))
    if missing > 0.2:
        raise UploadError(f"{missing:.0%} of the values are missing, which is too many for a fair reading.")
    if missing:
        notes.append(f"{int((~np.isfinite(x)).sum())} missing values were filled in from their neighbours.")
    x = fill_missing(x)
    seconds = len(x) / fs
    if seconds < 5:
        raise UploadError(f"This recording is only {seconds:.1f} seconds long at {fs:.0f} samples per second. "
                          "Please use at least 5 seconds, and check that the sampling rate is right.")
    if seconds > max_minutes * 60:
        raise UploadError(f"This recording is {seconds/60:.0f} minutes long. Please use {max_minutes:.0f} "
                          "minutes or less at a time.")
    if np.ptp(x) < 1e-9:
        raise UploadError("Every value in this recording is the same, so there are no heartbeats to look at.")
    return Recording("strip", signal=resample(x, fs, FS), notes=notes)
