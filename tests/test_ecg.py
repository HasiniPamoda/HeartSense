"""Fast checks that need no dataset download: python -m pytest"""
import numpy as np
import pytest

from heartsense.ecg.preprocess import context_windows, cut_beats, normalise, resample, rhythm_features
from heartsense.ecg.rpeaks import detect_r_peaks, match_peaks
from heartsense.ecg.upload import UploadError, read_upload


def fake_ecg(seconds=20, fs=125, every=0.8, noise=0.02):
    """Simple bumps for P, QRS and T. Only used to test code, never shown in the app."""
    t = np.arange(int(seconds * fs)) / fs
    x, peaks = np.zeros_like(t), np.arange(0.5, seconds - 0.6, every)
    for p in peaks:
        for at, height, width in ((-0.16, 0.12, 0.025), (0, 1.0, 0.012), (0.04, -0.2, 0.012), (0.28, 0.3, 0.05)):
            x += height * np.exp(-((t - p - at) ** 2) / (2 * width**2))
    return x + np.random.default_rng(0).normal(0, noise, len(t)), np.round(peaks * fs).astype(int)


def as_csv(*columns, header=""):
    rows = [",".join(f"{v:.5f}" if np.isfinite(v) else "" for v in r) for r in zip(*columns)]
    return "\n".join(([header] if header else []) + rows).encode()


@pytest.mark.parametrize("sign", [1, -1])
def test_finds_beats_even_upside_down(sign):
    x, truth = fake_ecg()
    hit, missed, extra = match_peaks(detect_r_peaks(sign * x), truth, 10)
    assert (missed, extra) == (0, 0)


def test_flat_or_tiny_signal_has_no_beats():
    assert len(detect_r_peaks(np.zeros(2000))) == 0
    assert len(detect_r_peaks(np.ones(50))) == 0


def test_beats_are_scaled_and_padded():
    x, peaks = fake_ecg()
    beats, kept = cut_beats(x, peaks)
    assert beats.shape[1] == 187 and len(kept) == len(beats)
    assert beats.min() == 0 and beats.max() == 1
    assert (beats[:, 130:] == 0).all()  # 1.2 x 0.8 s = 120 samples, then padding


def test_flat_beat_does_not_divide_by_zero():
    assert (normalise(np.full(50, 3.0)) == 0).all()


def test_rhythm_marks_an_early_beat():
    r = np.arange(0, 2000, 100)
    assert np.allclose(rhythm_features(r), 0)
    r[10] -= 40
    f = rhythm_features(r)
    assert f[10, 0] < -0.3 and f[10, 1] > 0.3


def test_resample_keeps_duration_and_level():
    y = resample(np.full(3600, 2.0), 360, 125)
    assert len(y) == 1250 and np.allclose(y, 2.0)


@pytest.mark.parametrize("header", ["time_s,MLII_mV", "Time (s),ECG", "t,signal", "seconds,value"])
def test_time_column_gives_the_sampling_rate(header):
    x, _ = fake_ecg(fs=250)
    rec = read_upload(as_csv(np.arange(len(x)) / 250, x, header=header), None)
    assert rec.kind == "strip" and abs(len(rec.signal) / 125 - 20) < 0.1


def test_time_in_milliseconds():
    x, _ = fake_ecg(fs=200)
    rec = read_upload(as_csv(np.arange(len(x)) * 5.0, x, header="time_ms,ecg"), None)
    assert abs(len(rec.signal) / 125 - 20) < 0.1


def test_physionet_style_export_uses_lead_two():
    x, _ = fake_ecg()
    rec = read_upload(as_csv(np.arange(len(x)), x, -x, header="'sample #','MLII','V5'"), 125)
    assert np.corrcoef(rec.signal, x)[0, 1] > 0.99


def test_single_column_and_single_row():
    x, _ = fake_ecg()
    assert len(read_upload(as_csv(x), 125).signal) == len(x)
    assert len(read_upload(",".join(f"{v:.4f}" for v in x).encode(), 125).signal) == len(x)


def test_gaps_are_filled_and_reported():
    x, _ = fake_ecg()
    x[100:110] = np.nan
    rec = read_upload(as_csv(np.arange(len(x)) / 125, x, header="time,ecg"), None)
    assert np.isfinite(rec.signal).all() and "10 missing" in " ".join(rec.notes)


def test_kaggle_rows_with_labels():
    beats, _ = cut_beats(*fake_ecg())
    raw = "\n".join(",".join(map(str, [*b, 2])) for b in beats).encode()
    rec = read_upload(raw, None)
    assert rec.kind == "beats" and rec.beats.shape == (len(beats), 187) and set(rec.labels) == {2}


@pytest.mark.parametrize("raw, fs, words", [
    (b"", None, "empty"),
    (b"PK\x03\x04rest", None, "isn't a CSV"),
    (b"name,city\nann,paris\nbob,rome\n", None, "columns of numbers"),
    (as_csv(np.zeros(5000) + 1), 125, "the same"),
    (as_csv(np.arange(100.0)), 125, "seconds long"),
    (as_csv(np.random.default_rng(1).normal(size=5000)), None, "samples per second"),
    (as_csv(np.random.default_rng(1).normal(size=5000)), 5, "between 50"),
])
def test_bad_files_get_a_clear_message(raw, fs, words):
    with pytest.raises(UploadError, match=words):
        read_upload(raw, fs)


def test_usual_beat_is_the_persons_own_median_beat():
    x, peaks = fake_ecg(seconds=60)
    odd = len(peaks) // 2
    at = peaks[odd]
    x[at - 3 : at + 30] += 0.8  # one beat unlike the others
    w, kept = context_windows(x, peaks)
    assert w.shape[1:] == (2, 187)
    k = list(kept).index(odd)
    gap = np.abs(w[:, 0] - w[:, 1]).mean(1)
    assert gap.argmax() == k and gap[k] > 3 * np.median(gap)


def test_turning_up_the_gain_changes_nothing():
    x, peaks = fake_ecg()
    assert np.allclose(context_windows(x, peaks)[0], context_windows(x * 7 + 3, peaks)[0], atol=1e-4)
