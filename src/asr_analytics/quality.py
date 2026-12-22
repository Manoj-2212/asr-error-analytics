"""Signal-level audio quality measurements.

The SNR is an *estimate*: without a clean copy nobody can measure it exactly. Frames are ranked
by energy; the quietest 10% give the noise power, and frames well above it give speech plus noise.
It needs pauses in the recording. The noise experiment checks it against known SNR values.
"""
from __future__ import annotations

import numpy as np

FRAME_SECONDS = 0.025
HOP_SECONDS = 0.010
_FLOOR = 1e-12

QUALITY_COLUMNS = {
    "duration_s": "Duration (s)",
    "rms_dbfs": "Loudness (dBFS)",
    "peak_dbfs": "Peak (dBFS)",
    "crest_db": "Crest factor (dB)",
    "clipping_pct": "Clipped samples (%)",
    "silence_pct": "Silence (%)",
    "snr_db": "Estimated SNR (dB)",
    "bandwidth_hz": "Bandwidth, 99% energy (Hz)",
}


def _db(power) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, _FLOOR))


def frame_db(samples: np.ndarray, rate: int) -> np.ndarray:
    """Short-time power in dBFS, one value per 10 ms."""
    size, hop = max(1, int(FRAME_SECONDS * rate)), max(1, int(HOP_SECONDS * rate))
    if len(samples) < size:
        return _db(np.array([np.mean(samples ** 2)]))
    cumulative = np.concatenate([[0.0], np.cumsum(samples.astype(np.float64) ** 2)])
    starts = np.arange(0, len(samples) - size + 1, hop)
    return _db((cumulative[starts + size] - cumulative[starts]) / size)


def silence_threshold(levels: np.ndarray) -> float:
    """35 dB below the loud speech level (95th percentile).

    Relative on purpose: half of the FLEURS English recordings are near -60 dBFS, where a fixed
    threshold would call soft speech silence.
    """
    return float(np.percentile(levels, 95)) - 35.0


def active_mask(samples: np.ndarray, rate: int) -> np.ndarray:
    """Boolean per-sample mask of frames that are not silence."""
    levels = frame_db(samples, rate)
    hop = max(1, int(HOP_SECONDS * rate))
    mask = np.repeat(levels > silence_threshold(levels), hop)
    return np.pad(mask, (0, max(0, len(samples) - len(mask))), mode="edge")[:len(samples)]


def clipped_fraction(samples: np.ndarray) -> float:
    """Share of samples in runs of 3+ at the file's own peak, when that peak is near full scale.

    A single sample at the peak is normal; a flat top is what clipping looks like.
    """
    peak = float(np.abs(samples).max())
    if peak < 0.95:
        return 0.0
    flat = np.abs(samples) >= peak * 0.999
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flat.view(np.int8), [0]])))
    runs = edges[1::2] - edges[::2]
    return float(runs[runs >= 3].sum()) / len(samples)


def estimate_snr(levels: np.ndarray) -> float | None:
    """Estimated SNR in dB, or None when speech and background cannot be told apart."""
    if len(levels) < 50:
        return None
    noise = float(np.mean(10 ** (np.sort(levels)[: max(5, len(levels) // 10)] / 10)))
    if noise <= 1e-11:               # digital silence: there is no noise floor to measure
        return None
    speech_frames = levels[levels > 10 * np.log10(noise) + 3.0]
    if len(speech_frames) < 0.1 * len(levels):
        return None
    speech = float(np.mean(10 ** (speech_frames / 10))) - noise
    return float(10 * np.log10(speech / noise)) if speech > 0 else None


def analyze(samples: np.ndarray, rate: int) -> dict:
    """All quality measurements for one recording."""
    power = float(np.mean(samples.astype(np.float64) ** 2))
    peak = float(np.abs(samples).max())
    levels = frame_db(samples, rate)
    spectrum = np.abs(np.fft.rfft(samples)) ** 2
    cumulative = np.cumsum(spectrum)
    if cumulative[-1] > 0:
        bandwidth = float(np.searchsorted(cumulative, 0.99 * cumulative[-1]) * rate / len(samples))
    else:
        bandwidth = 0.0
    rms_db = float(_db(power))
    peak_db = float(20 * np.log10(max(peak, 1e-6)))
    return {
        "duration_s": len(samples) / rate,
        "sample_rate": rate,
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "crest_db": peak_db - rms_db,
        "clipping_pct": 100 * clipped_fraction(samples),
        "silence_pct": 100 * float(np.mean(levels <= silence_threshold(levels))),
        "snr_db": estimate_snr(levels),
        "bandwidth_hz": bandwidth,
    }
