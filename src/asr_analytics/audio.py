"""Audio loading, resampling, chunking and noise mixing."""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf
import soxr

SUPPORTED_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg")


class AudioError(ValueError):
    """Raised with a user-readable message when a file cannot be used."""


def load_audio(source: str | Path | BinaryIO, name: str | None = None) -> tuple[np.ndarray, int]:
    """Read a file or an in-memory upload as mono float32 at its original sampling rate."""
    label = name or Path(str(source)).name
    try:
        data, rate = sf.read(source if hasattr(source, "read") else str(source), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, OSError) as exc:
        raise AudioError(f"'{label}' could not be read as audio: {exc}") from exc
    if data.shape[0] == 0:
        raise AudioError(f"'{label}' contains no audio samples.")
    mono = data.mean(axis=1)
    if not np.isfinite(mono).all():
        raise AudioError(f"'{label}' contains invalid sample values.")
    return mono, rate


def resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    return samples if rate == target else soxr.resample(samples, rate, target).astype(np.float32)


def write_flac(path: Path, samples: np.ndarray, rate: int) -> None:
    """Store losslessly at 16 bit, or 24 bit for quiet files where 16-bit rounding would be audible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subtype = "PCM_24" if float(np.abs(samples).max()) < 0.1 else "PCM_16"
    sf.write(str(path), np.clip(samples, -1.0, 1.0), rate, format="FLAC", subtype=subtype)


def split_chunks(samples: np.ndarray, rate: int, max_seconds: float) -> list[np.ndarray]:
    """Cut long audio into pieces Whisper can accept, each cut at the quietest 0.2 s frame
    in the last third of the window so that words are rarely broken."""
    limit, frame = int(max_seconds * rate), max(1, int(0.2 * rate))
    chunks, start = [], 0
    while len(samples) - start > limit:
        lo = start + int(limit * 2 / 3)
        window = samples[lo:start + limit]
        n = len(window) // frame
        energy = (window[:n * frame].reshape(n, frame) ** 2).mean(axis=1)
        cut = lo + int(energy.argmin()) * frame + frame // 2
        chunks.append(samples[start:cut])
        start = cut
    chunks.append(samples[start:])
    return chunks


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Noise with equal energy per octave (1/f power), closer to room noise than white noise."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1] if n > 1 else 1.0
    return np.fft.irfft(spectrum / np.sqrt(freqs), n).astype(np.float32)


def babble_noise(n: int, voices: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Overlay real recordings (looped from a random offset, equal loudness) into background talk."""
    mix = np.zeros(n, dtype=np.float32)
    for voice in voices:
        offset = int(rng.integers(len(voice)))
        looped = np.resize(np.roll(voice, -offset), n)
        mix += looped / (np.sqrt(np.mean(looped ** 2)) + 1e-9)
    return mix


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, active: np.ndarray | None = None) -> np.ndarray:
    """Add noise so that speech power over noise power equals snr_db.

    Speech power is measured over `active` samples when given, so pauses do not make
    the noise quieter than its label says. The sum is scaled down only if it would clip.
    """
    reference = speech[active] if active is not None and active.any() else speech
    speech_power = float(np.mean(reference ** 2))
    noise_power = float(np.mean(noise ** 2))
    if speech_power == 0 or noise_power == 0:
        raise AudioError("Cannot set a signal-to-noise ratio for silent audio.")
    mixed = speech + noise * np.sqrt(speech_power / (noise_power * 10 ** (snr_db / 10)))
    peak = float(np.abs(mixed).max())
    return (mixed * (0.99 / peak) if peak > 0.99 else mixed).astype(np.float32)


def listening_copy(samples: np.ndarray, rate: int, target_dbfs: float = -16.0) -> tuple[np.ndarray, float]:
    """Return a louder copy for playback, and the gain in dB. Nothing that is measured or transcribed uses it.

    Loudness is taken from the loudest 40% of 50 ms frames, so pauses do not count as quiet speech.
    Peaks above 0.7 are rounded off instead of clipped. Loud recordings are left as they are.
    """
    centred = samples - samples.mean()
    frame = max(1, int(0.05 * rate))
    n = len(centred) // frame
    if n == 0:
        return samples, 0.0
    power = np.sort((centred[:n * frame].reshape(n, frame) ** 2).mean(axis=1))[-max(1, int(0.4 * n)):].mean()
    gain_db = min(target_dbfs - 10 * np.log10(power), 70.0) if power > 0 else 0.0
    if gain_db <= 1.0:
        return samples, 0.0
    loud = centred * 10 ** (gain_db / 20)
    size, knee = np.abs(loud), 0.7
    limited = np.where(size > knee, np.sign(loud) * (knee + 0.28 * np.tanh((size - knee) / 0.28)), loud)
    return limited.astype(np.float32), float(gain_db)
