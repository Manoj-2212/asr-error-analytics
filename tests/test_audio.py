import io

import numpy as np
import pytest
import soundfile as sf

from asr_analytics.audio import (
    AudioError,
    listening_copy,
    load_audio,
    mix_at_snr,
    pink_noise,
    resample,
    split_chunks,
    write_flac,
)
from asr_analytics.quality import active_mask, analyze, clipped_fraction, estimate_snr, frame_db


def test_measurements_of_a_known_signal(tone):
    m = analyze(tone, 16000)
    assert m["duration_s"] == 4 and m["sample_rate"] == 16000
    assert m["peak_dbfs"] == pytest.approx(20 * np.log10(0.3), abs=0.05)
    assert m["rms_dbfs"] == pytest.approx(20 * np.log10(0.3 / 2), abs=0.05)      # half of the file is silent
    assert m["silence_pct"] == pytest.approx(50, abs=2)
    assert m["bandwidth_hz"] == pytest.approx(220, abs=5)
    assert m["clipping_pct"] == 0 and m["snr_db"] is None                         # digital silence has no noise floor


def test_silence_share_does_not_depend_on_volume(tone):
    quiet = tone + 1e-6 * np.random.default_rng(0).standard_normal(len(tone)).astype(np.float32)
    assert analyze(quiet * 0.003, 16000)["silence_pct"] == pytest.approx(analyze(quiet, 16000)["silence_pct"], abs=1)


@pytest.mark.parametrize("true_snr", [10, 20, 30])
def test_snr_estimate_on_known_noise(tone, true_snr):
    noise = np.random.default_rng(1).standard_normal(len(tone)).astype(np.float32)
    mixed = mix_at_snr(tone, noise, true_snr, active_mask(tone, 16000))
    assert estimate_snr(frame_db(mixed, 16000)) == pytest.approx(true_snr, abs=1.5)


def test_mix_sets_the_requested_ratio(tone):
    noise = pink_noise(len(tone), np.random.default_rng(2))
    active = active_mask(tone, 16000)
    added = mix_at_snr(tone, noise, 10, active) - tone
    assert 10 * np.log10(np.mean(tone[active] ** 2) / np.mean(added ** 2)) == pytest.approx(10, abs=0.1)
    with pytest.raises(AudioError):
        mix_at_snr(np.zeros(100, np.float32), noise[:100], 10)


def test_clipping_needs_flat_tops():
    t = np.arange(16000) / 16000
    wave = np.sin(2 * np.pi * 100 * t)
    assert clipped_fraction(0.5 * wave) == 0
    assert clipped_fraction(np.clip(2 * wave, -1, 1)) > 0.5


def test_pink_noise_slope():
    power = np.abs(np.fft.rfft(pink_noise(2 ** 17, np.random.default_rng(3)))) ** 2
    low, high = power[200:400].mean(), power[20000:40000].mean()
    assert 10 * np.log10(low / high) == pytest.approx(20, abs=1.5)                # 100x the frequency, 20 dB less power


def test_chunks_cover_everything_and_cut_in_pauses():
    rate = 1000
    loud, pause = np.full(9000, 0.5, np.float32), np.zeros(600, np.float32)
    audio = np.concatenate([loud, pause, loud, pause, loud])
    chunks = split_chunks(audio, rate, 10)
    assert np.array_equal(np.concatenate(chunks), audio) and all(len(c) <= 10 * rate for c in chunks)
    assert all(c[-1] == 0 for c in chunks[:-1])
    assert len(split_chunks(loud, rate, 10)) == 1


def test_load_stereo_resample_and_flac_roundtrip(tmp_path, tone):
    sf.write(tmp_path / "s.wav", np.column_stack([tone, tone]), 16000, subtype="FLOAT")
    mono, rate = load_audio(tmp_path / "s.wav")
    assert mono.ndim == 1 and np.allclose(mono, tone, atol=1e-6)
    assert len(resample(mono, rate, 8000)) == pytest.approx(len(mono) / 2, abs=2)
    for gain in (1.0, 0.01):
        write_flac(tmp_path / "s.flac", tone * gain, 16000)
        assert np.allclose(load_audio(tmp_path / "s.flac")[0], tone * gain, atol=2 ** -15 * max(gain, 0.004))


def test_bad_audio_has_a_readable_message(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"not audio")
    with pytest.raises(AudioError, match="x.wav"):
        load_audio(tmp_path / "x.wav")
    with pytest.raises(AudioError, match="clip.mp3"):
        load_audio(io.BytesIO(b"junk"), "clip.mp3")


def test_listening_copy_is_louder_and_leaves_the_original_alone(tone):
    quiet = tone * 0.001
    before = quiet.copy()
    louder, gain = listening_copy(quiet, 16000)
    assert gain > 40 and np.array_equal(quiet, before)
    assert -20 < 20 * np.log10(np.sqrt(np.mean(louder[16000:48000] ** 2))) < -12 and np.abs(louder).max() < 1
    spiky = quiet.copy()
    spiky[20000] = 0.5                                   # one click must neither clip nor keep speech quiet
    assert np.abs(listening_copy(spiky, 16000)[0]).max() < 1
    assert listening_copy(tone, 16000)[1] == 0.0         # already loud
    assert listening_copy(np.zeros(16000, dtype=np.float32), 16000)[1] == 0.0
