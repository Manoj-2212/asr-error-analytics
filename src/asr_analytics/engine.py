"""Whisper inference through sherpa-onnx (ONNX Runtime on the CPU, no PyTorch or ffmpeg needed)."""
from __future__ import annotations

import hashlib
import shutil
import tarfile
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .audio import resample, split_chunks
from .config import get_logger, load_config, path

log = get_logger("engine")
BUSY = threading.Lock()        # held while downloading or transcribing: one model in memory at a time


class EngineError(RuntimeError):
    """Raised with a user-readable message when a model cannot be prepared or run."""


@dataclass
class Transcription:
    text: str
    seconds: float             # decoding wall-clock time, audio loading excluded
    duration: float

    @property
    def rtf(self) -> float:
        return self.seconds / self.duration


def model_spec(name: str) -> dict:
    models = load_config()["models"]
    if name not in models:
        raise EngineError(f"Unknown model '{name}'. Configured models: {', '.join(models)}")
    return models[name]


def _files(name: str) -> dict[str, Path]:
    spec = model_spec(name)
    size, suffix = spec["size"], ".int8.onnx" if spec["precision"] == "int8" else ".onnx"
    folder = path("models_dir") / f"sherpa-onnx-whisper-{size}"
    return {"encoder": folder / f"{size}-encoder{suffix}", "decoder": folder / f"{size}-decoder{suffix}",
            "tokens": folder / f"{size}-tokens.txt"}


def is_downloaded(name: str) -> bool:
    return all(p.exists() for p in _files(name).values())


def model_disk_mb(name: str) -> float | None:
    files = _files(name)
    return sum(p.stat().st_size for p in files.values()) / 1e6 if is_downloaded(name) else None


def download_model(name: str, progress: Callable[[float], None] | None = None) -> None:
    """Download, verify by SHA-256 and unpack a model. Nothing is left behind if it fails."""
    if is_downloaded(name):
        return
    spec, target = model_spec(name), path("models_dir")
    target.mkdir(parents=True, exist_ok=True)
    url = load_config()["model_url"].format(size=spec["size"])
    log.info("Downloading %s", url)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        archive, digest = Path(tmp) / "model.tar.bz2", hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(archive, "wb") as out:
                total, done = int(response.headers.get("Content-Length") or 0), 0
                while block := response.read(1 << 20):
                    out.write(block)
                    digest.update(block)
                    done += len(block)
                    if progress and total:
                        progress(done / total)
        except OSError as exc:
            raise EngineError(f"Could not download {name}: {exc}. Check the internet connection and retry.") from exc
        if digest.hexdigest() != spec["sha256"]:
            raise EngineError(f"The download of {name} is incomplete or was changed (checksum mismatch). Please retry.")
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        folder = f"sherpa-onnx-whisper-{spec['size']}"
        shutil.rmtree(target / folder, ignore_errors=True)
        shutil.move(str(Path(tmp) / folder), str(target / folder))
    if not is_downloaded(name):
        raise EngineError(f"The archive for {name} does not contain the expected files.")


class WhisperEngine:
    """One loaded model and language. The language is always forced, never auto-detected, so a
    language-identification mistake cannot be confused with a transcription mistake."""

    def __init__(self, name: str, language: str, num_threads: int | None = None):
        import sherpa_onnx

        if not is_downloaded(name):
            raise EngineError(f"{name} is not downloaded. Run: python -m asr_analytics.cli download-model {name}")
        cfg = load_config()
        self.name, self.language = name, language
        self.num_threads = num_threads or cfg["inference"]["num_threads"]
        self.rate = cfg["audio"]["sample_rate"]
        self.max_chunk = cfg["audio"]["max_chunk_seconds"]
        self.limits = {k: str(cfg["inference"][k]) for k in ("max_tokens_per_second", "max_context_tokens")}
        files = _files(name)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(files["encoder"]), decoder=str(files["decoder"]), tokens=str(files["tokens"]),
            language=language, task="transcribe", num_threads=self.num_threads, decoding_method="greedy_search")

    def config(self) -> dict:
        """Everything needed to reproduce a run."""
        import sherpa_onnx
        return {"model": self.name, **model_spec(self.name), "language": self.language, "task": "transcribe",
                "decoding": "greedy_search", "num_threads": self.num_threads, **self.limits,
                "max_chunk_seconds": self.max_chunk, "engine": f"sherpa-onnx {sherpa_onnx.__version__}"}

    def _decode(self, chunk: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        for key, value in self.limits.items():
            stream.set_option(key, value)
        stream.accept_waveform(self.rate, chunk)
        self._recognizer.decode_stream(stream)
        try:
            return stream.result.text
        except UnicodeDecodeError as exc:   # decoding stopped inside a multi-byte character
            return exc.object.decode("utf-8", errors="ignore")

    def transcribe(self, samples: np.ndarray, rate: int) -> Transcription:
        audio = resample(samples, rate, self.rate)
        start = time.perf_counter()
        text = " ".join(self._decode(c).strip() for c in split_chunks(audio, self.rate, self.max_chunk))
        return Transcription(text.strip(), time.perf_counter() - start, len(samples) / rate)
