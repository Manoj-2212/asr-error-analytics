"""Batch transcription, evaluation, noise experiment and speed benchmark. Every step can be resumed."""
from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .audio import AudioError, babble_noise, load_audio, mix_at_snr, pink_noise, write_flac
from .config import get_logger, load_config, path
from .datasets import FLEURS, relative, resolve
from .engine import EngineError, WhisperEngine
from .errors import classify, is_runaway
from .metrics import evaluate_pair
from .quality import active_mask, analyze
from .store import connect, insert_rows, query, save_transcription

log = get_logger("pipeline")
Progress = Callable[[int, int, str], None]


def pending(model: str, dataset: str, language: str | None = None, condition: str | None = None) -> pd.DataFrame:
    """Recordings with audio that this model has not transcribed yet."""
    sql = """SELECT recording_id, language, audio_path FROM recordings r WHERE dataset = ? AND audio_path IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM transcriptions t WHERE t.recording_id = r.recording_id AND t.model = ?)"""
    params = [dataset, model]
    for column, value in (("language", language), ("condition", condition)):
        if value:
            sql += f" AND {column} = ?"
            params.append(value)
    return query(sql + " ORDER BY language, recording_id", params)


def transcribe_pending(model: str, dataset: str, language: str | None = None, condition: str | None = None,
                       progress: Progress | None = None, num_threads: int | None = None) -> tuple[int, list[str]]:
    """Transcribe what is missing and save after every file, so stopping never loses finished work."""
    todo, done, failures = pending(model, dataset, language, condition), 0, []
    for lang, group in todo.groupby("language"):
        engine = WhisperEngine(model, lang, num_threads)
        config = engine.config()
        for row in group.itertuples():
            try:
                result = engine.transcribe(*load_audio(resolve(row.audio_path)))
                save_transcription(row.recording_id, model, result.text, result.seconds, config)
            except (AudioError, EngineError, RuntimeError) as exc:
                failures.append(f"{row.recording_id}: {exc}")
                log.warning("Skipped %s: %s", row.recording_id, exc)
            done += 1
            if progress:
                progress(done, len(todo), row.recording_id)
            elif done % 25 == 0 or done == len(todo):
                log.info("%s %s: %d/%d", model, dataset, done, len(todo))
    return done - len(failures), failures


def evaluate_all(rebuild: bool = False) -> int:
    """Score and classify every transcription that has a reference transcript."""
    where = "" if rebuild else "AND e.transcription_id IS NULL"
    todo = query(f"""SELECT t.transcription_id, t.hypothesis, r.reference, r.language FROM transcriptions t
                     JOIN recordings r USING (recording_id) LEFT JOIN evaluations e USING (transcription_id)
                     WHERE r.reference IS NOT NULL {where}""")
    evaluations, errors = [], []
    for row in todo.itertuples():
        ev = evaluate_pair(row.reference, row.hypothesis, row.language)
        basic = evaluate_pair(row.reference, row.hypothesis, row.language, "basic")
        raw = evaluate_pair(row.reference, row.hypothesis, row.language, "raw")
        evaluations.append({
            "transcription_id": row.transcription_id, "ref_norm": ev.ref_norm, "hyp_norm": ev.hyp_norm,
            "ref_words": ev.ref_words, "hits": ev.hits, "subs": ev.subs, "dels": ev.dels, "ins": ev.ins,
            "ref_chars": ev.ref_chars, "char_edits": ev.char_edits, "wer": ev.wer, "cer": ev.cer,
            "wer_basic": basic.wer, "errors_basic": basic.errors, "words_basic": basic.ref_words,
            "errors_raw": raw.errors, "words_raw": raw.ref_words, "runaway": int(is_runaway(ev.hyp_norm, ev.ref_words))})
        errors += [{"transcription_id": row.transcription_id, **e.as_row()}
                   for e in classify(ev, row.reference, row.language)]
    ids = [(int(i),) for i in todo["transcription_id"]]
    with connect() as con:
        con.executemany("DELETE FROM errors WHERE transcription_id = ?", ids)
        con.executemany("DELETE FROM evaluations WHERE transcription_id = ?", ids)
        insert_rows(con, "evaluations", evaluations)
        insert_rows(con, "errors", errors)
    log.info("Evaluated %d transcriptions, %d errors classified", len(evaluations), len(errors))
    return len(evaluations)


def build_noise_experiment() -> int:
    """Create noisy copies of natural recordings. They are stored as condition='artificial'."""
    cfg = load_config()["noise_experiment"]
    natural = query("SELECT * FROM recordings WHERE dataset = ? AND language = ? AND condition = 'natural' "
                    "ORDER BY recording_id", [FLEURS, cfg["language"]])
    if len(natural) < cfg["n_recordings"] + 6:
        raise ValueError("Download the FLEURS sample before building the noise experiment.")
    shuffled = natural.sample(frac=1, random_state=cfg["seed"])
    # Babble voices come from recordings that are not part of the experiment.
    base, voices = shuffled.iloc[:cfg["n_recordings"]], shuffled.iloc[cfg["n_recordings"]:cfg["n_recordings"] + 6]
    voice_audio = [load_audio(resolve(p))[0] for p in voices["audio_path"]]
    known = set(query("SELECT recording_id FROM recordings WHERE condition = 'artificial'")["recording_id"])
    rng, records = np.random.default_rng(cfg["seed"]), []
    for row in base.itertuples():
        samples, rate = load_audio(resolve(row.audio_path))
        active = active_mask(samples, rate)
        for noise_type in cfg["noise_types"]:
            noise = pink_noise(len(samples), rng) if noise_type == "pink" else babble_noise(len(samples), voice_audio, rng)
            for snr in cfg["snr_db"]:      # the same noise at every level: only its loudness changes
                recording_id = f"{row.recording_id}-{noise_type}-{snr}db"
                if recording_id in known:
                    continue
                noisy = mix_at_snr(samples, noise, snr, active)
                out = path("data_dir") / "audio" / "noise" / f"{recording_id}.flac"
                write_flac(out, noisy, rate)
                records.append({"recording_id": recording_id, "dataset": FLEURS, "language": row.language,
                                "reference": row.reference, "audio_path": relative(out), "gender": row.gender,
                                "sentence_id": row.sentence_id, "condition": "artificial",
                                "parent_id": row.recording_id, "noise_type": noise_type, "target_snr": snr,
                                **analyze(noisy, rate)})
    with connect() as con:
        insert_rows(con, "recordings", records)
    log.info("Noise experiment: %d artificial recordings added", len(records))
    return len(records)


def remeasure() -> int:
    """Recompute all audio measurements, for example after a change in quality.py."""
    rows = query("SELECT recording_id, audio_path FROM recordings WHERE audio_path IS NOT NULL")
    updates = [(analyze(*load_audio(resolve(r.audio_path))), r.recording_id) for r in rows.itertuples()]
    if not updates:
        return 0
    columns = list(updates[0][0])
    with connect() as con:
        con.executemany(f"UPDATE recordings SET {', '.join(c + ' = ?' for c in columns)} WHERE recording_id = ?",
                        [[*(m[c] for c in columns), rid] for m, rid in updates])
    return len(updates)


def _peak_memory_mb() -> float:
    """Highest memory use of this process so far."""
    if platform.system() == "Windows":
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if platform.system() == "Darwin" else 1e3)


def _benchmark_model(model: str, language: str, rows: list[tuple[str, str]], repetitions: int, threads: int) -> list[dict]:
    before = _peak_memory_mb()
    start = time.perf_counter()
    engine = WhisperEngine(model, language, threads)
    load_seconds = time.perf_counter() - start
    audio = [(rid, *load_audio(Path(p))) for rid, p in rows]
    engine.transcribe(audio[0][1], audio[0][2])          # warm-up, not recorded
    machine = f"{platform.system()} {platform.machine()}, {threads} threads"
    out = []
    for repetition in range(repetitions):
        for rid, samples, rate in audio:
            result = engine.transcribe(samples, rate)
            out.append({"model": model, "language": language, "num_threads": threads, "recording_id": rid,
                        "repetition": repetition, "duration_s": result.duration, "seconds": result.seconds,
                        "load_seconds": load_seconds, "machine": machine})
    memory = _peak_memory_mb() - before
    return [{**r, "peak_memory_mb": memory} for r in out]


def speed_benchmark(models: list[str], language: str = "en", n: int = 12, repetitions: int = 3) -> int:
    """Time models one at a time, each in a fresh process, on the same recordings.

    Batch timings depend on what else the computer is doing. These do not, if it is otherwise idle.
    """
    import multiprocessing as mp

    rows = query("SELECT recording_id, audio_path FROM recordings WHERE dataset = ? AND language = ? AND "
                 "condition = 'natural' ORDER BY recording_id", [FLEURS, language])
    rows = rows.sample(min(n, len(rows)), random_state=1)
    items = [(r.recording_id, str(resolve(r.audio_path))) for r in rows.itertuples()]
    threads, total = load_config()["inference"]["num_threads"], 0
    for model in models:
        with mp.get_context("spawn").Pool(1) as pool:
            results = pool.apply(_benchmark_model, (model, language, items, repetitions, threads))
        with connect() as con:
            con.execute("DELETE FROM speed_benchmark WHERE model = ? AND language = ?", (model, language))
            insert_rows(con, "speed_benchmark", results)
        total += len(results)
        log.info("Benchmarked %s: RTF %.3f", model, sum(r["seconds"] for r in results) / sum(r["duration_s"] for r in results))
    return total


