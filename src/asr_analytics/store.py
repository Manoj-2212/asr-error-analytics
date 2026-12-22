"""SQLite persistence. One file, no server."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import path

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    recording_id TEXT PRIMARY KEY,
    dataset      TEXT NOT NULL,
    language     TEXT NOT NULL,
    reference    TEXT,                       -- NULL for audio-only uploads
    audio_path   TEXT,                       -- NULL for text-only uploads
    gender       TEXT,
    sentence_id  TEXT,
    metadata     TEXT NOT NULL DEFAULT '{}',
    condition    TEXT NOT NULL DEFAULT 'natural' CHECK (condition IN ('natural', 'artificial')),
    parent_id    TEXT REFERENCES recordings(recording_id) ON DELETE CASCADE,
    noise_type   TEXT,
    target_snr   REAL,
    duration_s REAL, sample_rate INTEGER, rms_dbfs REAL, peak_dbfs REAL, crest_db REAL,
    clipping_pct REAL, silence_pct REAL, snr_db REAL, bandwidth_hz REAL
);
CREATE TABLE IF NOT EXISTS transcriptions (
    transcription_id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(recording_id) ON DELETE CASCADE,
    model        TEXT NOT NULL,
    hypothesis   TEXT NOT NULL,
    seconds      REAL,
    config       TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    UNIQUE (recording_id, model)
);
CREATE TABLE IF NOT EXISTS evaluations (
    transcription_id INTEGER PRIMARY KEY REFERENCES transcriptions(transcription_id) ON DELETE CASCADE,
    ref_norm TEXT, hyp_norm TEXT, ref_words INTEGER, hits INTEGER, subs INTEGER, dels INTEGER, ins INTEGER,
    ref_chars INTEGER, char_edits INTEGER, wer REAL, cer REAL, wer_basic REAL, errors_basic INTEGER,
    words_basic INTEGER, errors_raw INTEGER, words_raw INTEGER, runaway INTEGER
);
CREATE TABLE IF NOT EXISTS errors (
    error_id INTEGER PRIMARY KEY,
    transcription_id INTEGER NOT NULL REFERENCES transcriptions(transcription_id) ON DELETE CASCADE,
    op_index INTEGER, kind TEXT, ref_word TEXT, hyp_word TEXT, ref_position REAL, category TEXT, severity TEXT,
    rule TEXT, is_proper_noun INTEGER, is_number INTEGER, is_short INTEGER, is_function_word INTEGER, similarity REAL
);
CREATE TABLE IF NOT EXISTS reviews (          -- manual verification, kept when evaluations are rebuilt
    transcription_id INTEGER NOT NULL REFERENCES transcriptions(transcription_id) ON DELETE CASCADE,
    op_index INTEGER NOT NULL, auto_category TEXT NOT NULL, category TEXT NOT NULL, reviewed_at TEXT NOT NULL,
    PRIMARY KEY (transcription_id, op_index)
);
CREATE TABLE IF NOT EXISTS speed_benchmark (
    model TEXT, language TEXT, num_threads INTEGER, recording_id TEXT, repetition INTEGER,
    duration_s REAL, seconds REAL, load_seconds REAL, peak_memory_mb REAL, machine TEXT
);
CREATE INDEX IF NOT EXISTS idx_errors_transcription ON errors(transcription_id);
CREATE INDEX IF NOT EXISTS idx_recordings_dataset ON recordings(dataset, language);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(db: Path | None = None):
    """Transaction scope: commit on success, roll back on error, always close (Windows locks open files)."""
    target = Path(db or path("database"))
    target.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(target, timeout=60)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        con.executescript(SCHEMA)
        with con:
            yield con
    finally:
        con.close()


def query(sql: str, params: Iterable = (), db: Path | None = None) -> pd.DataFrame:
    with connect(db) as con:
        return pd.read_sql_query(sql, con, params=list(params))


def insert_rows(con: sqlite3.Connection, table: str, rows: list[dict], replace: bool = False) -> None:
    """Insert dictionaries that share the same keys. Table and column names come from code, never from users."""
    if not rows:
        return
    columns = list(rows[0])
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    sql = f"{verb} INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})"
    con.executemany(sql, [[r[c] for c in columns] for r in rows])


def save_transcription(recording_id: str, model: str, hypothesis: str, seconds: float | None, config: dict,
                       db: Path | None = None) -> int:
    with connect(db) as con:
        con.execute("DELETE FROM transcriptions WHERE recording_id = ? AND model = ?", (recording_id, model))
        cur = con.execute(
            "INSERT INTO transcriptions (recording_id, model, hypothesis, seconds, config, created_at) VALUES (?,?,?,?,?,?)",
            (recording_id, model, hypothesis, seconds, json.dumps(config, ensure_ascii=False), now()))
        return int(cur.lastrowid)


def delete_dataset(dataset: str, db: Path | None = None) -> None:
    with connect(db) as con:
        con.execute("DELETE FROM recordings WHERE dataset = ?", (dataset,))
