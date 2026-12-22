"""Upload validation and registration.

Three kinds of upload exist, and the kind is always shown:
scored     audio + reference transcripts -> transcription, WER, CER and error analysis
text_only  reference + system output, no audio -> WER, CER and error analysis
audio_only audio without references -> transcription and audio quality, never accuracy
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .audio import SUPPORTED_EXTENSIONS, AudioError, load_audio
from .config import path
from .datasets import relative
from .languages import get_language, word_script
from .normalize import normalize
from .quality import analyze
from .store import connect, delete_dataset, insert_rows, query, save_transcription

MAX_ROWS = 5000
MAX_AUDIO_SECONDS = 30 * 60
PREFIX = "Upload: "
FIELDS = {
    "file": ("file", "filename", "file_name", "audio", "audio_file", "path", "wav", "clip", "recording"),
    "reference": ("reference", "ref", "transcript", "transcription", "text", "sentence", "ground_truth", "truth"),
    "hypothesis": ("hypothesis", "hyp", "prediction", "predicted", "asr_output", "output", "asr"),
    "group": ("accent", "dialect", "speaker", "speaker_id", "gender", "condition", "environment", "device", "group"),
}


class UploadError(ValueError):
    """Raised with a user-readable message when a table cannot be used at all."""


@dataclass(frozen=True)
class Issue:
    level: str                 # "error": the row is skipped; "warning": the row is kept
    row: str
    message: str


def read_table(data: bytes, name: str) -> pd.DataFrame:
    """Read CSV, TSV or Excel as text. Encoding and separator are detected."""
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".xlsx":
            df = pd.read_excel(io.BytesIO(data), dtype=str, engine="openpyxl")
        elif suffix in (".csv", ".tsv", ".txt"):
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1252")
            header = text.split("\n", 1)[0]
            separator = max(",;\t|", key=header.count)
            df = pd.read_csv(io.StringIO(text), sep=separator, dtype=str, quoting=csv.QUOTE_MINIMAL, skipinitialspace=True)
        else:
            raise UploadError(f"'{name}' is not a supported table. Use .csv, .tsv or .xlsx.")
    except UploadError:
        raise
    except Exception as exc:   # parsers raise many unrelated types on damaged files
        raise UploadError(f"'{name}' could not be read as a table: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise UploadError(f"'{name}' has two columns with the same name: {df.columns[df.columns.duplicated()][0]}")
    df = df.dropna(how="all")          # the index keeps the original row numbers
    if df.empty:
        raise UploadError(f"'{name}' has no data rows.")
    if len(df) > MAX_ROWS:
        raise UploadError(f"'{name}' has {len(df):,} rows. The limit is {MAX_ROWS:,}.")
    return df


def guess_mapping(columns: list[str]) -> dict[str, str | None]:
    """Suggest a column for each field from common names. Users can change every choice."""
    keys = {re.sub(r"[^a-z]+", "_", c.lower()).strip("_"): c for c in columns}
    mapping: dict[str, str | None] = {}
    for field, names in FIELDS.items():
        match = next((keys[n] for n in names if n in keys and keys[n] not in mapping.values()), None)
        mapping[field] = match
    return mapping


def _stem(name: str) -> str:
    return re.split(r"[\\/]", str(name).strip())[-1].lower()


def _match_audio(value: str, audio_names: list[str]) -> str | None:
    """Match on the full file name; fall back to the name without extension if that is unambiguous."""
    wanted = _stem(value)
    exact = [a for a in audio_names if _stem(a) == wanted]
    if exact:
        return exact[0]
    loose = [a for a in audio_names if Path(_stem(a)).stem == Path(wanted).stem] if not Path(wanted).suffix else []
    return loose[0] if len(loose) == 1 else None


def validate_rows(table: pd.DataFrame, mapping: dict[str, str | None], audio_names: list[str], language: str,
                  mode: str) -> tuple[pd.DataFrame, list[Issue]]:
    """Check every row and return the usable ones with a list of problems."""
    lang = get_language(language)
    required = {"scored": ("file", "reference"), "text_only": ("reference", "hypothesis")}[mode]
    missing = [f for f in required if not mapping.get(f)]
    if missing:
        raise UploadError("Choose a column for: " + ", ".join(missing))
    chosen = [mapping[f] for f in required]
    if len(set(chosen)) < len(chosen):
        raise UploadError("The same column is chosen for two different fields.")
    unknown = [c for c in mapping.values() if c and c not in table.columns]
    if unknown:
        raise UploadError(f"The table has no column named '{unknown[0]}'.")

    rows, issues, seen = [], [], set()
    for i, record in zip(table.index, table.to_dict("records")):
        label = f"Row {i + 2}"               # as numbered in Excel, header included
        cell = {f: ("" if c is None or pd.isna(record.get(c)) else str(record[c]).strip()) for f, c in mapping.items()}
        if not cell["reference"]:
            issues.append(Issue("error", label, "The reference transcript is empty."))
            continue
        if not normalize(cell["reference"], language):
            issues.append(Issue("error", label, "The reference transcript contains no words after normalization."))
            continue
        scripts = [word_script(w) for w in cell["reference"].split()]
        if sum(s == lang.script for s in scripts) < 0.5 * max(1, sum(s is not None for s in scripts)):
            issues.append(Issue("warning", label, f"Most of the reference is not written in the {lang.name} script. Check the language."))
        audio = None
        if mode == "scored":
            if not cell["file"]:
                issues.append(Issue("error", label, "The audio file name is empty."))
                continue
            audio = _match_audio(cell["file"], audio_names)
            if audio is None:
                issues.append(Issue("error", label, f"No uploaded audio file matches '{cell['file']}'."))
                continue
            if audio in seen:
                issues.append(Issue("error", label, f"'{audio}' already has a transcript in an earlier row."))
                continue
            seen.add(audio)
        elif not cell["hypothesis"]:
            issues.append(Issue("warning", label, "The system output is empty: every reference word counts as deleted."))
        rows.append({"row": i, "audio": audio, "reference": cell["reference"], "hypothesis": cell.get("hypothesis", ""),
                     "group": cell.get("group") or None})
    if mode == "scored":
        for name in sorted(set(audio_names) - seen):
            issues.append(Issue("warning", name, "This audio file has no usable transcript row and is not evaluated."))
    return pd.DataFrame(rows, columns=["row", "audio", "reference", "hypothesis", "group"]), issues


def check_audio(name: str, data: bytes) -> tuple[dict | None, Issue | None]:
    """Decode an uploaded file completely and measure it."""
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        return None, Issue("error", name, f"Unsupported audio type. Use {', '.join(SUPPORTED_EXTENSIONS)}.")
    try:
        samples, rate = load_audio(io.BytesIO(data), name)
    except AudioError as exc:
        return None, Issue("error", name, str(exc))
    duration = len(samples) / rate
    if duration < 0.2:
        return None, Issue("error", name, f"The recording is only {duration:.2f} s long.")
    if duration > MAX_AUDIO_SECONDS:
        return None, Issue("error", name, f"The recording is longer than {MAX_AUDIO_SECONDS // 60} minutes.")
    if float(abs(samples).max()) < 1e-4:
        return None, Issue("error", name, "The recording is silent.")
    return analyze(samples, rate), None


def dataset_name(label: str) -> str:
    clean = re.sub(r"[^\w \-]", "", label).strip()[:40]
    if not clean:
        raise UploadError("Give the dataset a name made of letters or digits.")
    name = PREFIX + clean
    if len(query("SELECT 1 FROM recordings WHERE dataset = ? LIMIT 1", [name])):
        raise UploadError(f"A dataset named '{clean}' already exists. Choose another name or delete it first.")
    return name


def _folder(dataset: str) -> Path:
    return path("data_dir") / "uploads" / hashlib.sha256(dataset.encode()).hexdigest()[:10]


def remove(dataset: str) -> None:
    """Delete an uploaded dataset with its results and the project's copies of its audio."""
    if not dataset.startswith(PREFIX):
        raise UploadError("Only uploaded datasets can be deleted.")
    delete_dataset(dataset)
    shutil.rmtree(_folder(dataset), ignore_errors=True)


def register(dataset: str, rows: pd.DataFrame, language: str, audio: dict[str, tuple[bytes, dict]] | None = None,
             system: str | None = None) -> int:
    """Store validated rows. `audio` maps a file name to its bytes and measurements."""
    audio = audio or {}
    key = hashlib.sha256(dataset.encode()).hexdigest()[:10]
    folder, records = _folder(dataset), []
    for i, row in enumerate(rows.to_dict("records")):
        label = re.sub(r"[^\w.\-]+", "_", Path(_stem(row["audio"])).stem)[:60] if row["audio"] else f"row {row['row'] + 2}"
        record = {"recording_id": f"{label} ({key[:6]}-{i:04d})", "dataset": dataset, "language": language,
                  "reference": row["reference"] or None, "audio_path": None, "gender": row.get("group"),
                  "duration_s": None, "sample_rate": None, "rms_dbfs": None, "peak_dbfs": None, "crest_db": None,
                  "clipping_pct": None, "silence_pct": None, "snr_db": None, "bandwidth_hz": None}
        if row["audio"]:
            data, measurements = audio[row["audio"]]
            folder.mkdir(parents=True, exist_ok=True)
            # The stored name is generated here, so an uploaded name can never point outside the folder.
            target = folder / f"{i:04d}{Path(row['audio']).suffix.lower()}"
            target.write_bytes(data)
            record |= {"audio_path": relative(target), **measurements}
        records.append(record)
    with connect() as con:
        insert_rows(con, "recordings", records)
    if system is not None:
        for record, hypothesis in zip(records, rows["hypothesis"]):
            save_transcription(record["recording_id"], system, hypothesis, None, {"model": system, "source": "uploaded text"})
    return len(records)

