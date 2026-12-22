"""FLEURS acquisition and registration. Original transcripts are stored unchanged."""
from __future__ import annotations

import csv
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

from .audio import load_audio, write_flac
from .config import ROOT, get_logger, load_config, path
from .quality import analyze
from .store import connect, insert_rows, query

log = get_logger("datasets")

FLEURS = "FLEURS"
FLEURS_COLUMNS = ["sentence_id", "file", "reference", "normalized", "characters", "num_samples", "gender"]
FLEURS_CITATION = ("Conneau et al. (2022), FLEURS: Few-shot Learning Evaluation of Universal Representations of "
                   "Speech, arXiv:2205.12446. Licensed CC BY 4.0.")
FLEURS_LANGUAGE = {"en_us": "en", "es_419": "es", "hi_in": "hi"}


def read_fleurs_tsv(tsv: Path) -> pd.DataFrame:
    df = pd.read_csv(tsv, sep="\t", header=None, names=FLEURS_COLUMNS, quoting=csv.QUOTE_NONE,
                     dtype={"sentence_id": str, "file": str}, encoding="utf-8")
    if df[["file", "reference", "num_samples"]].isna().any().any():
        raise ValueError(f"{tsv} has rows without a file name, transcript or length")
    df["duration"] = df["num_samples"] / 16000
    df["gender"] = df["gender"].str.lower()
    return df


def sample_fleurs(df: pd.DataFrame, n: int, max_seconds: float, seed: int) -> pd.DataFrame:
    """Pick at most one recording per sentence and balance speaker gender.

    Several people read each FLEURS sentence. Keeping one reading per sentence stops the same
    text from being counted repeatedly, which would make confidence intervals too narrow.
    """
    pool = df[df["duration"] <= max_seconds].sample(frac=1, random_state=seed)
    by_gender = {g: list(rows.index) for g, rows in pool.groupby("gender")}
    used: set[str] = set()
    chosen: list[int] = []
    while len(chosen) < n and any(by_gender.values()):
        for gender in sorted(by_gender):
            while by_gender[gender]:
                idx = by_gender[gender].pop(0)
                if pool.at[idx, "sentence_id"] not in used:
                    used.add(pool.at[idx, "sentence_id"])
                    chosen.append(idx)
                    break
            if len(chosen) == n:
                break
    return df.loc[sorted(chosen)]


def fetch_fleurs(config: str, target: Path) -> Path:
    """Stream the official archive and keep only the test split. The download is 1.6 to 2.3 GB."""
    split = load_config()["fleurs"]["split"]
    folder = target / config
    if (folder / ".complete").exists():
        return folder
    url = load_config()["fleurs"]["url"].format(config=config)
    log.info("Streaming %s", url)
    target.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
        for member in tar:
            if member.name == f"{config}/{split}.tsv" or member.name.startswith(f"{config}/audio/{split}/"):
                tar.extract(member, target, filter="data")
    (folder / ".complete").touch()
    return folder


def register_fleurs(config: str, folder: Path, n: int | None = None) -> int:
    """Sample one language, store its audio as FLAC, measure quality and add it to the database."""
    cfg = load_config()["fleurs"]
    language = FLEURS_LANGUAGE[config]
    rows = sample_fleurs(read_fleurs_tsv(folder / f"{cfg['split']}.tsv"), n or cfg["sample"][config],
                         cfg["max_seconds"], cfg["seed"])
    known = set(query("SELECT recording_id FROM recordings")["recording_id"])
    records = []
    for row in rows.itertuples():
        recording_id = f"fleurs-{config}-{Path(row.file).stem}"
        if recording_id in known:
            continue
        samples, rate = load_audio(folder / "audio" / cfg["split"] / row.file)
        out = path("data_dir") / "audio" / "fleurs" / config / f"{Path(row.file).stem}.flac"
        write_flac(out, samples, rate)
        records.append({"recording_id": recording_id, "dataset": FLEURS, "language": language,
                        "reference": row.reference, "audio_path": relative(out), "gender": row.gender,
                        "sentence_id": f"{config}-{row.sentence_id}", **analyze(samples, rate)})
    with connect() as con:
        insert_rows(con, "recordings", records)
    log.info("%s: %d recordings added", config, len(records))
    return len(records)


def relative(p: Path) -> str:
    """Store project files as portable relative paths, so the folder can move between computers."""
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def resolve(audio_path: str) -> Path:
    p = Path(audio_path)
    return p if p.is_absolute() else ROOT / p
