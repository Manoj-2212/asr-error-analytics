import io

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from asr_analytics import analysis, pipeline
from asr_analytics.datasets import resolve
from asr_analytics.store import query
from asr_analytics.uploads import (
    UploadError,
    check_audio,
    dataset_name,
    guess_mapping,
    read_table,
    register,
    remove,
    validate_rows,
)


def wav(seconds=1.0, amplitude=0.3):
    t = np.arange(int(16000 * seconds)) / 16000
    buffer = io.BytesIO()
    sf.write(buffer, amplitude * np.sin(2 * np.pi * 200 * t), 16000, format="WAV")
    return buffer.getvalue()


def test_reads_csv_variants_and_excel():
    df = pd.DataFrame({"file": ["a.wav"], "transcript": ["él está, aquí"]})
    excel = io.BytesIO()
    df.to_excel(excel, index=False)
    for data, name in ((df.to_csv(index=False).encode("utf-8-sig"), "t.csv"), (df.to_csv(index=False, sep=";").encode("cp1252"), "t.csv"),
                       (df.to_csv(index=False, sep="\t").encode(), "t.tsv"), (excel.getvalue(), "t.xlsx")):
        assert read_table(data, name).to_dict() == df.to_dict()


@pytest.mark.parametrize("data, name, message", [
    (b"a,b\n", "t.csv", "no data rows"), (b"x", "t.pdf", "not a supported table"), (b"PK broken", "t.xlsx", "could not be read")])
def test_bad_tables(data, name, message):
    with pytest.raises(UploadError, match=message):
        read_table(data, name)


def test_mapping_guess():
    assert guess_mapping(["Audio File", "Ground Truth", "Accent", "note"]) == {
        "file": "Audio File", "reference": "Ground Truth", "hypothesis": None, "group": "Accent"}


def test_row_validation_reports_every_problem():
    table = pd.DataFrame({"f": ["a.wav", "b.wav", "a.wav", "c.wav", None, r"C:\clips\D.WAV"],
                          "t": ["hello", None, "again", "...", "no file", "windows path"]})
    rows, issues = validate_rows(table, {"file": "f", "reference": "t"}, ["a.wav", "b.wav", "c.wav", "d.wav", "extra.wav"], "en", "scored")
    assert list(rows["audio"]) == ["a.wav", "d.wav"]
    text = " ".join(f"{i.row} {i.message}" for i in issues)
    for part in ("Row 3 The reference transcript is empty", "Row 4 'a.wav' already has", "Row 5 The reference transcript contains no words",
                 "Row 6 The audio file name is empty", "extra.wav This audio file has no usable transcript"):
        assert part in text


def test_missing_and_duplicate_columns():
    table = pd.DataFrame({"t": ["x"]})
    with pytest.raises(UploadError, match="Choose a column for: file"):
        validate_rows(table, {"file": None, "reference": "t"}, [], "en", "scored")
    with pytest.raises(UploadError, match="same column"):
        validate_rows(table, {"reference": "t", "hypothesis": "t"}, [], "en", "text_only")


def test_wrong_language_is_flagged():
    _, issues = validate_rows(pd.DataFrame({"r": ["नमस्ते दुनिया"], "h": ["x"]}), {"reference": "r", "hypothesis": "h"}, [], "en", "text_only")
    assert "Check the language" in issues[0].message


def test_audio_checks():
    assert check_audio("a.wav", wav())[0]["duration_s"] == 1
    for name, data, message in (("a.txt", b"", "Unsupported"), ("a.wav", b"junk", "could not be read"),
                                ("a.wav", wav(0.05), "only"), ("a.wav", wav(1, 0), "silent")):
        assert message in check_audio(name, data)[1].message


def test_text_only_upload_end_to_end(empty_db):
    name = dataset_name("Other: system!")
    assert name == "Upload: Other system"
    rows, _ = validate_rows(pd.DataFrame({"r": ["the cat sat", "all good here"], "h": ["the cat sit", "all good here"], "g": ["A", "B"]}),
                            {"reference": "r", "hypothesis": "h", "group": "g"}, [], "en", "text_only")
    register(name, rows, "en", system="Acme")
    assert pipeline.evaluate_all() == 2
    results = analysis.load_results()
    assert results["errors"].sum() == 1 and results["ref_words"].sum() == 6 and set(results["model"]) == {"Acme"}
    assert results["seconds"].isna().all()
    with pytest.raises(UploadError, match="already exists"):
        dataset_name("Other system")
    remove(name)
    assert query("SELECT COUNT(*) AS n FROM errors")["n"][0] == 0


def test_audio_only_upload_is_never_scored(empty_db):
    from asr_analytics.store import save_transcription
    data = wav()
    rows = pd.DataFrame([{"row": 0, "audio": "../../evil.wav", "reference": None, "hypothesis": "", "group": None}])
    register("Upload: x", rows, "en", {"../../evil.wav": (data, check_audio("a.wav", data)[0])})
    rec = query("SELECT * FROM recordings").iloc[0]
    stored = resolve(rec["audio_path"])
    try:
        assert "evil" not in rec["audio_path"] and stored.read_bytes() == data
        save_transcription(rec["recording_id"], "whisper-tiny-int8", "hello", 0.1, {})
        assert pipeline.evaluate_all() == 0 and analysis.load_results().empty and len(analysis.audio_only()) == 1
    finally:
        remove("Upload: x")
    assert not stored.exists() and query("SELECT COUNT(*) AS n FROM transcriptions")["n"][0] == 0
    with pytest.raises(UploadError, match="Only uploaded"):
        remove("FLEURS")
