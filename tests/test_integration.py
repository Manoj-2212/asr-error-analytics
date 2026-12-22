"""Checks on the real FLEURS results, the exports and, when a model is present, live transcription."""
import io

import jiwer
import numpy as np
import openpyxl
import pandas as pd
import pytest

from asr_analytics import analysis, pipeline, reports, stats
from asr_analytics.audio import load_audio
from asr_analytics.datasets import resolve
from asr_analytics.engine import WhisperEngine, is_downloaded
from asr_analytics.insights import generate
from asr_analytics.store import query


@pytest.fixture
def real(real_db):
    return analysis.load_results(), analysis.load_errors()


def test_stored_scores_match_jiwer(real):
    results, _ = real
    for r in results.sample(300, random_state=0).itertuples():
        assert r.wer == pytest.approx(jiwer.wer(r.ref_norm, r.hyp_norm))
        assert r.cer == pytest.approx(jiwer.cer(r.ref_norm, r.hyp_norm))


def test_counts_are_consistent(real):
    results, errors = real
    assert (results["hits"] + results["subs"] + results["dels"] == results["ref_words"]).all()
    per = errors.groupby("transcription_id").size().reindex(results["transcription_id"]).fillna(0)
    assert (per.to_numpy() == results["errors"].to_numpy()).all()


def test_rebuilding_gives_the_same_result(real, real_db):
    before = real[0].sort_values("transcription_id")
    assert pipeline.evaluate_all(rebuild=True) == len(before)
    after = analysis.load_results().sort_values("transcription_id")
    assert np.allclose(before["wer"], after["wer"]) and len(analysis.load_errors()) == len(real[1])


def test_audio_files_exist_and_match_their_measurements(real_db):
    recordings = analysis.load_recordings()
    assert all(resolve(p).exists() for p in recordings["audio_path"].dropna())
    for r in recordings.sample(10, random_state=1).itertuples():
        samples, rate = load_audio(resolve(r.audio_path))
        assert len(samples) / rate == pytest.approx(r.duration_s) and rate == r.sample_rate


def test_artificial_recordings_are_separate_and_paired(real_db):
    r = analysis.load_recordings()
    noisy = r[r["condition"] == "artificial"]
    parents = r.set_index("recording_id").loc[noisy["parent_id"]]
    assert (parents["condition"] == "natural").all() and (parents["reference"].to_numpy() == noisy["reference"].to_numpy()).all()
    assert r[r["condition"] == "natural"]["parent_id"].isna().all()


def test_excel_and_csv_match_the_database(real):
    results, errors = (d[d["condition"] == "natural"] for d in real)
    book = openpyxl.load_workbook(io.BytesIO(reports.to_excel(results, errors)))
    assert book["Recordings"].max_row == len(results) + 1 and book["Word errors"].max_row == len(errors) + 1
    header = [c.value for c in book["Recordings"][1]]
    assert sum(c.value for c in list(book["Recordings"].columns)[header.index("errors")][1:]) == results["errors"].sum()
    back = pd.read_csv(io.BytesIO(reports.to_csv(reports.recordings_table(results))))
    assert back["errors"].sum() == results["errors"].sum() and list(back["reference"])[:50] == list(results["reference"])[:50]


def test_exports_do_not_run_formulas():
    text = reports.to_csv(pd.DataFrame({"a": ["=1+1", "ok"], "n": [-1, 2]})).decode("utf-8-sig")
    assert "'=1+1" in text and "\n" in text and "'-1" not in text


@pytest.mark.parametrize("language", ["en", "es", "hi"])
def test_pdf_builds(real, language):
    results, errors = (d[d["condition"] == "natural"] for d in real)
    pdf = reports.to_pdf(results, errors, real[0], "whisper-small-int8", language)
    assert pdf.startswith(b"%PDF") and len(pdf) > 20_000


def test_findings_quote_computed_numbers(real):
    results, errors = real
    found = generate(results, errors, "whisper-small-int8", "en")
    en = results[(results["condition"] == "natural") & (results["language"] == "en")]
    best = min(stats.bootstrap_rate(g["errors"], g["ref_words"]).estimate for _, g in analysis.shared_recordings(en).groupby("model"))
    assert f"{best:.1%}" in found[0].headline + found[0].evidence


@pytest.mark.model
def test_live_transcription_reproduces_stored_output(real_db):
    if not is_downloaded("whisper-base-int8"):
        pytest.skip("whisper-base-int8 is not downloaded")
    rows = query("""SELECT r.audio_path, t.hypothesis FROM recordings r JOIN transcriptions t USING (recording_id) JOIN evaluations e USING (transcription_id)
                    WHERE t.model = 'whisper-base-int8' AND r.language = 'en' AND e.runaway = 0 AND r.condition = 'natural' ORDER BY recording_id LIMIT 5""")
    engine = WhisperEngine("whisper-base-int8", "en")
    matches = 0
    for r in rows.itertuples():
        result = engine.transcribe(*load_audio(resolve(r.audio_path)))
        assert result.seconds > 0 and result.rtf < 10
        matches += jiwer.wer(r.hypothesis, result.text) < 0.1      # int8 kernels may differ slightly between CPUs
    assert matches >= 4
