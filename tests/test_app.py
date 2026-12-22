"""Runs every page of the real application without a browser."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["start", "overview", "models", "performance", "inspector", "error_intelligence", "audio_quality", "statistics_page",
         "datasets_page", "upload", "reports_page", "methodology"]


def run(page, **state):
    app = AppTest.from_file("../app/main.py", default_timeout=120)
    for key, value in state.items():
        app.session_state[key] = value
    app.run()
    app.switch_page(f"views/{page}.py").run()
    assert not app.exception, app.exception
    return app


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_real_results(real_db, page):
    app = run(page)
    assert app.title and not app.error


@pytest.mark.parametrize("page", ["overview", "models", "performance", "inspector", "error_intelligence", "audio_quality", "statistics_page"])
@pytest.mark.parametrize("language", ["es", "hi"])
def test_other_languages(real_db, page, language):
    app = run(page)
    app.sidebar.selectbox[1].set_value(language).run()
    assert not app.exception and not app.error


@pytest.mark.parametrize("page", PAGES)
def test_empty_database_explains_itself(empty_db, page):
    app = run(page)
    if page not in ("upload", "methodology"):
        assert any("empty" in i.value for i in app.info)


def test_review_is_saved(real_db):
    from asr_analytics.store import query
    app = run("inspector")
    next(b for b in app.button if b.label == "Save review").click().run()
    assert not app.exception and len(query("SELECT * FROM reviews")) == 1


def test_report_can_be_prepared(real_db):
    app = run("reports_page")
    next(b for b in app.button if b.label == "Prepare PDF report").click().run()
    assert not app.exception and any(b.label == "Download PDF report" for b in app.get("download_button"))


@pytest.fixture(params=["scored", "text_only", "audio_only"])
def own_dataset(request, real_db):
    """A small dataset registered the way the upload page does it, next to FLEURS. The audio is a real FLEURS recording."""
    from asr_analytics import pipeline, uploads
    from asr_analytics.datasets import resolve
    from asr_analytics.store import query, save_transcription
    mode = request.param
    source = query("SELECT reference, audio_path FROM recordings WHERE language = 'en' AND condition = 'natural' ORDER BY recording_id LIMIT 3")
    audio, rows = {}, []
    for i, r in enumerate(source.itertuples()):
        name = f"My clip {i}.flac"
        data = resolve(r.audio_path).read_bytes()
        audio[name] = (data, uploads.check_audio(name, data)[0])
        rows.append({"row": i, "audio": None if mode == "text_only" else name, "reference": None if mode == "audio_only" else r.reference,
                     "hypothesis": r.reference.replace("the", "a"), "group": "ab"[i % 2]})
    name = uploads.dataset_name(f"own {mode}")
    frame = pd.DataFrame(rows)
    uploads.register(name, frame, "en", None if mode == "text_only" else audio, system="Acme" if mode == "text_only" else None)
    if mode != "text_only":
        for rid, text in zip(query("SELECT recording_id FROM recordings WHERE dataset = ? ORDER BY recording_id", [name])["recording_id"], frame["hypothesis"]):
            for model in ("whisper-tiny-int8", "whisper-base-int8"):
                save_transcription(rid, model, text, 1.0, {"model": model})
    pipeline.evaluate_all()
    yield mode, name
    uploads.remove(name)


def test_own_dataset_works_on_every_page(own_dataset):
    mode, name = own_dataset
    for page in PAGES:
        app = run(page, scope_Dataset=name)
        assert not app.error, page
        if page not in ("start", "upload", "methodology"):
            assert app.sidebar.selectbox[0].value == name
        if mode == "scored" and page in ("overview", "inspector", "models"):
            assert app.get("plotly_chart") or page == "inspector"
    app = run("upload")
    next(b for b in app.button if b.label == "Open").click().run()
    assert app.title[0].value == ("Audio quality lab" if mode == "audio_only" else "Speech recognition error overview")


def test_own_dataset_is_offered_on_the_first_screen(real_db):
    app = AppTest.from_file("../app/main.py", default_timeout=120).run()
    assert not app.exception
    next(b for b in app.button if b.label == "Use your own dataset").click().run()
    assert app.title[0].value == "Use your own dataset"
