"""A hosted copy serves several people: nobody may change the shared results or see another visitor's data."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from asr_analytics import config, pipeline, uploads
from asr_analytics.store import query


@pytest.fixture
def hosted(real_db, monkeypatch):
    monkeypatch.setenv("ASR_HOSTED", "1")
    yield real_db
    config.use_workspace(None)


def visit(page):
    app = AppTest.from_file("../app/main.py", default_timeout=120).run()
    app.switch_page(f"views/{page}.py").run()
    assert not app.exception, app.exception
    return app


def folder(app) -> Path:
    return Path(app.session_state["workspace"].name)


def add_dataset(name):
    config.prepare_changes()
    uploads.register(uploads.dataset_name(name), pd.DataFrame([{"row": 0, "audio": None, "reference": "one two three", "hypothesis": "one too three", "group": None}]),
                     "en", system="Acme")
    pipeline.evaluate_all()


def test_review_stays_with_the_visitor(hosted):
    before = hashlib.sha256(hosted.read_bytes()).hexdigest()
    first, second = visit("inspector"), visit("inspector")
    assert folder(first) != folder(second)
    next(b for b in first.button if b.label == "Save review").click().run()
    assert not first.exception
    assert hashlib.sha256(hosted.read_bytes()).hexdigest() == before
    config.use_workspace(folder(first))
    assert len(query("SELECT * FROM reviews")) == 1
    config.use_workspace(folder(second))
    assert len(query("SELECT * FROM reviews")) == 0


def test_dataset_is_visible_to_its_owner_only(hosted):
    owner, other = visit("overview"), visit("overview")
    config.use_workspace(folder(owner))
    add_dataset("secret")
    assert "Upload: secret" in owner.run().sidebar.selectbox[0].options
    assert "Upload: secret" not in other.run().sidebar.selectbox[0].options


def test_uploaded_audio_goes_to_the_private_folder(hosted, tmp_path):
    assert config.path("uploads_dir") == config.ROOT / "data" / "uploads"
    config.use_workspace(tmp_path)
    assert config.path("uploads_dir") == tmp_path / "uploads"


def test_upload_page_tells_the_truth_about_files(hosted, monkeypatch):
    online = " ".join(m.value for m in visit("upload").markdown)
    assert "deleted after you leave" in online and "stay on this computer" not in online
    monkeypatch.delenv("ASR_HOSTED")
    assert "stay on this computer" in " ".join(m.value for m in visit("upload").markdown)


def test_hosted_models_exist():
    cfg = config.load_config()
    assert set(cfg["hosted"]["models"]) <= set(cfg["models"])
