"""Tests never touch the real database: they run on a copy in a temporary folder."""
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_tmp = Path(tempfile.mkdtemp(prefix="asr_tests_"))
_local = _tmp / "local.yaml"
_local.write_text(yaml.safe_dump({"paths": {"database": str(_tmp / "test.db"), "log_file": str(_tmp / "test.log")}}), encoding="utf-8")
os.environ["ASR_CONFIG"] = str(_local)
SHIPPED = ROOT / "data" / "asr_analytics.db"


def pytest_sessionfinish():
    shutil.rmtree(_tmp, ignore_errors=True)


@pytest.fixture
def real_db():
    """A copy of the shipped database with its real FLEURS results."""
    if not SHIPPED.exists():
        pytest.skip("data/asr_analytics.db is not present")
    target = _tmp / "test.db"
    source, copy = sqlite3.connect(SHIPPED), sqlite3.connect(target)
    source.backup(copy)
    source.close()
    copy.close()
    yield target
    target.unlink()


@pytest.fixture
def empty_db():
    target = _tmp / "test.db"
    target.unlink(missing_ok=True)
    yield target
    target.unlink(missing_ok=True)


@pytest.fixture
def tone():
    """One second pause, two seconds of a 220 Hz tone, one second pause, at 16 kHz."""
    t = np.arange(32000) / 16000
    pause = np.zeros(16000, dtype=np.float32)
    return np.concatenate([pause, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), pause])
