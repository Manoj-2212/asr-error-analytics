"""Configuration loading and logging setup."""
from __future__ import annotations

import logging
import logging.handlers
import os
import shutil
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HOST_FOLDER = Path("/mount/src")          # where Streamlit Community Cloud puts the repository

# Set for each visitor of a hosted copy. Uploads and changed results then go into this folder.
_workspace: ContextVar[Path | None] = ContextVar("workspace", default=None)


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


@lru_cache(maxsize=1)
def load_config() -> dict:
    """Read config/default.yaml, overlaid by config/local.yaml or the file named in ASR_CONFIG."""
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    local = Path(os.environ.get("ASR_CONFIG", ROOT / "config" / "local.yaml"))
    if local.exists():
        cfg = _merge(cfg, yaml.safe_load(local.read_text(encoding="utf-8")) or {})
    return cfg


def path(key: str) -> Path:
    """Resolve a configured path; relative paths are relative to the project root."""
    workspace = _workspace.get()
    if workspace and key == "uploads_dir":
        return workspace / "uploads"
    if workspace and key == "database" and (workspace / "results.db").exists():
        return workspace / "results.db"
    p = Path(load_config()["paths"][key])
    return p if p.is_absolute() else ROOT / p


def hosted() -> bool:
    """True on a public server, where several people share one running application."""
    return os.environ.get("ASR_HOSTED") == "1" or ROOT.is_relative_to(HOST_FOLDER)


def use_workspace(folder: Path | None) -> None:
    """Send uploads and changed results of the current thread to a private folder. None restores the normal paths."""
    _workspace.set(folder)


def prepare_changes() -> None:
    """Call before writing. A visitor of a hosted copy gets their own copy of the results; the shared one never changes."""
    workspace = _workspace.get()
    if workspace and not (workspace / "results.db").exists():
        shared = path("database")
        if shared.exists():
            shutil.copyfile(shared, workspace / "results.db")
        else:
            (workspace / "results.db").touch()


def get_logger(name: str) -> logging.Logger:
    root = logging.getLogger("asr_analytics")
    if not root.handlers:
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(console)
        try:
            log_file = path("log_file")
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.handlers.RotatingFileHandler(
                log_file, maxBytes=1_000_000, backupCount=2, encoding="utf-8", delay=True)
            handler.setFormatter(fmt)
            root.addHandler(handler)
        except OSError as exc:  # a read-only folder must not stop the app
            root.warning("File logging disabled: %s", exc)
    return root.getChild(name)
