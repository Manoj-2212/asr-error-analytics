"""Configuration loading and logging setup."""
from __future__ import annotations

import logging
import logging.handlers
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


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
    p = Path(load_config()["paths"][key])
    return p if p.is_absolute() else ROOT / p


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
