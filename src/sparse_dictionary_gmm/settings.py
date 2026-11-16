"""Project paths and environment loading.

Imported by the package `__init__` so cache variables are set before `kagglehub` reads them.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
APP_DIR = PROJECT_ROOT / "app"

# Relative paths in .env are resolved against the project root.
_PATH_VARS = ("KAGGLEHUB_CACHE",)


def load_env(env_file: Path = PROJECT_ROOT / ".env") -> None:
    """Load KEY=VALUE lines into os.environ without overriding existing values."""
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        value = value.strip("\"'")
        if key in _PATH_VARS:
            value = str((PROJECT_ROOT / value).resolve())
        os.environ.setdefault(key, value)
