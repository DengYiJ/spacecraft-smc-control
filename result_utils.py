from __future__ import annotations

from pathlib import Path


def ensure_result_dir() -> Path:
    result_dir = Path("result")
    result_dir.mkdir(exist_ok=True)
    return result_dir


def result_path(filename: str) -> Path:
    return ensure_result_dir() / filename
