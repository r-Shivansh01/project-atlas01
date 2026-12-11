"""Configuration constants and minimal .env loader for Level 3 vision pipeline."""

from __future__ import annotations

import os
from pathlib import Path

# Working resolution & timing constants (§4.1)
WORK_WIDTH: int = 640
REGROUND_INTERVAL_S: float = 3.0
LOST_AFTER_MISSES: int = 5
CONFIRM_FRAMES: int = 3

# Mask & temporal gating thresholds (§4.1)
MIN_AREA_FRAC: float = 0.0005
MAX_AREA_FRAC: float = 0.6
MAX_AREA_RATIO_STEP: float = 2.5
MAX_JUMP_FRAC: float = 0.25
BACKPROJ_THRESH: int = 40


def _parse_env_file(env_path: Path) -> None:
    """Parse KEY=VALUE lines from env_path without overriding existing os.environ."""
    if not env_path.is_file():
        return
    try:
        text = env_path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val


def load_env(path: str = ".env") -> None:
    """Load environment variables from path, candidate/vision/.env, and repo root .env.

    Never overrides variables that are already set in os.environ.
    """
    vision_dir = Path(__file__).resolve().parent
    repo_root = vision_dir.parent.parent
    candidates = [
        Path(path),
        vision_dir / ".env",
        repo_root / ".env",
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            _parse_env_file(resolved)
