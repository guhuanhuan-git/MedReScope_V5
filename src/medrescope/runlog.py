"""A short run note: the git revision and a copy of the config.

Per-file hashes and completion fingerprints are not written.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unavailable"


def write_run_note(directory: str | Path, cfg) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    note = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
    }
    (directory / "run_note.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    blob = json.dumps(cfg.as_dict(), indent=2, sort_keys=True, default=str)
    (directory / "config_used.json").write_text(blob, encoding="utf-8")
    return directory / "run_note.json"
