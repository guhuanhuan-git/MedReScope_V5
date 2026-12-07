"""Run manifest (analysis plan §3.4).

A result without a manifest does not exist. The manifest records the code
revision, the exact configuration and its hash, the library versions, the
device, the seeds, and a SHA256 of every output file.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from . import _version


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(args: List[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unavailable"


@dataclass
class RunContext:
    run_id: str
    results_dir: Path
    manifest: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def start(cls, results_dir: str | Path, run_id: str | None = None,
              cfg=None, require_clean_git: bool = True) -> "RunContext":
        run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = Path(results_dir) / run_id
        out.mkdir(parents=True, exist_ok=True)
        status = _git(["status", "--porcelain"])
        dirty = bool(status and status != "unavailable")
        if require_clean_git and dirty:
            raise RuntimeError(
                "working tree is not clean; commit before producing results so the "
                "manifest can name an exact revision"
            )
        manifest: Dict[str, Any] = {
            "run_id": run_id,
            "medrescope_version": _version.__version__,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git(["rev-parse", "HEAD"]),
            "git_dirty": dirty and status != "unavailable",
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": _package_versions(),
            "device": _device(),
            "config_sha256": None,
            "config": None,
            "outputs": {},
        }
        if cfg is not None:
            blob = json.dumps(cfg.as_dict(), sort_keys=True, default=str)
            manifest["config_sha256"] = _sha256_text(blob)
            manifest["config"] = cfg.as_dict()
        ctx = cls(run_id=run_id, results_dir=out, manifest=manifest)
        ctx._write()
        return ctx

    # ------------------------------------------------------------------
    @property
    def path(self) -> Path:
        return self.results_dir

    def add_output(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(p)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        self.manifest["outputs"][str(p.relative_to(self.results_dir)) if p.is_relative_to(self.results_dir) else str(p)] = h
        self._write()

    def finish(self) -> Path:
        self.manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        return self._write()

    def _write(self) -> Path:
        path = self.results_dir / "manifest.json"
        path.write_text(json.dumps(self.manifest, indent=2, default=str), encoding="utf-8")
        return path


def _package_versions() -> Dict[str, str]:
    out = {}
    for name in ("numpy", "scipy", "pandas", "sklearn", "torch", "neurokit2", "wfdb", "statsmodels"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[name] = "not-installed"
    return out


def _device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.get_device_name(0)}"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "cpu"
