"""Data I/O: WFDB reading with unit verification, and checksums."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from ..preprocess.signal import to_millivolt


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_checksums(paths: Iterable[str | Path], out_path: str | Path) -> str:
    lines = []
    for p in sorted(Path(x) for x in paths):
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {p.name}")
    text = "\n".join(lines) + "\n"
    Path(out_path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def read_wfdb_mv(record_path: str | Path) -> Tuple[np.ndarray, float, List[str], str]:
    """Read a WFDB record as (leads, samples) in mV.

    ``p_signal`` is returned by wfdb in the unit declared in the header. The unit
    is verified and converted explicitly; a mismatch raises instead of silently
    producing a 1000x amplitude error.
    """
    import wfdb

    rec = wfdb.rdrecord(str(record_path))
    sig = np.asarray(rec.p_signal, dtype=float).T
    units = rec.units[0] if isinstance(rec.units, (list, tuple)) else rec.units
    sig_mv, src = to_millivolt(sig, units)
    return sig_mv, float(rec.fs), list(rec.sig_name), src
