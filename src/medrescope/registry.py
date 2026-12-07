"""Number provenance registry (fixes C3 / W10).

Manuscript sources contain placeholders such as ``{{fold10_st_diff_mean}}``.
This module fills them from values produced by analysis code, and can scan a
rendered manuscript for numeric literals that no registry entry produced.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_NUM_RE = re.compile(r"(?<![\w.])(-?\d[\d,]*\.?\d*)(?:[eE][-+]?\d+)?(?![\w])")


@dataclass
class NumberEntry:
    key: str
    value: Any
    source_file: str
    selector: str
    producer: str
    run_id: str
    fmt: str = "{}"
    unit: str = ""
    note: str = ""

    def formatted(self) -> str:
        try:
            return self.fmt.format(self.value)
        except Exception:
            return str(self.value)

    def fingerprints(self) -> List[str]:
        out = {self.formatted(), str(self.value)}
        if isinstance(self.value, float):
            for nd in (0, 1, 2, 3, 4, 6):
                out.add(f"{self.value:.{nd}f}")
        return [s for s in out if s]


class NumberRegistry:
    def __init__(self) -> None:
        self._entries: Dict[str, NumberEntry] = {}

    # -- population -------------------------------------------------------
    def add(self, entry: NumberEntry) -> None:
        if entry.key in self._entries:
            raise KeyError(f"duplicate registry key: {entry.key}")
        self._entries[entry.key] = entry

    def add_value(self, key: str, value: Any, *, source_file: str, selector: str,
                  producer: str, run_id: str, fmt: str = "{}", unit: str = "",
                  note: str = "") -> None:
        self.add(NumberEntry(key, value, source_file, selector, producer, run_id, fmt, unit, note))

    def __len__(self) -> int:
        return len(self._entries)

    # -- rendering --------------------------------------------------------
    def render(self, template: str) -> str:
        def repl(match: re.Match) -> str:
            key = match.group(1).strip()
            if key not in self._entries:
                raise KeyError(f"manuscript placeholder {{{{{key}}}}} has no registry entry")
            return self._entries[key].formatted()

        return re.sub(r"\{\{\s*([A-Za-z0-9_.\-]+)\s*\}\}", repl, template)

    def missing_placeholders(self, template: str) -> List[str]:
        return [k.strip() for k in re.findall(r"\{\{\s*([A-Za-z0-9_.\-]+)\s*\}\}", template)
                if k.strip() not in self._entries]

    # -- verification -----------------------------------------------------
    def unverified_numbers(self, text: str, allow: Iterable[str] = ()) -> List[str]:
        """Numeric literals in ``text`` that no registry entry can explain.

        ``allow`` holds literals that are legitimately not results (years,
        section numbers, reference indices, fixed guideline thresholds...).
        """
        known = set(allow)
        for e in self._entries.values():
            known.update(e.fingerprints())
        known_norm = {_normalise(k) for k in known}
        bad: List[str] = []
        for m in _NUM_RE.finditer(text):
            token = m.group(1)
            if _normalise(token) not in known_norm:
                bad.append(token)
        return bad

    # -- persistence ------------------------------------------------------
    def to_json(self, path: str | Path, run_id: str = "") -> None:
        payload = {
            "schema": "medrescope.numbers_registry/1",
            "run_id": run_id,
            "n_entries": len(self._entries),
            "entries": {k: asdict(v) for k, v in sorted(self._entries.items())},
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "NumberRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        reg = cls()
        for k, v in payload["entries"].items():
            reg.add(NumberEntry(**v))
        return reg

    def digest(self) -> str:
        blob = json.dumps({k: v.formatted() for k, v in sorted(self._entries.items())})
        return hashlib.sha256(blob.encode()).hexdigest()


def _normalise(token: str) -> str:
    t = token.replace(",", "").strip()
    try:
        val = float(t)
    except ValueError:
        return t
    if val == int(val) and abs(val) < 1e6:
        return str(int(val))
    return f"{val:.6g}"
