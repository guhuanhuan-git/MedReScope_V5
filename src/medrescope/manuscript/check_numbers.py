"""Compare decimals in a manuscript with the summary tables.

A decimal is accepted when the same digit string occurs in one of the CSVs.
Integers are ignored: sample sizes and years are not the quantities this check
is for. The manuscript is not generated from a template.
"""

from __future__ import annotations

import re
from pathlib import Path

DECIMAL = re.compile(r"\d+\.\d+")


def decimals_in(text: str) -> list[str]:
    return DECIMAL.findall(text)


def check_manuscript(manuscript: Path, summary_dir: Path) -> dict:
    text = Path(manuscript).read_text(encoding="utf-8")
    found = decimals_in(text)
    tables = sorted(Path(summary_dir).glob("*.csv"))
    if not tables:
        raise FileNotFoundError(f"no summary csv in {summary_dir}")
    haystack = "\n".join(p.read_text(encoding="utf-8") for p in tables)
    missing = sorted({token for token in found if token not in haystack})
    return {
        "n_decimals": len(found),
        "n_unique": len(set(found)),
        "missing": missing,
        "tables": [p.name for p in tables],
    }
