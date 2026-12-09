"""Render figures from results/summary. Exits 2 when a source table is missing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medrescope.figures.from_summary import render_all  # noqa: E402


def main() -> int:
    summary = ROOT / "results" / "summary"
    if not summary.is_dir() or not any(summary.glob("*.csv")):
        print(f"no summary tables in {summary}", file=sys.stderr)
        return 2
    written, errors = render_all(summary, ROOT / "results" / "figures")
    if errors:
        print("\n".join(errors), file=sys.stderr)
    if written:
        print("\n".join(written))
    return 0 if written and not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
