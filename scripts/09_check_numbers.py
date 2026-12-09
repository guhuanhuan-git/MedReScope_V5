"""Check that every decimal in a manuscript also appears in results/summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medrescope.manuscript.check_numbers import check_manuscript  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manuscript", type=Path)
    args = ap.parse_args()
    summary = ROOT / "results" / "summary"
    if not args.manuscript.is_file():
        print(f"missing manuscript {args.manuscript}", file=sys.stderr)
        return 2
    if not summary.is_dir():
        print(f"missing {summary}", file=sys.stderr)
        return 2
    report = check_manuscript(args.manuscript, summary)
    print(json.dumps({k: report[k] for k in ("n_decimals", "n_unique", "missing", "tables")}, indent=2))
    return 1 if report["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
