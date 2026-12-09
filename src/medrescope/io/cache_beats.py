"""Cache 500 Hz median beats for the statement ruler.

Development caches must not be written from ``data/locked``. The test-set run
is a separate script and is not this one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..morphology.features import expand_standard_12, measure_morphology
from ..preprocess.signal import highpass, notch, qc_record, resample_to


def _locked(path: Path) -> bool:
    return "locked" in {part.lower() for part in path.parts}


def cache_beats(records, lead_names: list[str], cfg, out_dir: Path) -> Path:
    """Measure each record at the statement sampling rate and store the beats.

    ``records`` yields ``(record_id, signal, fs)``. ``signal`` is (leads, time)
    in mV, in ``lead_names`` order. Records that fail QC are counted and not
    measured. Raw waveforms are not retained.
    """
    out_dir = Path(out_dir)
    if _locked(out_dir):
        raise PermissionError(f"refusing to write a development cache under {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    target_fs = float(cfg.get("sampling.statement_hz"))
    names = list(lead_names)
    beats = []
    kept_ids = []
    reasons = []
    twelve_names = None
    for rid, sig, rate in records:
        if not isinstance(rate, (int, float)):
            reasons.append({"record_id": rid, "passed": False, "reasons": str(rate)})
            continue
        qc = qc_record(sig, rate, cfg)
        if not qc["passed"]:
            reasons.append({"record_id": rid, "passed": False, "reasons": ",".join(qc["reasons"])})
            continue
        x = np.asarray(sig, dtype=float)
        if cfg.get("preprocess.highpass.zero_phase"):
            x = highpass(x, rate, cfg.get("preprocess.highpass.cutoff_hz"),
                         cfg.get("preprocess.highpass.order"))
        if cfg.get("preprocess.notch.enable"):
            x = notch(x, rate, cfg.get("preprocess.notch.freq_hz"), cfg.get("preprocess.notch.q"))
        x = resample_to(x, rate, target_fs)
        twelve, twelve_names = expand_standard_12(x[None, ...], names)
        measured = measure_morphology(twelve, target_fs, twelve_names, cfg)
        if not bool(measured.beat_valid[0]):
            reasons.append({"record_id": rid, "passed": False, "reasons": "no_beat"})
            continue
        beats.append(measured.median_beats[0])
        kept_ids.append(rid)
        reasons.append({"record_id": rid, "passed": True, "reasons": ""})
    if not beats:
        raise RuntimeError("every record failed QC or beat detection")
    np.savez_compressed(
        out_dir / "median_beats.npz",
        beats=np.stack(beats),
        record_ids=np.asarray(kept_ids),
        lead_names=np.asarray(twelve_names),
        fs=np.array([target_fs]),
    )
    flow = out_dir / "QC_FLOW.csv"
    header = "record_id,passed,reasons\n"
    body = "".join(f"{r['record_id']},{r['passed']},{r['reasons']}\n" for r in reasons)
    flow.write_text(header + body, encoding="utf-8")
    (out_dir / "cache_meta.json").write_text(json.dumps({
        "n_in": len(reasons),
        "n_kept": len(kept_ids),
        "fs": target_fs,
        "leads": twelve_names,
    }, indent=2), encoding="utf-8")
    return out_dir / "median_beats.npz"
