"""Tests for Stage 2B conformal certification & sequential escalation pipeline."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medrescope.morphology.features import expand_standard_12, measure_morphology
from medrescope.morphology.interpretation import STATEMENTS
from medrescope.train.stage2_certify import (
    cache_fold_statements,
    evaluate_certification_pair,
    evaluate_escalation_pipeline,
    masked_bce_with_logits,
)
from synth import synth_leads


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_cache_fold_statements_refuses_fold10_and_parses_beats(analytic_cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path / "data"))
    cfg = analytic_cfg
    with pytest.raises(PermissionError, match="locked"):
        cache_fold_statements(cfg, [10], out_dir=tmp_path / "interim")

    interim = tmp_path / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    x_norm, _ = synth_leads(fs=500.0, st_mv=0.0, t_mv=0.25, noise_mv=0.0, seed=1)
    x_ste, _ = synth_leads(fs=500.0, st_mv=0.25, t_mv=0.25, noise_mv=0.0, seed=2)
    x12, names12 = expand_standard_12(np.stack([x_norm, x_ste]), list(cfg.get("leads.independent")))
    m = measure_morphology(x12, 500.0, names12, cfg)
    np.savez_compressed(
        interim / "beats_500hz_fold9.npz",
        median_beats=m.median_beats.astype(np.float32),
        record_ids=np.array([101, 102], dtype=np.int64),
        patient_ids=np.array([1, 2], dtype=np.int64),
        age=np.array([55.0, 55.0], dtype=np.float32),
        sex=np.array([0, 0], dtype=np.int8),
        y=np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=np.int8),
        lead_names=json.dumps(names12),
        fs=np.array([500.0], dtype=np.float32),
    )
    out = cache_fold_statements(cfg, [9], out_dir=interim)
    z = np.load(out[0], allow_pickle=False)
    assert z["truth"].shape == (2, len(STATEMENTS))
    assert z["assessable"].shape == (2, len(STATEMENTS))
    assert bool(z["truth"][1, 0]) is True   # st_elevation detected for 0.25 mV
    assert bool(z["truth"][0, 0]) is False


def test_masked_bce_ignores_unassessable_entries():
    import torch

    logits = torch.tensor([[2.0, -3.0]], requires_grad=True)
    targets = torch.tensor([[1.0, 1.0]])
    mask = torch.tensor([[True, False]])
    loss = masked_bce_with_logits(logits, targets, mask)
    loss.backward()
    assert float(logits.grad[0, 1].item()) == pytest.approx(0.0)
    assert float(logits.grad[0, 0].item()) != 0.0


def test_certification_and_escalation_helpers(analytic_cfg):
    rng = np.random.default_rng(12)
    n = 120
    m = len(STATEMENTS)
    truth8 = rng.random((n, m)) < 0.3
    truth9 = rng.random((n, m)) < 0.3
    ok8 = np.ones((n, m), dtype=bool)
    ok9 = np.ones((n, m), dtype=bool)
    p8 = np.clip(truth8 * 0.8 + rng.uniform(0.0, 0.25, (n, m)), 0.01, 0.99)
    p9 = np.clip(truth9 * 0.8 + rng.uniform(0.0, 0.25, (n, m)), 0.01, 0.99)

    ov, st = evaluate_certification_pair(
        "test_model", "I+II", p8, truth8, ok8, p9, truth9, ok9, analytic_cfg,
        mc_std8=rng.uniform(0.01, 0.2, (n, m)), mc_std9=rng.uniform(0.01, 0.2, (n, m)),
    )
    df_ov = pd.DataFrame(ov)
    assert set(df_ov["cohort"]) == {"fold8_calibration", "fold9_dev"}
    assert "test_model_mc_empirical" in set(df_ov["model"])
    df_st = pd.DataFrame(st)
    assert set(df_st["statement"]) == set(STATEMENTS)

    ref8 = np.any(truth8[:, :4], axis=1)
    ref9 = np.any(truth9[:, :4], axis=1)
    rp8 = [np.clip(ref8 * 0.7 + rng.uniform(0.05, 0.3, n), 0.01, 0.99) for _ in range(3)]
    rp9 = [np.clip(ref9 * 0.7 + rng.uniform(0.05, 0.3, n), 0.01, 0.99) for _ in range(3)]
    esc, crv = evaluate_escalation_pipeline(
        "test_pipe", [p8, p8, p8], [p9, p9, p9], truth8, ok8, rp8, rp9, ref8, ref9, analytic_cfg
    )
    rules = {r["rule"] for r in esc}
    assert {"conformal_tau_beta_0.1", "never_escalate_I", "always_I+II", "always_I+II+V2", "empirical_entropy_tau"}.issubset(rules)
    assert len(crv) == len(analytic_cfg.get("certify.tau_grid"))


def test_stage2_certify_smoke_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path / "data"))
    out_dir = tmp_path / "cert_out"
    copy_dir = tmp_path / "cert_drive"
    mod = _load_script("04d_stage2_certify.py")
    rc = mod.main(["--smoke", "--out-dir", str(out_dir), "--copy-to", str(copy_dir)])
    assert rc == 0
    for fn in ("certificate_fold9.csv", "certificate_fold9_by_statement.csv",
               "escalation_fold9.csv", "escalation_curve_fold9.csv"):
        assert (out_dir / fn).is_file(), f"missing {fn}"
        assert (copy_dir / fn).is_file(), f"missing synced {fn}"
