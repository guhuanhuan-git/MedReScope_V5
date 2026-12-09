from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from medrescope.config import Config  # noqa: E402
from medrescope.models.founder_input import prepare_founder  # noqa: E402
from medrescope.train.c1 import (  # noqa: E402
    C1_TASKS,
    filter_founder_record,
    patient_dedup_indices,
    select_best_single_and_write_aliases,
    write_summary_predictions,
    zscore_founder_tensor,
)
from synth import synth_leads  # noqa: E402


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("lead_set,obs", [
    ("I", ["I"]),
    ("I+II", ["I", "II"]),
    ("I+V2", ["I", "V2"]),
    ("all", ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]),
])
def test_zscore_founder_tensor_matches_prepare_founder(base_cfg, lead_set, obs):
    leads8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    x8, _ = synth_leads(fs=500.0, st_mv=0.05, t_mv=0.25, noise_mv=0.01, seed=3)
    ref, _ = prepare_founder(x8, 500.0, leads8, base_cfg, observed=obs)
    f16 = filter_founder_record(x8, 500.0, leads8, base_cfg)
    got = zscore_founder_tensor(f16, lead_set)
    assert got.shape == ref.shape == (12, 5000)
    assert np.allclose(got, ref, atol=1e-3, rtol=1e-3)


def test_patient_dedup_indices_keeps_earliest_record():
    rids = np.array([50, 10, 40, 20, 30])
    pids = np.array([101, 101, 102, 103, 102])
    idx = patient_dedup_indices(rids, pids)
    assert idx.tolist() == [1, 3, 4]
    assert rids[idx].tolist() == [10, 20, 30]


def test_select_best_single_uses_fold8_strictly(tmp_path):
    n = 40
    rng = np.random.default_rng(7)
    y8 = np.zeros((n, 6), dtype=np.int8)
    y8[:15, C1_TASKS.index("referral")] = 1
    y8[:15, C1_TASKS.index("MI")] = 1
    y9 = y8.copy()
    rids = np.arange(n)
    pids = np.arange(n)

    # Model A wins Fold 8 referral AUROC cleanly, even though Model B is higher on Fold 9
    p_a8 = np.zeros((n, 6), dtype=np.float32)
    p_a8[:, C1_TASKS.index("referral")] = np.where(y8[:, 5] == 1, 0.9, 0.1) + rng.normal(0, 0.02, n)
    p_a9 = np.zeros((n, 6), dtype=np.float32)
    p_a9[:, C1_TASKS.index("referral")] = 0.5 + rng.normal(0, 0.1, n)

    p_b8 = np.zeros((n, 6), dtype=np.float32)
    p_b8[:, C1_TASKS.index("referral")] = 0.5 + rng.normal(0, 0.1, n)
    p_b9 = np.zeros((n, 6), dtype=np.float32)
    p_b9[:, C1_TASKS.index("referral")] = np.where(y9[:, 5] == 1, 0.95, 0.05) + rng.normal(0, 0.01, n)

    write_summary_predictions(tmp_path, "modelA_I", "fold8", y8, p_a8, rids, pids)
    write_summary_predictions(tmp_path, "modelA_I", "fold9", y9, p_a9, rids, pids)
    write_summary_predictions(tmp_path, "modelB_I", "fold8", y8, p_b8, rids, pids)
    write_summary_predictions(tmp_path, "modelB_I", "fold9", y9, p_b9, rids, pids)

    sel = select_best_single_and_write_aliases(tmp_path, out_dir=tmp_path)
    assert sel["best_single"]["winner"] == "modelA_I"
    z9 = np.load(tmp_path / "fold9__best_single__referral.npz", allow_pickle=False)
    assert str(z9["method"]) == "best_single"


def test_c1_smoke_end_to_end_with_summarise(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path))
    c1_mod = _load_script("04_train_c1_backbones.py")
    sum_mod = _load_script("06_summarise.py")

    out_dir = tmp_path / "results" / "c1_smoke"
    pred_dir = tmp_path / "interim" / "predictions"
    args = c1_mod.parse_args([
        "--smoke",
        "--out-dir", str(out_dir),
        "--pred-dir", str(pred_dir),
    ])
    rc = c1_mod.run_c1(args)
    assert rc == 0
    assert (out_dir / "c1_seed_metrics.csv").is_file()
    assert (out_dir / "alias_selection.json").is_file()
    assert (pred_dir / "fold8__best_single__referral.npz").is_file()
    assert (pred_dir / "fold9__I+II__referral.npz").is_file()
    assert (pred_dir / "fold9__all__referral.npz").is_file()

    # Compatible with 06_summarise.py -> diagnosis.csv and gap.csv (keep repo clean)
    from medrescope.config import DEFAULT_CONFIG
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "base.yaml").write_text(DEFAULT_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(sum_mod, "ROOT", tmp_path)
    rc_sum = sum_mod.main()
    assert rc_sum == 0
    res_dir = tmp_path / "results" / "summary"
    diag = pd.read_csv(res_dir / "diagnosis.csv")
    gap = pd.read_csv(res_dir / "gap.csv")
    assert "referral" in set(diag["task"])
    assert "fold9" in set(gap["cohort"])
