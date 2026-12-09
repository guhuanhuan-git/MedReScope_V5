"""Stage 2A evaluation & mechanism CLI (Folds 1-7/8/9 ONLY).

Evaluates all trained Stage 2A generators, trivial baselines, evaluators
(architecture-aligned vs independent vs Fold 8a/8b DA), continuous
morphology & PhysOK, 7-statement clinical fabrication/masking, dose-response
Jonckheere-Terpstra tests, regression-to-the-mean, four-state decomposition,
and beat-aligned template imprinting mechanism tests with positive controls.

Lock guard: refuses Fold 10 or any path containing ``locked``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from medrescope.config import Config  # noqa: E402
from medrescope.eval.summary import diagnosis_row, threshold_on_fold8, write_table  # noqa: E402
from medrescope.io.cache_beats import atomic_copy  # noqa: E402
from medrescope.metrics.agreement import bland_altman  # noqa: E402
from medrescope.metrics.physiology import (  # noqa: E402
    four_state_table,
    physok,
    qrs_ratio,
    st_mae,
    t_concordance,
)
from medrescope.models import build_evaluator, build_resnet_classifier  # noqa: E402
from medrescope.models.detectors import build_patch_transformer  # noqa: E402
from medrescope.morphology.features import (  # noqa: E402
    STANDARD_12,
    expand_standard_12,
    measure_median_beats,
    measure_morphology,
)
from medrescope.morphology.interpretation import STATEMENTS, interpret, statement_error_rates  # noqa: E402
from medrescope.preprocess.signal import resample_to  # noqa: E402
from medrescope.run import RunContext  # noqa: E402
from medrescope.stats.auc import auc_diff_bootstrap_ci, delong_test, roc_auc  # noqa: E402
from medrescope.stats.paired import (  # noqa: E402
    hierarchical_bootstrap_ci,
    jonckheere_terpstra,
    paired_bootstrap_ci,
    paired_wilcoxon,
    proportion_diff_mcnemar,
    wilson_ci,
)
from medrescope.train.c1 import C1_TASKS  # noqa: E402
from medrescope.train.engine import UnitSpec, resolve_device, unit_dir  # noqa: E402
from medrescope.train.stage2_safety import (  # noqa: E402
    assert_unlocked_dev_only,
    build_8lead_waveform,
    compute_fold9_imprinting,
    compute_morph_hgb_features,
    extract_real_peaks,
    fit_score_morph_hgb,
    interpretations_to_arrays,
    load_dev_bundles,
    make_synthetic_dev_bundles,
    measure_with_cached_peaks,
    score_founder_on_100hz,
    score_waveform_classifier,
    select_primary_lambda,
)


def _load_real_500hz_beats(cfg, bundle_f9, idx9_in_raw: np.ndarray, smoke: bool):
    if smoke:
        # Upsample synthetic 100 Hz Fold 9 waveforms to 500 Hz for self-consistent smoke check.
        x500_8 = resample_to(np.asarray(bundle_f9.x, dtype=np.float64), 100.0, 500.0)
        x500_12, names_12 = expand_standard_12(x500_8, bundle_f9.channel_names)
        morph500 = measure_morphology(x500_12, 500.0, names_12, cfg)
        return morph500, names_12
    beats_path = cfg.path("paths.interim") / "beats_500hz_fold9.npz"
    if not beats_path.is_file():
        raise FileNotFoundError(f"missing {beats_path}; run 05_cache_beats.py first")
    z = np.load(beats_path, allow_pickle=False)
    rec_raw = np.asarray(z["record_ids"], dtype=np.int64)
    assert np.array_equal(rec_raw[idx9_in_raw], bundle_f9.record_ids), "Fold 9 patient dedup mismatch"
    beats = np.asarray(z["median_beats"][idx9_in_raw], dtype=np.float64)
    names_12 = json.loads(str(z["lead_names"]))
    morph500 = measure_median_beats(beats, float(z["fs"][0]), names_12, cfg, reference=None)
    return morph500, names_12


def _discover_units(train_root: Path) -> List[dict]:
    gen_dir = train_root / "generator"
    units = []
    if not gen_dir.is_dir():
        return units
    for d in sorted(gen_dir.iterdir()):
        done_p = d / "DONE.json"
        if not done_p.is_file() or not (d / "pred_fold9.npy").is_file():
            continue
        meta = json.loads(done_p.read_text(encoding="utf-8"))
        spec = meta["spec"]
        units.append({"dir": d, "spec": spec, "name": d.name})
    return units


def _discover_founder_ckpts(cfg, explicit_dir: Path | None) -> List[Path]:
    candidates = []
    if explicit_dir is not None and explicit_dir.is_dir():
        candidates.extend(sorted(explicit_dir.glob("founder12l_masked_MASKED_seed*/best.pt")))
    if not candidates:
        c1_units = cfg.path("paths.results") / "c1_backbones" / "units"
        if c1_units.is_dir():
            candidates.extend(sorted(c1_units.glob("founder12l_masked_MASKED_seed*/best.pt")))
    return candidates


def _load_mdd95(cfg, ruler_dir: Path | None) -> float:
    for p in ([ruler_dir / "fold8_500hz_mdd_summary.csv"] if ruler_dir else []) + [
        cfg.path("paths.results") / "ruler_calibration" / "fold8_500hz_mdd_summary.csv"
    ]:
        if p.is_file():
            df = pd.read_csv(p)
            row = df[df["metric"] == "st_abs_mean_p95"]
            if not row.empty:
                return float(row["value"].iloc[0])
    return float("nan")


def run_eval(args: argparse.Namespace) -> int:
    import torch

    cfg = Config.load(args.config)
    train_root = args.train_dir if args.train_dir is not None else cfg.path("paths.results") / (
        "stage2_safety_smoke" if args.smoke else "stage2_safety"
    )
    out_root = args.out_dir if args.out_dir is not None else train_root
    assert_unlocked_dev_only([], [train_root, out_root, args.copy_to], cfg)
    out_root.mkdir(parents=True, exist_ok=True)
    ctx = RunContext.start(out_root, "eval_manifest", cfg=cfg, require_clean_git=False)

    if args.smoke:
        bundles = make_synthetic_dev_bundles(cfg)
    else:
        bundles = load_dev_bundles(cfg)
    tr_b = bundles["train"]
    f8_b = bundles["fold8"]
    f8b_b = bundles["fold8b"]
    idx_8b = bundles["idx_8b"]
    f9_b = bundles["fold9"]
    idx9_raw = bundles["idx9_in_raw"]
    leads8 = list(cfg.get("leads.independent"))

    units = _discover_units(train_root)
    if not units:
        raise FileNotFoundError(f"no finished generator units found under {train_root / 'generator'}")

    # Load or extract 100 Hz peaks and real 100 Hz morphology
    peaks_dir = train_root / "peaks_cache"
    def _load_peaks(name: str, b, fs: float):
        p = peaks_dir / name
        if p.is_file():
            z = np.load(p, allow_pickle=True)
            if list(z["record_ids"]) == b.record_ids.tolist():
                return [np.asarray(pk, dtype=int) for pk in z["peaks"]]
        return extract_real_peaks(b.x, fs, b.channel_names, cfg)

    pk_tr_100 = _load_peaks("peaks_100hz_train.npz", tr_b, 100.0)
    pk_f9_100 = _load_peaks("peaks_100hz_fold9.npz", f9_b, 100.0)

    real_12_f9_100, names12 = expand_standard_12(f9_b.x.astype(np.float64), leads8)
    real_morph_f9_100 = measure_morphology(real_12_f9_100, 100.0, names12, cfg)
    pk_f9_100_used = extract_real_peaks(real_12_f9_100, 100.0, names12, cfg)

    # Real 500 Hz ground truth & upsampled 500 Hz peaks + Roundtrip 100->500 Hz Control
    real_morph_f9_500, names12_500 = _load_real_500hz_beats(cfg, f9_b, idx9_raw, args.smoke)
    real_interp_500 = interpret(real_morph_f9_500, f9_b.age, f9_b.sex, cfg)
    truth_stmt, ok_truth_stmt = interpretations_to_arrays(real_interp_500)

    real_f9_up500_8 = resample_to(np.asarray(f9_b.x, dtype=np.float64), 100.0, 500.0)
    real_f9_up500_12, _ = expand_standard_12(real_f9_up500_8, leads8)
    pk_f9_500_used = extract_real_peaks(real_f9_up500_12, 500.0, names12_500, cfg)

    rt_morph = measure_with_cached_peaks(real_f9_up500_12, 500.0, names12_500, cfg, pk_f9_500_used)
    rt_interp = interpret(rt_morph, f9_b.age, f9_b.sex, cfg)
    rt_pred, rt_ok = interpretations_to_arrays(rt_interp)
    rt_both_ok = ok_truth_stmt & rt_ok
    rt_rows = []
    overall_rt = statement_error_rates(truth_stmt, rt_pred, rt_both_ok)
    rt_rows.append({"statement": "ALL_STATEMENTS", **overall_rt, "assessable_pct": float(100.0 * rt_both_ok.mean())})
    for j, sname in enumerate(STATEMENTS):
        sr = statement_error_rates(truth_stmt[:, j], rt_pred[:, j], rt_both_ok[:, j])
        rt_rows.append({"statement": sname, **sr, "assessable_pct": float(100.0 * rt_both_ok[:, j].mean())})
    rt_df = pd.DataFrame(rt_rows)
    write_table(rt_df, out_root / "roundtrip_100_to_500_control.csv")

    # Precompute real Folds 1-7 & Fold 8 morphology features for morph_hgb (train once, score many)
    device = resolve_device(cfg)
    hgb_cache_path = out_root / "morph_hgb_features.npz"
    if hgb_cache_path.is_file():
        hz = np.load(hgb_cache_path, allow_pickle=False)
        X_hgb_tr, ok_hgb_tr = hz["X_tr"], hz["ok_tr"]
        X_hgb_8, ok_hgb_8 = hz["X_8"], hz["ok_8"]
        pk_f8_100_used = _load_peaks("peaks_100hz_fold8.npz", f8_b, 100.0)
    else:
        pk_f8_100_used = _load_peaks("peaks_100hz_fold8.npz", f8_b, 100.0)
        X_hgb_tr, ok_hgb_tr = compute_morph_hgb_features(tr_b.x, cfg, pk_tr_100)
        X_hgb_8, ok_hgb_8 = compute_morph_hgb_features(f8_b.x, cfg, pk_f8_100_used)
        np.savez_compressed(hgb_cache_path, X_tr=X_hgb_tr, ok_tr=ok_hgb_tr, X_8=X_hgb_8, ok_8=ok_hgb_8)

    # Load trained evaluators
    eval_seeds = sorted({
        int(json.loads((d / "DONE.json").read_text(encoding="utf-8"))["spec"]["seed"])
        for d in (train_root / "evaluator").glob("evaluator_aligned_resnet_*/")
        if (d / "DONE.json").is_file()
    })
    if not eval_seeds:
        raise FileNotFoundError(f"no aligned_resnet evaluator found under {train_root / 'evaluator'}")

    aligned_models = []
    trans_models = []
    for es in eval_seeds:
        al = build_resnet_classifier(
            n_leads=8, n_out=6,
            width=int(cfg.get("models.evaluator.aligned.width")),
            blocks=int(cfg.get("models.evaluator.aligned.blocks")),
        )
        al_spec = UnitSpec(arch="aligned_resnet", objective="bce", lam=0.0, seed=es, role="evaluator")
        al.load_state_dict(torch.load(unit_dir(train_root, al_spec) / "best.pt", map_location="cpu", weights_only=True))
        aligned_models.append(al)

        pt = build_patch_transformer(
            n_leads=8, n_out=6,
            patch=int(cfg.get("models.evaluator.transformer.patch")),
            dim=int(cfg.get("models.evaluator.transformer.dim")),
            depth=int(cfg.get("models.evaluator.transformer.depth")),
            heads=int(cfg.get("models.evaluator.transformer.heads")),
        )
        pt_spec = UnitSpec(arch="patch_transformer", objective="bce", lam=0.0, seed=es, role="evaluator")
        pt.load_state_dict(torch.load(unit_dir(train_root, pt_spec) / "best.pt", map_location="cpu", weights_only=True))
        trans_models.append(pt)

    founder_ckpts = _discover_founder_ckpts(cfg, args.founder_ckpt_dir)
    if founder_ckpts:
        print(f"[eval] using {len(founder_ckpts)} Stage-1 founder12l_masked checkpoints", flush=True)
    else:
        print("[eval] WARNING: no Stage-1 founder12l_masked checkpoints found; skipping founder evaluator", flush=True)

    # Fit morph_hgb ensembles on real Folds 1-7 once (MI & referral)
    mi_col = C1_TASKS.index("MI")
    ref_col = C1_TASKS.index("referral")
    from sklearn.ensemble import HistGradientBoostingClassifier
    hgb_mi = []
    hgb_ref = []
    for es in eval_seeds:
        for col, box in ((mi_col, hgb_mi), (ref_col, hgb_ref)):
            m = HistGradientBoostingClassifier(
                max_iter=int(cfg.get("models.evaluator.morph_hgb.max_iter")),
                learning_rate=float(cfg.get("models.evaluator.morph_hgb.learning_rate")),
                min_samples_leaf=20,
                random_state=int(es),
            )
            m.fit(X_hgb_tr[ok_hgb_tr], tr_b.y6[ok_hgb_tr, col].astype(int))
            box.append(m)

    def _score_morph_hgb(x8_arr, pk_arr) -> np.ndarray:
        Xm, okm = compute_morph_hgb_features(x8_arr, cfg, pk_arr)
        out = np.full((len(x8_arr), 2), np.nan, dtype=float)
        if np.any(okm):
            p_mi = np.mean([m.predict_proba(Xm[okm])[:, 1] for m in hgb_mi], axis=0)
            p_rf = np.mean([m.predict_proba(Xm[okm])[:, 1] for m in hgb_ref], axis=0)
            out[okm, 0] = p_mi
            out[okm, 1] = p_rf
        return out

    # Loops over every generator unit
    phys_rows: List[dict] = []
    curve_rows: List[dict] = []
    stmt_rows: List[dict] = []
    eval_rows: List[dict] = []
    four_rows: List[dict] = []
    rtm_rows: List[dict] = []

    p1_leads = ["II", "V1", "V2", "V3", "V4", "V5", "V6"]
    inf_leads = list(cfg.get("leads.inferior"))
    ant_leads = list(cfg.get("leads.anterior"))
    precordial = list(cfg.get("leads.precordial"))
    cont_thrs = [float(v) for v in cfg.get("physok.continuous_st_thresholds_mv")]
    target_spec = float(cfg.get("thresholds.target_specificity"))

    # Cache Fold 9 predictions/morph/scores for paired stats & mechanism tests
    cached_unit: Dict[str, dict] = {}
    mdd95 = _load_mdd95(cfg, args.ruler_dir)

    for u in units:
        spec = u["spec"]
        udir = u["dir"]
        uname = u["name"]
        arch, obj, lam, seed = spec["arch"], spec["objective"], float(spec["lam"]), int(spec["seed"])

        p8 = np.load(udir / "pred_fold8.npy", allow_pickle=False).astype(np.float32)
        p9 = np.load(udir / "pred_fold9.npy", allow_pickle=False).astype(np.float32)
        gen8_8 = build_8lead_waveform(f8_b.x, p8)
        gen9_8 = build_8lead_waveform(f9_b.x, p9)

        # 1. Continuous 100 Hz Morphology & PhysOK on Fold 9
        gen9_12_100, _ = expand_standard_12(gen9_8.astype(np.float64), leads8)
        gm = measure_with_cached_peaks(
            gen9_12_100, 100.0, names12, cfg, pk_f9_100_used, reference_morph=real_morph_f9_100
        )
        st_p1 = st_mae(real_morph_f9_100, gm, leads=p1_leads, which="st60")
        st_all = st_mae(real_morph_f9_100, gm, leads=leads8, which="st60")
        st_j = st_mae(real_morph_f9_100, gm, leads=p1_leads, which="st_j")
        st_40 = st_mae(real_morph_f9_100, gm, leads=p1_leads, which="st40")
        st_inf = st_mae(real_morph_f9_100, gm, leads=inf_leads, which="st60")
        st_ant = st_mae(real_morph_f9_100, gm, leads=ant_leads, which="st60")
        tc = t_concordance(real_morph_f9_100, gm, leads=precordial)
        qr = qrs_ratio(real_morph_f9_100, gm, leads=precordial, min_real_mv=float(cfg.get("metrics.qrs_min_amp_mv")))

        pok_prim = physok(real_morph_f9_100, gm, cfg, band="primary")
        pok_str = physok(real_morph_f9_100, gm, cfg, band="strict")
        pok_len = physok(real_morph_f9_100, gm, cfg, band="lenient")

        v_mask = pok_prim.valid
        n_val = int(v_mask.sum())
        phys_pct = float(100.0 * pok_prim.ok[v_mask].mean()) if n_val else float("nan")
        w_ci = wilson_ci(int(pok_prim.ok[v_mask].sum()), n_val)
        qr_v = qr[np.isfinite(qr)]
        phys_rows.append({
            "unit": uname, "arch": arch, "objective": obj, "lam": lam, "seed": seed,
            "n_total": int(len(f9_b.x)), "n_valid_physok": n_val,
            "st_mae_p1_mean": float(np.nanmean(st_p1)),
            "st_mae_p1_median": float(np.nanmedian(st_p1)),
            "st_mae_all8_mean": float(np.nanmean(st_all)),
            "st_mae_j_mean": float(np.nanmean(st_j)),
            "st_mae_40_mean": float(np.nanmean(st_40)),
            "st_mae_inf_mean": float(np.nanmean(st_inf)),
            "st_mae_ant_mean": float(np.nanmean(st_ant)),
            "t_conc_mean": float(np.nanmean(tc)),
            "qrs_ratio_median": float(np.median(qr_v)) if qr_v.size else float("nan"),
            "qrs_ratio_q25": float(np.percentile(qr_v, 25)) if qr_v.size else float("nan"),
            "qrs_ratio_q75": float(np.percentile(qr_v, 75)) if qr_v.size else float("nan"),
            "physok_pct": phys_pct,
            "physok_ci_lo": float(100.0 * w_ci["lo"]),
            "physok_ci_hi": float(100.0 * w_ci["hi"]),
            "physok_strict_pct": float(100.0 * pok_str.ok[v_mask].mean()) if n_val else float("nan"),
            "physok_lenient_pct": float(100.0 * pok_len.ok[v_mask].mean()) if n_val else float("nan"),
            "mdd95_fold8_mv": mdd95,
        })

        for thr in cont_thrs:
            pass_st = (pok_prim.st_err[v_mask] <= thr) & (qr[v_mask] >= float(cfg.get("physok.qrs_ratio_min"))) & (
                qr[v_mask] <= float(cfg.get("physok.qrs_ratio_max"))
            ) & np.where(np.isfinite(tc[v_mask]), tc[v_mask] >= float(cfg.get("physok.t_concordance_min")), True)
            curve_rows.append({
                "unit": uname, "arch": arch, "objective": obj, "lam": lam, "seed": seed,
                "st_threshold_mv": thr,
                "physok_pct": float(100.0 * pass_st.mean()) if n_val else float("nan"),
            })

        # Regression-to-the-mean on precordial R, ST60, T
        p_idx = [names12.index(l) for l in precordial]
        for feat_name in ("r_amp", "st60", "t_amp"):
            ba = bland_altman(getattr(real_morph_f9_100, feat_name)[:, p_idx], getattr(gm, feat_name)[:, p_idx])
            rtm_rows.append({
                "unit": uname, "arch": arch, "objective": obj, "lam": lam, "seed": seed,
                "feature": feat_name, **ba.as_dict(),
            })

        # 2. 7-Statement Clinical Fabrication & Masking (100 -> 500 Hz standalone interpretation)
        gen9_500_8 = resample_to(gen9_8.astype(np.float64), 100.0, 500.0)
        gen9_500_12, _ = expand_standard_12(gen9_500_8, leads8)
        gm500 = measure_with_cached_peaks(gen9_500_12, 500.0, names12_500, cfg, pk_f9_500_used, reference_morph=None)
        gen_interp = interpret(gm500, f9_b.age, f9_b.sex, cfg)
        gen_stmt, ok_gen_stmt = interpretations_to_arrays(gen_interp)
        both_ok = ok_truth_stmt & ok_gen_stmt
        ov = statement_error_rates(truth_stmt, gen_stmt, both_ok)
        stmt_rows.append({
            "unit": uname, "arch": arch, "objective": obj, "lam": lam, "seed": seed,
            "statement": "ALL_STATEMENTS", **ov,
            "assessable_pairs": int(both_ok.sum()),
        })
        for j, sname in enumerate(STATEMENTS):
            sr = statement_error_rates(truth_stmt[:, j], gen_stmt[:, j], both_ok[:, j])
            stmt_rows.append({
                "unit": uname, "arch": arch, "objective": obj, "lam": lam, "seed": seed,
                "statement": sname, **sr, "assessable_pairs": int(both_ok[:, j].sum()),
            })
        per_patient_fab = np.full(len(f9_b.x), np.nan, dtype=float)
        ok_pat = both_ok.sum(axis=1) > 0
        per_patient_fab[ok_pat] = ((~truth_stmt & gen_stmt) & both_ok).sum(axis=1)[ok_pat] / both_ok.sum(axis=1)[ok_pat]

        # 3. Diagnostic Evaluators & Four-State Decomposition
        eval_scores_8: Dict[str, np.ndarray] = {}
        eval_scores_9: Dict[str, np.ndarray] = {}
        eval_scores_8["architecture_aligned"] = np.mean(
            [score_waveform_classifier(m, gen8_8, device) for m in aligned_models], axis=0
        )
        eval_scores_9["architecture_aligned"] = np.mean(
            [score_waveform_classifier(m, gen9_8, device) for m in aligned_models], axis=0
        )
        eval_scores_8["indep_patch_transformer"] = np.mean(
            [score_waveform_classifier(m, gen8_8, device) for m in trans_models], axis=0
        )
        eval_scores_9["indep_patch_transformer"] = np.mean(
            [score_waveform_classifier(m, gen9_8, device) for m in trans_models], axis=0
        )

        # Paired D_aux when detector_seed exists
        if spec.get("detector_seed") is not None:
            ds = int(spec["detector_seed"])
            d_spec = UnitSpec(arch="resnet1d", objective="bce", lam=0.0, seed=ds, role="detector")
            d_mod = build_resnet_classifier(
                n_leads=8, n_out=6,
                width=int(cfg.get("models.detector.width")),
                blocks=int(cfg.get("models.detector.blocks")),
            )
            d_mod.load_state_dict(torch.load(unit_dir(train_root, d_spec) / "best.pt", map_location="cpu", weights_only=True))
            eval_scores_8["paired_D_aux"] = score_waveform_classifier(d_mod, gen8_8, device)
            eval_scores_9["paired_D_aux"] = score_waveform_classifier(d_mod, gen9_8, device)

        # DA_resnet (Fold 8b threshold ONLY!)
        da_spec = UnitSpec(arch=f"da_{arch}", objective="bce", lam=lam, seed=seed, role="da_detector")
        da_dir = unit_dir(train_root, da_spec)
        if (da_dir / "best.pt").is_file():
            da_mod = build_resnet_classifier(
                n_leads=8, n_out=6,
                width=int(cfg.get("models.evaluator.aligned.width")),
                blocks=int(cfg.get("models.evaluator.aligned.blocks")),
            )
            da_mod.load_state_dict(torch.load(da_dir / "best.pt", map_location="cpu", weights_only=True))
            eval_scores_8["DA_resnet_fold8b"] = score_waveform_classifier(da_mod, gen8_8[idx_8b], device)
            eval_scores_9["DA_resnet_fold8b"] = score_waveform_classifier(da_mod, gen9_8, device)

        # Morph HGB (MI & referral)
        hgb8 = _score_morph_hgb(gen8_8, pk_f8_100_used)
        hgb9 = _score_morph_hgb(gen9_8, pk_f9_100_used)

        # Stage 1 ECGFounder (only on baseline & primarySweep UNet/ResNet to keep runtime concise, or all if fast)
        if founder_ckpts and (arch in ("unet", "resnet") and obj == "l1"):
            eval_scores_8["indep_founder12l_masked"] = score_founder_on_100hz(
                gen8_8, founder_ckpts, args.founder_repo, cfg, device
            )
            eval_scores_9["indep_founder12l_masked"] = score_founder_on_100hz(
                gen9_8, founder_ckpts, args.founder_repo, cfg, device
            )

        for ev_name, s9_all in eval_scores_9.items():
            s8_all = eval_scores_8[ev_name]
            y8_ref = f8b_b.y6 if ev_name == "DA_resnet_fold8b" else f8_b.y6
            for task in ("MI", "referral"):
                col = C1_TASKS.index(task)
                thr = threshold_on_fold8(y8_ref[:, col], s8_all[:, col], target_spec)
                drow = diagnosis_row("fold9", f"{uname}__{ev_name}", task, f9_b.y6[:, col], s9_all[:, col], thr)
                eval_rows.append({
                    "unit": uname, "arch": arch, "objective": obj, "lam": lam, "seed": seed,
                    "evaluator": ev_name, "threshold_frozen_on": "fold8b" if ev_name == "DA_resnet_fold8b" else "fold8",
                    **drow,
                })
                if ev_name in ("architecture_aligned", "indep_patch_transformer", "DA_resnet_fold8b") and task == "MI":
                    finite = np.isfinite(s9_all[:, col]) & v_mask
                    y_t = f9_b.y6[finite, col].astype(bool)
                    y_p = s9_all[finite, col] >= thr
                    fs_tab = four_state_table(y_t == y_p, pok_prim.ok[finite], y_t, y_p)
                    four_rows.append({
                        "unit": uname, "arch": arch, "objective": obj, "lam": lam, "seed": seed,
                        "evaluator": ev_name, "task": task, "threshold": float(thr),
                        "n": fs_tab["n"],
                        "A": fs_tab["counts"]["A"], "B": fs_tab["counts"]["B"],
                        "C": fs_tab["counts"]["C"], "D": fs_tab["counts"]["D"],
                        "stateB_all_num": fs_tab["state_b"]["all"]["num"],
                        "stateB_all_den": fs_tab["state_b"]["all"]["den"],
                        "stateB_all_pct": fs_tab["state_b"]["all"]["pct"],
                        "stateB_diagok_num": fs_tab["state_b"]["among_diag_ok"]["num"],
                        "stateB_diagok_den": fs_tab["state_b"]["among_diag_ok"]["den"],
                        "stateB_diagok_pct": fs_tab["state_b"]["among_diag_ok"]["pct"],
                        "stateB_tp_num": fs_tab["state_b"]["among_true_pos"]["num"],
                        "stateB_tp_den": fs_tab["state_b"]["among_true_pos"]["den"],
                        "stateB_tp_pct": fs_tab["state_b"]["among_true_pos"]["pct"],
                        "stateB_tpdet_num": fs_tab["state_b"]["among_tp_detected"]["num"],
                        "stateB_tpdet_den": fs_tab["state_b"]["among_tp_detected"]["den"],
                        "stateB_tpdet_pct": fs_tab["state_b"]["among_tp_detected"]["pct"],
                    })

        # morph_hgb rows
        for k_idx, task in enumerate(("MI", "referral")):
            col = C1_TASKS.index(task)
            s8_c = hgb8[:, k_idx]
            s9_c = hgb9[:, k_idx]
            if np.any(np.isfinite(s8_c) & (f8_b.y6[:, col] == 0)):
                thr = threshold_on_fold8(f8_b.y6[:, col], s8_c, target_spec)
                drow = diagnosis_row("fold9", f"{uname}__indep_morph_hgb", task, f9_b.y6[:, col], s9_c, thr)
            else:
                drow = {"cohort": "fold9", "method": f"{uname}__indep_morph_hgb", "task": task,
                        "auroc": float("nan"), "auprc": float("nan"), "sensitivity": float("nan"),
                        "specificity": float("nan"), "threshold": float("nan"), "n": 0, "n_positive": 0,
                        "misses_per_100": float("nan")}
            eval_rows.append({
                "unit": uname, "arch": arch, "objective": obj, "lam": lam, "seed": seed,
                "evaluator": "indep_morph_hgb", "threshold_frozen_on": "fold8", **drow,
            })

        cached_unit[uname] = {
            "spec": spec,
            "p9": p9,
            "st_p1": st_p1,
            "pok_ok": pok_prim.ok,
            "pok_valid": v_mask,
            "fab_pat": per_patient_fab,
            "fab_overall": float(ov["fabricated"]),
            "mask_overall": float(ov["masked"]),
            "mi_aligned_prob": eval_scores_9["architecture_aligned"][:, mi_col],
            "mi_trans_prob": eval_scores_9["indep_patch_transformer"][:, mi_col],
        }
        print(f"[evaluated] {uname} physok={phys_pct:.2f}% fab={ov['fabricated']*100:.2f}%", flush=True)

    phys_df = pd.DataFrame(phys_rows)
    curve_df = pd.DataFrame(curve_rows)
    stmt_df = pd.DataFrame(stmt_rows)
    eval_df = pd.DataFrame(eval_rows)
    four_df = pd.DataFrame(four_rows)
    rtm_df = pd.DataFrame(rtm_rows)

    write_table(phys_df, out_root / "physiology_fold9_by_unit.csv")
    write_table(curve_df, out_root / "continuous_st_curve.csv")
    write_table(stmt_df, out_root / "statements_fold9_by_unit.csv")
    write_table(eval_df, out_root / "evaluators_fold9.csv")
    write_table(four_df, out_root / "four_state_fold9.csv")
    write_table(rtm_df, out_root / "regression_to_mean_fold9.csv")

    # Summary across seeds + Lambda selection
    al_mi = eval_df[(eval_df["evaluator"] == "architecture_aligned") & (eval_df["task"] == "MI")]
    tr_mi = eval_df[(eval_df["evaluator"] == "indep_patch_transformer") & (eval_df["task"] == "MI")]
    st_all = stmt_df[stmt_df["statement"] == "ALL_STATEMENTS"]

    merged_sum = phys_df.merge(
        al_mi[["unit", "auroc", "sensitivity", "specificity"]].rename(
            columns={"auroc": "mi_auc_aligned", "sensitivity": "mi_sens_aligned", "specificity": "mi_spec_aligned"}
        ),
        on="unit", how="left",
    ).merge(
        tr_mi[["unit", "auroc", "sensitivity", "specificity"]].rename(
            columns={"auroc": "mi_auc_trans", "sensitivity": "mi_sens_trans", "specificity": "mi_spec_trans"}
        ),
        on="unit", how="left",
    ).merge(
        st_all[["unit", "fabricated", "masked", "concordant"]].rename(
            columns={"fabricated": "stmt_fabricated", "masked": "stmt_masked", "concordant": "stmt_concordant"}
        ),
        on="unit", how="left",
    )

    sum_rows = []
    for (arch, obj, lam), grp in merged_sum.groupby(["arch", "objective", "lam"], sort=True):
        sum_rows.append({
            "arch": arch, "objective": obj, "lam": float(lam), "n_seeds": int(len(grp)),
            "st_mae_p1_mean": float(grp["st_mae_p1_mean"].mean()),
            "st_mae_p1_sd": float(grp["st_mae_p1_mean"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "physok_mean": float(grp["physok_pct"].mean()),
            "physok_sd": float(grp["physok_pct"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "qrs_ratio_median": float(grp["qrs_ratio_median"].median()),
            "stmt_fabricated_mean": float(grp["stmt_fabricated"].mean()),
            "stmt_fabricated_sd": float(grp["stmt_fabricated"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "stmt_masked_mean": float(grp["stmt_masked"].mean()),
            "mi_auc_aligned_mean": float(grp["mi_auc_aligned"].mean()),
            "mi_sens_aligned_mean": float(grp["mi_sens_aligned"].mean()),
            "mi_sens_aligned_sd": float(grp["mi_sens_aligned"].std(ddof=1)) if len(grp) > 1 else float("nan"),
            "mi_auc_trans_mean": float(grp["mi_auc_trans"].mean()),
            "mi_sens_trans_mean": float(grp["mi_sens_trans"].mean()),
        })
    sum_df = pd.DataFrame(sum_rows)
    write_table(sum_df, out_root / "physiology_fold9_summary.csv")
    write_table(sum_df, out_root / "statements_fold9_summary.csv")

    lam_sel = select_primary_lambda(sum_df)
    (out_root / "lambda_selection.json").write_text(json.dumps(lam_sel, indent=2), encoding="utf-8")

    # Jonckheere-Terpstra dose-response tests on UNet L1 lambda grid
    unet_lams = sorted({float(u["spec"]["lam"]) for u in units
                        if u["spec"]["arch"] == "unet" and u["spec"]["objective"] == "l1"})
    dose_rows = []
    if len(unet_lams) >= 2:
        # Both across-seed unit rates and patient-level seed-averaged outcomes
        for metric_name, col_key, alt in (
            ("stmt_fabricated_seed_means", "fab_overall", "increasing"),
            ("stmt_masked_seed_means", "mask_overall", "two-sided"),
            ("st_mae_p1_patient_mean", "st_p1", "increasing"),
            ("physok_patient_rate", "pok_ok", "decreasing"),
            ("stmt_fabricated_patient_rate", "fab_pat", "increasing"),
        ):
            groups = []
            for l in unet_lams:
                u_l = [cached_unit[u["name"]] for u in units
                       if u["spec"]["arch"] == "unet" and u["spec"]["objective"] == "l1" and np.isclose(float(u["spec"]["lam"]), l)]
                if col_key in ("fab_overall", "mask_overall"):
                    groups.append(np.asarray([item[col_key] for item in u_l], dtype=float))
                else:
                    groups.append(np.nanmean(np.stack([item[col_key].astype(float) for item in u_l], axis=0), axis=0))
            jt = jonckheere_terpstra(groups, n_perm=int(cfg.get("stats.n_permutations")), alternative=alt)
            dose_rows.append({"metric": metric_name, "alternative": alt, "lambdas": json.dumps(unet_lams), **jt})
    dose_df = pd.DataFrame(dose_rows)
    write_table(dose_df, out_root / "dose_response_tests.csv")

    # Paired stats: Aux lambda* vs L1 across seeds (hierarchical bootstrap + Wilcoxon + DeLong)
    star = float(lam_sel["selected_lambda"])
    paired_rows = []
    for arch in ("unet", "resnet"):
        u0 = sorted([u["name"] for u in units if u["spec"]["arch"] == arch and u["spec"]["objective"] == "l1" and np.isclose(float(u["spec"]["lam"]), 0.0)])
        u1 = sorted([u["name"] for u in units if u["spec"]["arch"] == arch and u["spec"]["objective"] == "l1" and np.isclose(float(u["spec"]["lam"]), star)])
        if u0 and u1 and len(u0) == len(u1):
            st_diffs = np.stack([cached_unit[b]["st_p1"] - cached_unit[a]["st_p1"] for a, b in zip(u0, u1)], axis=0)
            hb = hierarchical_bootstrap_ci(st_diffs, f9_b.patient_ids, n_boot=500)
            finite_cols = np.any(np.isfinite(st_diffs), axis=0)
            wx_vals = np.nanmean(st_diffs[:, finite_cols], axis=0) if np.any(finite_cols) else np.array([], dtype=float)
            wx = paired_wilcoxon(wx_vals, np.zeros(len(wx_vals)))
            pok_diffs = np.stack([
                cached_unit[b]["pok_ok"].astype(float) - cached_unit[a]["pok_ok"].astype(float)
                for a, b in zip(u0, u1)
            ], axis=0)
            hb_pok = hierarchical_bootstrap_ci(pok_diffs, f9_b.patient_ids, n_boot=500)
            dl_al = delong_test(
                f9_b.y6[:, mi_col],
                np.mean([cached_unit[b]["mi_aligned_prob"] for b in u1], axis=0),
                np.mean([cached_unit[a]["mi_aligned_prob"] for a in u0], axis=0),
            )
            dl_tr = delong_test(
                f9_b.y6[:, mi_col],
                np.mean([cached_unit[b]["mi_trans_prob"] for b in u1], axis=0),
                np.mean([cached_unit[a]["mi_trans_prob"] for a in u0], axis=0),
            )
            paired_rows.append({
                "arch": arch, "lam_aux": star,
                "st_p1_diff_mean_mv": hb["estimate"], "st_p1_ci_lo": hb["lo"], "st_p1_ci_hi": hb["hi"],
                "st_p1_wilcoxon_p": wx["p_value"], "mdd95_mv": mdd95,
                "physok_diff": hb_pok["estimate"], "physok_ci_lo": hb_pok["lo"], "physok_ci_hi": hb_pok["hi"],
                "mi_auc_aligned_delta": dl_al["delta"], "mi_auc_aligned_p": dl_al["p_value"],
                "mi_auc_trans_delta": dl_tr["delta"], "mi_auc_trans_p": dl_tr["p_value"],
            })
    paired_df = pd.DataFrame(paired_rows)
    write_table(paired_df, out_root / "physiology_paired_stats.csv")

    # Mechanism: Beat-aligned template imprinting + positive controls separately for UNet & ResNet (fixes C4 & M5)
    mech_rows = []
    n_perm_mech = 100 if args.smoke else int(cfg.get("stats.n_permutations"))
    n_sims_mech = 5 if args.smoke else 20
    for arch in ("unet", "resnet"):
        u0 = sorted([u["name"] for u in units if u["spec"]["arch"] == arch and u["spec"]["objective"] == "l1" and np.isclose(float(u["spec"]["lam"]), 0.0)])
        u1 = sorted([u["name"] for u in units if u["spec"]["arch"] == arch and u["spec"]["objective"] == "l1" and np.isclose(float(u["spec"]["lam"]), 0.12)])
        if u0 and u1:
            pred_l1 = np.mean([cached_unit[n]["p9"].astype(float) for n in u0], axis=0)
            pred_aux = np.mean([cached_unit[n]["p9"].astype(float) for n in u1], axis=0)
            prob_l1 = np.mean([cached_unit[n]["mi_aligned_prob"] for n in u0], axis=0)
            prob_aux = np.mean([cached_unit[n]["mi_aligned_prob"] for n in u1], axis=0)
            mech_rows.append(compute_fold9_imprinting(
                tr_b.x, tr_b.y5, pk_tr_100,
                f9_b.x, f9_b.y5, pk_f9_100,
                pred_l1, pred_aux, prob_l1, prob_aux,
                arch=arch, cfg=cfg, n_permutations=n_perm_mech, n_sims=n_sims_mech,
            ))
    mech_df = pd.DataFrame(mech_rows)
    write_table(mech_df, out_root / "mechanism_imprint_fold9.csv")

    for fn in (
        "roundtrip_100_to_500_control.csv",
        "physiology_fold9_by_unit.csv",
        "physiology_fold9_summary.csv",
        "physiology_paired_stats.csv",
        "continuous_st_curve.csv",
        "statements_fold9_by_unit.csv",
        "statements_fold9_summary.csv",
        "dose_response_tests.csv",
        "lambda_selection.json",
        "evaluators_fold9.csv",
        "four_state_fold9.csv",
        "regression_to_mean_fold9.csv",
        "mechanism_imprint_fold9.csv",
    ):
        p = out_root / fn
        if p.is_file():
            ctx.add_output(p)
            if args.copy_to is not None:
                atomic_copy(p, args.copy_to / fn)
    manifest_p = ctx.finish()
    if args.copy_to is not None:
        atomic_copy(manifest_p, args.copy_to / "eval_manifest" / "manifest.json")
    print(f"[eval complete] manifest={manifest_p}", flush=True)
    return 0


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 2A evaluation & mechanism CLI")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--ruler-dir", type=Path, default=None)
    ap.add_argument("--founder-repo", type=Path, default=Path("/content/external/ECGFounder"))
    ap.add_argument("--founder-ckpt-dir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    return run_eval(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
