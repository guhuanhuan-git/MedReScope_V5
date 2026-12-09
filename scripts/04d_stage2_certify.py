"""Stage 2B CLI: 7-statement caching, conformal certification, and sequential escalation.

Strictly restricted to Folds 1-7 (train), Fold 8 (calibration & tau selection),
and Fold 9 (dev verification). Refuses Fold 10 or any path containing ``locked``.
Supports ``--smoke`` and ``--resume`` with atomic Drive persistence.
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
from medrescope.eval.summary import write_table  # noqa: E402
from medrescope.io.cache_beats import atomic_copy  # noqa: E402
from medrescope.models import build_resnet_classifier  # noqa: E402
from medrescope.models.leads import needs_referral  # noqa: E402
from medrescope.morphology.interpretation import STATEMENTS  # noqa: E402
from medrescope.run import RunContext  # noqa: E402
from medrescope.train.c1 import (  # noqa: E402
    LEAD_SET_INDEP,
    apply_indep_lead_mask,
    build_c1_backbone,
    is_c1_done,
    patient_dedup_indices,
    zscore_founder_tensor,
)
from medrescope.train.engine import resolve_device  # noqa: E402
from medrescope.train.stage2_certify import (  # noqa: E402
    cache_fold_statements,
    evaluate_certification_pair,
    evaluate_escalation_pipeline,
    train_masked_statement_classifier,
)
from medrescope.train.stage2_safety import (  # noqa: E402
    assert_unlocked_dev_only,
    load_dev_bundles,
    make_synthetic_dev_bundles,
)


def _sync_dir_files(src_dir: Path, dst_dir: Path | None, filenames: Sequence[str] | None = None) -> None:
    if dst_dir is None:
        return
    names = filenames if filenames is not None else [p.name for p in src_dir.iterdir() if p.is_file()]
    for fn in names:
        src = src_dir / fn
        if src.is_file():
            dst = dst_dir / fn
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                atomic_copy(src, dst)


def _load_statement_folds(cfg, folds: List[int]) -> dict:
    interim = cfg.path("paths.interim")
    assert_unlocked_dev_only(folds, [interim], cfg)
    parts = [np.load(interim / f"statements_500hz_fold{int(f)}.npz", allow_pickle=False) for f in folds]
    return {
        "truth": np.concatenate([p["truth"] for p in parts], axis=0),
        "assessable": np.concatenate([p["assessable"] for p in parts], axis=0),
        "record_ids": np.concatenate([p["record_ids"] for p in parts], axis=0),
        "patient_ids": np.concatenate([p["patient_ids"] for p in parts], axis=0),
        "y5": np.concatenate([p["y"] for p in parts], axis=0),
    }


def _load_c1_referral_probs(pred_dir: Path, method: str, cohort: str, target_rec_ids: np.ndarray) -> np.ndarray | None:
    p = pred_dir / f"{cohort}__{method}__referral.npz"
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=False)
    rec = np.asarray(z["record_ids"], dtype=np.int64)
    scores = np.asarray(z["scores"], dtype=float)
    if np.array_equal(rec, target_rec_ids):
        return scores
    pos = {int(r): i for i, r in enumerate(rec.tolist())}
    if not all(int(r) in pos for r in target_rec_ids.tolist()):
        return None
    return np.asarray([scores[pos[int(r)]] for r in target_rec_ids.tolist()], dtype=float)


def _synthetic_statements_from_bundles(bundles: dict) -> dict:
    # Deterministic proxy 7-statement labels for --smoke tests (class 1 -> STE, class 2 -> STD+Tinv).
    out = {}
    for key in ("train", "fold8", "fold9"):
        b = bundles[key]
        n = len(b.x)
        truth = np.zeros((n, len(STATEMENTS)), dtype=bool)
        ok = np.ones((n, len(STATEMENTS)), dtype=bool)
        truth[:, 0] = b.y5[:, 1].astype(bool)  # st_elevation
        truth[:, 1] = b.y5[:, 2].astype(bool)  # st_depression
        truth[:, 2] = b.y5[:, 2].astype(bool)  # t_wave_inversion
        ok[:, -1] = (np.arange(n) % 7) != 0   # test unassessable masking
        out[key] = {
            "truth": truth, "assessable": ok,
            "record_ids": b.record_ids, "patient_ids": b.patient_ids, "y5": b.y5,
        }
    return out


def run_certify(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    out_root = args.out_dir if args.out_dir is not None else cfg.path("paths.results") / (
        "stage2_certify_smoke" if args.smoke else "stage2_certify"
    )
    assert_unlocked_dev_only([], [out_root, args.copy_to], cfg)
    out_root.mkdir(parents=True, exist_ok=True)
    ctx = RunContext.start(out_root, "certify_manifest", cfg=cfg, require_clean_git=False)
    device = resolve_device(cfg)

    superclasses = list(cfg.get("labels.superclasses"))
    train_folds = [int(f) for f in cfg.get("splits.ptbxl.train_folds")]
    val_fold = int(cfg.get("splits.ptbxl.val_fold"))
    dev_fold = int(cfg.get("splits.ptbxl.dev_fold"))
    dev_folds = train_folds + [val_fold, dev_fold]

    if args.smoke:
        bundles = make_synthetic_dev_bundles(cfg)
        tr_b, f8_b, f9_b = bundles["train"], bundles["fold8"], bundles["fold9"]
        s_map = _synthetic_statements_from_bundles(bundles)
        truth_tr, ok_tr = s_map["train"]["truth"], s_map["train"]["assessable"]
        truth_8, ok_8 = s_map["fold8"]["truth"], s_map["fold8"]["assessable"]
        truth_9, ok_9 = s_map["fold9"]["truth"], s_map["fold9"]["assessable"]
        seeds = [11]
        models_to_run = ["resnet1d_stmt_mc"]
        mc_passes = 4
        ep_resnet, pat_resnet, bs_resnet = 2, 2, 16
        ep_founder, pat_founder, bs_founder = 2, 2, 16
    else:
        cache_copy = None if args.copy_interim_to is None else args.copy_interim_to
        cache_fold_statements(cfg, dev_folds, copy_to=cache_copy, resume=True)
        bundles = load_dev_bundles(cfg)
        tr_b, f8_b, f9_b = bundles["train"], bundles["fold8"], bundles["fold9"]
        idx8, idx9 = bundles["idx8_in_raw"], bundles["idx9_in_raw"]

        st_tr = _load_statement_folds(cfg, train_folds)
        st_8 = _load_statement_folds(cfg, [val_fold])
        st_9 = _load_statement_folds(cfg, [dev_fold])
        assert np.array_equal(st_tr["record_ids"], tr_b.record_ids)
        assert np.array_equal(st_8["record_ids"][idx8], f8_b.record_ids)
        assert np.array_equal(st_9["record_ids"][idx9], f9_b.record_ids)

        truth_tr, ok_tr = st_tr["truth"], st_tr["assessable"]
        truth_8, ok_8 = st_8["truth"][idx8], st_8["assessable"][idx8]
        truth_9, ok_9 = st_9["truth"][idx9], st_9["assessable"][idx9]
        seeds = list(args.seeds) if args.seeds else [int(s) for s in cfg.get("certify.seeds")]
        models_to_run = list(args.models)
        mc_passes = int(cfg.get("certify.posterior_samples"))
        ep_resnet = int(args.epochs) if args.epochs > 0 else 30
        pat_resnet = 6
        bs_resnet = int(cfg.get("training.batch_size"))
        ep_founder = int(args.epochs) if args.epochs > 0 else 12
        pat_founder = 4
        bs_founder = 32

    needs_ref8 = needs_referral(f8_b.y5, superclasses)
    needs_ref9 = needs_referral(f9_b.y5, superclasses)
    n_stmt = len(STATEMENTS)

    # Load ECGFounder 500 Hz filtered arrays if needed
    needs_founder = any(m.startswith("founder") for m in models_to_run)
    if needs_founder:
        fdir = cfg.path("paths.interim") / "founder_filtered"
        fx_tr = np.concatenate([
            np.asarray(np.load(fdir / f"founder_fold{f}.npy", mmap_mode="r"), dtype=np.float16)
            for f in train_folds
        ], axis=0)
        fx_8_all = np.load(fdir / f"founder_fold{val_fold}.npy", allow_pickle=False)
        fx_9_all = np.load(fdir / f"founder_fold{dev_fold}.npy", allow_pickle=False)
        fx_8 = fx_8_all[bundles["idx8_in_raw"]]
        fx_9 = fx_9_all[bundles["idx9_in_raw"]]

    # Train 7-statement probabilistic classifiers and aggregate seed predictions
    # Key: (model_name, lead_set) -> {"p8": list, "p9": list, "std8": list, "std9": list}
    agg: Dict[tuple[str, str], dict] = {}
    lead_sets_3 = list(cfg.get("certify.lead_order"))  # ["I", "I+II", "I+II+V2"]

    for mname in models_to_run:
        if mname == "founder1l_stmt":
            xtr, x8, x9 = fx_tr, fx_8, fx_9
            train_tf = lambda xi: zscore_founder_tensor(xi, "I")[:1]
            eval_tfs = {"I": lambda xb: zscore_founder_tensor(xb, "I")[:, :1, :]}
            for seed in seeds:
                u_dir = out_root / "units" / f"founder1l_stmt_I_seed{seed}"
                meta = {"model": mname, "lead_set": "I", "seed": int(seed), "ep": ep_founder}
                if args.resume and is_c1_done(u_dir, meta) and (u_dir / "pred_fold9.npz").is_file():
                    p8_d = dict(np.load(u_dir / "pred_fold8.npz", allow_pickle=False))
                    p9_d = dict(np.load(u_dir / "pred_fold9.npz", allow_pickle=False))
                else:
                    mod = build_c1_backbone("founder1l", len(f8_b.channel_names), n_stmt, cfg, device,
                                            founder_repo=args.founder_repo, founder_models=args.founder_models)
                    res = train_masked_statement_classifier(
                        mod, xtr, truth_tr, ok_tr, x8, truth_8, ok_8, x9, u_dir, meta,
                        seed=seed, device=device, max_epochs=ep_founder, patience=pat_founder,
                        min_delta=float(cfg.get("training.early_stopping.min_delta")),
                        batch_size=bs_founder, lr=1e-4, head_lr=1e-3,
                        weight_decay=float(cfg.get("training.weight_decay")),
                        amp=args.amp, train_transform=train_tf, eval_transforms=eval_tfs,
                    )
                    p8_d, p9_d = res["preds8"], res["preds9"]
                _sync_dir_files(u_dir, None if args.copy_to is None else args.copy_to / "units" / u_dir.name)
                slot = agg.setdefault(("founder1l_stmt", "I"), {"p8": [], "p9": [], "std8": [], "std9": []})
                slot["p8"].append(p8_d["I"])
                slot["p9"].append(p9_d["I"])

        elif mname == "founder12l_masked_stmt":
            xtr, x8, x9 = fx_tr, fx_8, fx_9
            mask_choices = tuple(LEAD_SET_INDEP.keys())
            rng_m = np.random.default_rng(seeds[0])
            train_tf = lambda xi: zscore_founder_tensor(xi, mask_choices[int(rng_m.integers(0, len(mask_choices)))])
            eval_tfs = {ls: (lambda xb, _ls=ls: zscore_founder_tensor(xb, _ls)) for ls in lead_sets_3 + ["all"]}
            for seed in seeds:
                u_dir = out_root / "units" / f"founder12l_masked_stmt_seed{seed}"
                meta = {"model": mname, "lead_set": "MASKED", "seed": int(seed), "ep": ep_founder}
                if args.resume and is_c1_done(u_dir, meta) and (u_dir / "pred_fold9.npz").is_file():
                    p8_d = dict(np.load(u_dir / "pred_fold8.npz", allow_pickle=False))
                    p9_d = dict(np.load(u_dir / "pred_fold9.npz", allow_pickle=False))
                else:
                    mod = build_c1_backbone("founder12l_masked", len(f8_b.channel_names), n_stmt, cfg, device,
                                            founder_repo=args.founder_repo, founder_models=args.founder_models)
                    res = train_masked_statement_classifier(
                        mod, xtr, truth_tr, ok_tr, x8, truth_8, ok_8, x9, u_dir, meta,
                        seed=seed, device=device, max_epochs=ep_founder, patience=pat_founder,
                        min_delta=float(cfg.get("training.early_stopping.min_delta")),
                        batch_size=bs_founder, lr=1e-4, head_lr=1e-3,
                        weight_decay=float(cfg.get("training.weight_decay")),
                        amp=args.amp, train_transform=train_tf, eval_transforms=eval_tfs,
                    )
                    p8_d, p9_d = res["preds8"], res["preds9"]
                _sync_dir_files(u_dir, None if args.copy_to is None else args.copy_to / "units" / u_dir.name)
                for ls in eval_tfs.keys():
                    slot = agg.setdefault(("founder12l_masked_stmt", ls), {"p8": [], "p9": [], "std8": [], "std9": []})
                    slot["p8"].append(p8_d[ls])
                    slot["p9"].append(p9_d[ls])

        elif mname == "resnet1d_stmt_mc":
            ch = f8_b.channel_names
            for ls in lead_sets_3:
                xtr = apply_indep_lead_mask(tr_b.x, ch, ls)
                x8 = apply_indep_lead_mask(f8_b.x, ch, ls)
                x9 = apply_indep_lead_mask(f9_b.x, ch, ls)
                for seed in seeds:
                    u_dir = out_root / "units" / f"resnet1d_stmt_mc_{ls.replace('+', 'p')}_seed{seed}"
                    meta = {"model": mname, "lead_set": ls, "seed": int(seed), "ep": ep_resnet, "mc": mc_passes}
                    if args.resume and is_c1_done(u_dir, meta) and (u_dir / "pred_fold9.npz").is_file():
                        p8_d = dict(np.load(u_dir / "pred_fold8.npz", allow_pickle=False))
                        p9_d = dict(np.load(u_dir / "pred_fold9.npz", allow_pickle=False))
                        s8_d = dict(np.load(u_dir / "mc_std_fold8.npz", allow_pickle=False))
                        s9_d = dict(np.load(u_dir / "mc_std_fold9.npz", allow_pickle=False))
                    else:
                        mod = build_resnet_classifier(
                            n_leads=len(ch), n_out=n_stmt,
                            width=int(cfg.get("models.detector.width")),
                            blocks=int(cfg.get("models.detector.blocks")),
                            dropout=0.1,
                        ).to(device)
                        res = train_masked_statement_classifier(
                            mod, xtr, truth_tr, ok_tr, x8, truth_8, ok_8, x9, u_dir, meta,
                            seed=seed, device=device, max_epochs=ep_resnet, patience=pat_resnet,
                            min_delta=float(cfg.get("training.early_stopping.min_delta")),
                            batch_size=bs_resnet, lr=float(cfg.get("training.lr")),
                            weight_decay=float(cfg.get("training.weight_decay")),
                            amp=False, mc_passes=mc_passes,
                        )
                        p8_d, p9_d, s8_d, s9_d = res["preds8"], res["preds9"], res["std8"], res["std9"]
                    _sync_dir_files(u_dir, None if args.copy_to is None else args.copy_to / "units" / u_dir.name)
                    slot = agg.setdefault(("resnet1d_stmt_mc", ls), {"p8": [], "p9": [], "std8": [], "std9": []})
                    slot["p8"].append(p8_d["default"])
                    slot["p9"].append(p9_d["default"])
                    slot["std8"].append(s8_d["default"])
                    slot["std9"].append(s9_d["default"])

    # Save calibration_fold8 / dev_fold9 arrays and run Conformal Certification
    arr_dir = out_root / "arrays"
    arr_dir.mkdir(parents=True, exist_ok=True)
    cert_overall: List[dict] = []
    cert_by_stmt: List[dict] = []
    ens_probs: Dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    for (mname, ls), box in sorted(agg.items()):
        p8 = np.mean(box["p8"], axis=0)
        p9 = np.mean(box["p9"], axis=0)
        std8 = np.mean(box["std8"], axis=0) if box["std8"] else None
        std9 = np.mean(box["std9"], axis=0) if box["std9"] else None
        ens_probs[(mname, ls)] = (p8, p9)

        ls_tag = ls.replace("+", "p")
        np.savez_compressed(arr_dir / f"calibration_fold8_{mname}_{ls_tag}.npz",
                            p_hat=p8, truth=truth_8, assessable=ok_8,
                            record_ids=f8_b.record_ids, patient_ids=f8_b.patient_ids)
        np.savez_compressed(arr_dir / f"dev_fold9_{mname}_{ls_tag}.npz",
                            p_hat=p9, truth=truth_9, assessable=ok_9,
                            record_ids=f9_b.record_ids, patient_ids=f9_b.patient_ids)

        ov_r, st_r = evaluate_certification_pair(
            mname, ls, p8, truth_8, ok_8, p9, truth_9, ok_9, cfg, mc_std8=std8, mc_std9=std9
        )
        cert_overall.extend(ov_r)
        cert_by_stmt.extend(st_r)

    cert_df = pd.DataFrame(cert_overall)
    cert_stmt_df = pd.DataFrame(cert_by_stmt)
    write_table(cert_df, out_root / "certificate_fold9.csv")
    write_table(cert_stmt_df, out_root / "certificate_fold9_by_statement.csv")

    # Sequential Escalation (I -> I+II -> I+II+V2) using Stage 1 referral probabilities
    pred_dir = args.pred_dir if args.pred_dir is not None else cfg.path("paths.interim") / "predictions"
    esc_rows: List[dict] = []
    esc_curve_rows: List[dict] = []

    if args.smoke:
        # Synthetic referral probabilities ascending in accuracy across I -> I+II -> I+II+V2
        rng_s = np.random.default_rng(7)
        s_ref8 = [
            np.clip(needs_ref8 * 0.55 + rng_s.uniform(0.1, 0.4, len(needs_ref8)), 0.01, 0.99),
            np.clip(needs_ref8 * 0.70 + rng_s.uniform(0.05, 0.25, len(needs_ref8)), 0.01, 0.99),
            np.clip(needs_ref8 * 0.85 + rng_s.uniform(0.02, 0.15, len(needs_ref8)), 0.01, 0.99),
        ]
        s_ref9 = [
            np.clip(needs_ref9 * 0.55 + rng_s.uniform(0.1, 0.4, len(needs_ref9)), 0.01, 0.99),
            np.clip(needs_ref9 * 0.70 + rng_s.uniform(0.05, 0.25, len(needs_ref9)), 0.01, 0.99),
            np.clip(needs_ref9 * 0.85 + rng_s.uniform(0.02, 0.15, len(needs_ref9)), 0.01, 0.99),
        ]
        stmt8 = [ens_probs[("resnet1d_stmt_mc", ls)][0] for ls in lead_sets_3]
        stmt9 = [ens_probs[("resnet1d_stmt_mc", ls)][1] for ls in lead_sets_3]
        r_s, c_s = evaluate_escalation_pipeline(
            "smoke_resnet1d", stmt8, stmt9, truth_8, ok_8, s_ref8, s_ref9, needs_ref8, needs_ref9, cfg
        )
        esc_rows.extend(r_s)
        esc_curve_rows.extend(c_s)
    else:
        pipelines = [
            (
                "unified_founder12l_masked",
                ["founder12l_masked_I", "founder12l_masked_I+II", "founder12l_masked_I+II+V2"],
                [("founder12l_masked_stmt", "I"), ("founder12l_masked_stmt", "I+II"), ("founder12l_masked_stmt", "I+II+V2")],
            ),
            (
                "stage1_best_per_set",
                ["founder1l_I", "resnet1d_I+II", "resnet1d_I+II+V2"],
                [("founder1l_stmt", "I"), ("founder12l_masked_stmt", "I+II"), ("founder12l_masked_stmt", "I+II+V2")],
            ),
            (
                "resnet1d_mc_plus_c1",
                ["resnet1d_I", "resnet1d_I+II", "resnet1d_I+II+V2"],
                [("resnet1d_stmt_mc", "I"), ("resnet1d_stmt_mc", "I+II"), ("resnet1d_stmt_mc", "I+II+V2")],
            ),
        ]
        for pname, ref_methods, stmt_keys in pipelines:
            if not all(k in ens_probs for k in stmt_keys):
                print(f"[escalation] skip {pname}: missing statement model keys {stmt_keys}", flush=True)
                continue
            r8_list = [_load_c1_referral_probs(pred_dir, m, "fold8", f8_b.record_ids) for m in ref_methods]
            r9_list = [_load_c1_referral_probs(pred_dir, m, "fold9", f9_b.record_ids) for m in ref_methods]
            if any(x is None for x in r8_list) or any(x is None for x in r9_list):
                print(f"[escalation] skip {pname}: missing Stage 1 referral predictions in {pred_dir}", flush=True)
                continue
            stmt8 = [ens_probs[k][0] for k in stmt_keys]
            stmt9 = [ens_probs[k][1] for k in stmt_keys]
            r_s, c_s = evaluate_escalation_pipeline(
                pname, stmt8, stmt9, truth_8, ok_8, r8_list, r9_list, needs_ref8, needs_ref9, cfg
            )
            esc_rows.extend(r_s)
            esc_curve_rows.extend(c_s)

    if esc_rows:
        write_table(pd.DataFrame(esc_rows), out_root / "escalation_fold9.csv")
    if esc_curve_rows:
        write_table(pd.DataFrame(esc_curve_rows), out_root / "escalation_curve_fold9.csv")

    for fn in ("certificate_fold9.csv", "certificate_fold9_by_statement.csv",
               "escalation_fold9.csv", "escalation_curve_fold9.csv"):
        p = out_root / fn
        if p.is_file():
            ctx.add_output(p)
            if args.copy_to is not None:
                atomic_copy(p, args.copy_to / fn)
    if args.copy_to is not None:
        _sync_dir_files(arr_dir, args.copy_to / "arrays")
    manifest_p = ctx.finish()
    if args.copy_to is not None:
        atomic_copy(manifest_p, args.copy_to / "certify_manifest" / "manifest.json")
    print(f"[stage2_certify complete] manifest={manifest_p}", flush=True)
    return 0


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 2B conformal certification & escalation CLI")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--models", nargs="+",
                    default=["founder1l_stmt", "founder12l_masked_stmt", "resnet1d_stmt_mc"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--founder-repo", type=Path, default=Path("/content/external/ECGFounder"))
    ap.add_argument("--founder-models", type=Path, default=Path("/content/models"))
    ap.add_argument("--pred-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--copy-interim-to", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    return run_certify(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
