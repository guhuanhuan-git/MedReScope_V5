"""Stage 2B conformal 7-statement certification & sequential escalation (Folds 1-7/8/9 ONLY).

Caches Fold 1-9 ground-truth 7 clinical statements from 500 Hz median beats,
trains multi-label 7-statement classifiers (masked BCE ignoring unassessable
statements) for ECGFounder (1-lead & masked 12-lead) and MC-dropout 100 Hz
ResNet, calibrates conformal certificates strictly on Fold 8 (alpha=0.10 and
sensitivity 0.05), calibrates sequential escalation stopping threshold tau on
Fold 8 (I -> I+II -> I+II+V2, beta=0.10), and verifies all operating
characteristics on patient-deduplicated Fold 9.

Lock guard: refuses Fold 10 or any path containing ``locked``.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ..io.cache_beats import atomic_copy
from ..models import build_resnet_classifier
from ..models.leads import needs_referral
from ..models.mc_dropout import mc_dropout_scores
from ..morphology.features import measure_median_beats
from ..morphology.interpretation import STATEMENTS, interpret
from ..stats.conformal import (
    apply_certificate,
    calibrate_certificate,
    calibrate_tau,
    certificate_report,
    missed_referral,
    prepare_triage_inputs,
    stop_stage,
)
from ..stats.paired import wilson_ci
from ..thresholds.operating import apply_threshold, quantile_threshold
from .c1 import (
    LEAD_SET_INDEP,
    apply_indep_lead_mask,
    build_c1_backbone,
    is_c1_done,
    patient_dedup_indices,
    unit_spec_hash,
    zscore_founder_tensor,
)
from .engine import set_seed
from .stage2_safety import assert_unlocked_dev_only, interpretations_to_arrays


def cache_fold_statements(
    cfg,
    folds: Sequence[int],
    out_dir: Path | None = None,
    copy_to: Path | None = None,
    resume: bool = True,
) -> List[Path]:
    """Read cached 500 Hz median beats for Folds 1-9 and save ground-truth 7-statement labels."""
    interim = out_dir if out_dir is not None else cfg.path("paths.interim")
    assert_unlocked_dev_only(folds, [interim, copy_to], cfg)
    written: List[Path] = []
    for f in folds:
        f = int(f)
        out_path = interim / f"statements_500hz_fold{f}.npz"
        beats_path = interim / f"beats_500hz_fold{f}.npz"
        if not beats_path.is_file():
            raise FileNotFoundError(f"missing {beats_path}; run 05_cache_beats.py first")
        if resume and out_path.is_file():
            z_b = np.load(beats_path, allow_pickle=False)
            z_s = np.load(out_path, allow_pickle=False)
            if np.array_equal(z_b["record_ids"], z_s["record_ids"]):
                if copy_to is not None:
                    atomic_copy(out_path, copy_to / out_path.name)
                written.append(out_path)
                continue

        t0 = time.perf_counter()
        z = np.load(beats_path, allow_pickle=False)
        beats = np.asarray(z["median_beats"], dtype=np.float64)
        names_12 = json.loads(str(z["lead_names"]))
        fs = float(z["fs"][0])
        age = np.asarray(z["age"], dtype=np.float32)
        sex = np.asarray(z["sex"], dtype=np.int8)
        morph = measure_median_beats(beats, fs, names_12, cfg, reference=None)
        interps = interpret(morph, age, sex, cfg)
        truth, assessable = interpretations_to_arrays(interps)
        np.savez_compressed(
            out_path,
            truth=truth.astype(bool),
            assessable=assessable.astype(bool),
            record_ids=np.asarray(z["record_ids"], dtype=np.int64),
            patient_ids=np.asarray(z["patient_ids"], dtype=np.int64),
            age=age,
            sex=sex,
            y=np.asarray(z["y"], dtype=np.int8),
            statement_names=json.dumps(list(STATEMENTS)),
        )
        if copy_to is not None:
            atomic_copy(out_path, copy_to / out_path.name)
        print(
            f"[statements fold {f}] n={len(truth)} mean_assessable={assessable.mean():.3f} "
            f"elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        written.append(out_path)
    return written


def masked_bce_with_logits(logits, targets, mask):
    """Binary cross-entropy over assessable entries only (never imputes unassessable as False)."""
    import torch.nn.functional as F

    loss_elem = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    m = mask.float()
    return (loss_elem * m).sum() / m.sum().clamp_min(1.0)


def _predict_probs_and_mc(model, x_arr: np.ndarray, batch_size: int, device: str, amp: bool,
                          transform_fn=None, mc_passes: int = 0) -> Tuple[np.ndarray, np.ndarray | None]:
    import torch

    model.eval()
    probs = []
    stds = []
    use_amp = amp and device == "cuda"

    class _ProbWrap:
        def __init__(self, m):
            self.m = m

        @property
        def training(self):
            return self.m.training

        def train(self, mode=True):
            return self.m.train(mode)

        def __call__(self, inp):
            return torch.sigmoid(self.m(inp))

    wrap = _ProbWrap(model) if mc_passes >= 2 else None
    with torch.no_grad():
        for start in range(0, len(x_arr), batch_size):
            xb_np = x_arr[start : start + batch_size]
            if transform_fn is not None:
                xb_np = transform_fn(xb_np)
            xb = torch.from_numpy(np.ascontiguousarray(xb_np, dtype=np.float32)).to(device)
            if mc_passes >= 2:
                m_prob, s_prob = mc_dropout_scores(wrap, xb, n_passes=mc_passes)
                probs.append(m_prob.float().cpu().numpy())
                stds.append(s_prob.float().cpu().numpy())
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(xb)
                probs.append(torch.sigmoid(logits).float().cpu().numpy())
    p_all = np.concatenate(probs, axis=0)
    s_all = np.concatenate(stds, axis=0) if stds else None
    return p_all, s_all


def train_masked_statement_classifier(
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    mask_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    mask_val: np.ndarray,
    x_eval9: np.ndarray,
    unit_out: Path,
    meta: dict,
    *,
    seed: int,
    device: str,
    max_epochs: int,
    patience: int,
    min_delta: float,
    batch_size: int,
    lr: float,
    head_lr: float | None = None,
    weight_decay: float = 1e-4,
    amp: bool = True,
    train_transform=None,
    eval_transforms: Dict[str, object] | None = None,
    mc_passes: int = 0,
) -> Dict[str, object]:
    """Train a 7-statement classifier with masked BCE + Fold 8 early stopping."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    unit_out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    class _MaskedDS(Dataset):
        def __init__(self, x, y, m, fn=None):
            self.x = x
            self.y = y.astype(np.float32)
            self.m = m.astype(np.float32)
            self.fn = fn

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            xi = self.x[i]
            if self.fn is not None:
                xi = self.fn(xi)
            return (
                torch.from_numpy(np.ascontiguousarray(xi, dtype=np.float32)),
                torch.from_numpy(self.y[i]),
                torch.from_numpy(self.m[i]),
            )

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(_MaskedDS(x_train, y_train, mask_train, train_transform),
                           batch_size=batch_size, shuffle=True, generator=g, drop_last=False)

    if head_lr is not None and any(n.startswith("dense.") for n, _ in model.named_parameters()):
        bb = [p for n, p in model.named_parameters() if not n.startswith("dense.")]
        hd = [p for n, p in model.named_parameters() if n.startswith("dense.")]
        opt = torch.optim.AdamW([{"params": bb, "lr": lr}, {"params": hd, "lr": head_lr}],
                                weight_decay=weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs))
    use_amp = amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    val_sets = eval_transforms or {"default": None}
    best_val = float("inf")
    best_epoch = 0
    bad = 0
    history = []
    ckpt_path = unit_out / "best.pt"

    def _val_loss() -> float:
        model.eval()
        num, den = 0.0, 0.0
        with torch.no_grad():
            for tf in val_sets.values():
                for start in range(0, len(x_val), batch_size):
                    xb_np = x_val[start : start + batch_size]
                    if tf is not None:
                        xb_np = tf(xb_np)
                    xb = torch.from_numpy(np.ascontiguousarray(xb_np, dtype=np.float32)).to(device)
                    yb = torch.from_numpy(y_val[start : start + batch_size].astype(np.float32)).to(device)
                    mb = torch.from_numpy(mask_val[start : start + batch_size].astype(np.float32)).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        logits = model(xb)
                        l_el = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb, reduction="none") * mb
                    num += float(l_el.sum().item())
                    den += float(mb.sum().item())
        return num / max(1.0, den)

    for epoch in range(max_epochs):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for xb, yb, mb in tr_loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = masked_bce_with_logits(logits, yb, mb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_sum += float(loss.item()) * len(xb)
            tr_n += len(xb)
        scheduler.step()

        va = _val_loss()
        history.append({"epoch": epoch, "train_loss": tr_sum / max(1, tr_n), "val_loss": va})
        if va < best_val - min_delta:
            best_val, best_epoch, bad = va, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= patience:
                break

    with open(unit_out / "history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_loss"])
        w.writeheader()
        w.writerows(history)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    preds8, preds9, std8, std9 = {}, {}, {}, {}
    for key, tf in val_sets.items():
        p8, s8 = _predict_probs_and_mc(model, x_val, batch_size, device, amp, transform_fn=tf, mc_passes=mc_passes)
        p9, s9 = _predict_probs_and_mc(model, x_eval9, batch_size, device, amp, transform_fn=tf, mc_passes=mc_passes)
        preds8[key], preds9[key] = p8, p9
        if s8 is not None and s9 is not None:
            std8[key], std9[key] = s8, s9

    np.savez_compressed(unit_out / "pred_fold8.npz", **preds8)
    np.savez_compressed(unit_out / "pred_fold9.npz", **preds9)
    if std8:
        np.savez_compressed(unit_out / "mc_std_fold8.npz", **std8)
        np.savez_compressed(unit_out / "mc_std_fold9.npz", **std9)

    (unit_out / "DONE.json").write_text(
        json.dumps({"hash": unit_spec_hash(meta), "meta": meta, "best_epoch": best_epoch,
                    "best_val": best_val}, indent=2),
        encoding="utf-8",
    )
    return {"best_epoch": best_epoch, "best_val": best_val,
            "preds8": preds8, "preds9": preds9, "std8": std8, "std9": std9}


def evaluate_certification_pair(
    model_name: str,
    lead_set: str,
    p8: np.ndarray,
    truth8: np.ndarray,
    ok8: np.ndarray,
    p9: np.ndarray,
    truth9: np.ndarray,
    ok9: np.ndarray,
    cfg,
    mc_std8: np.ndarray | None = None,
    mc_std9: np.ndarray | None = None,
) -> Tuple[List[dict], List[dict]]:
    """Calibrate conformal thresholds on Fold 8 and evaluate on Fold 8 & Fold 9."""
    t_hi_grid = list(cfg.get("certify.t_hi_grid"))
    t_lo_grid = list(cfg.get("certify.t_lo_grid"))
    alphas = [float(cfg.get("certify.alpha")), float(cfg.get("certify.alpha_sensitivity"))]

    overall_rows: List[dict] = []
    stmt_rows: List[dict] = []
    for alpha in alphas:
        cal = calibrate_certificate(p8, truth8, ok8, alpha, alpha, t_hi_grid, t_lo_grid)
        calls8 = apply_certificate(p8, cal["t_hi"], cal["t_lo"])
        calls9 = apply_certificate(p9, cal["t_hi"], cal["t_lo"])
        for cohort, calls, truth, ok in (
            ("fold8_calibration", calls8, truth8, ok8),
            ("fold9_dev", calls9, truth9, ok9),
        ):
            rep = certificate_report(calls, truth, ok)
            overall_rows.append({
                "model": model_name,
                "lead_set": lead_set,
                "cohort": cohort,
                "alpha": alpha,
                "t_hi": float("nan") if cal["t_hi"] is None else cal["t_hi"],
                "t_lo": float("nan") if cal["t_lo"] is None else cal["t_lo"],
                "present_controlled": bool(cal["present_controlled"]),
                "absent_controlled": bool(cal["absent_controlled"]),
                "present_bound_fold8": float("nan") if cal["present_bound"] is None else cal["present_bound"],
                "absent_bound_fold8": float("nan") if cal["absent_bound"] is None else cal["absent_bound"],
                **rep,
            })
            for j, sname in enumerate(STATEMENTS):
                rep_j = certificate_report(calls[:, j], truth[:, j], ok[:, j])
                stmt_rows.append({
                    "model": model_name, "lead_set": lead_set, "cohort": cohort,
                    "scope": "global_threshold", "statement": sname, "alpha": alpha,
                    "t_hi": float("nan") if cal["t_hi"] is None else cal["t_hi"],
                    "t_lo": float("nan") if cal["t_lo"] is None else cal["t_lo"],
                    **rep_j,
                })

        # Per-statement threshold calibration on Fold 8 -> Fold 9
        for j, sname in enumerate(STATEMENTS):
            cal_j = calibrate_certificate(p8[:, j], truth8[:, j], ok8[:, j], alpha, alpha, t_hi_grid, t_lo_grid)
            c8_j = apply_certificate(p8[:, j], cal_j["t_hi"], cal_j["t_lo"])
            c9_j = apply_certificate(p9[:, j], cal_j["t_hi"], cal_j["t_lo"])
            for cohort, cj, truth_j, ok_j in (
                ("fold8_calibration", c8_j, truth8[:, j], ok8[:, j]),
                ("fold9_dev", c9_j, truth9[:, j], ok9[:, j]),
            ):
                rep_j = certificate_report(cj, truth_j, ok_j)
                stmt_rows.append({
                    "model": model_name, "lead_set": lead_set, "cohort": cohort,
                    "scope": "per_statement_threshold", "statement": sname, "alpha": alpha,
                    "t_hi": float("nan") if cal_j["t_hi"] is None else cal_j["t_hi"],
                    "t_lo": float("nan") if cal_j["t_lo"] is None else cal_j["t_lo"],
                    "present_controlled": bool(cal_j["present_controlled"]),
                    "absent_controlled": bool(cal_j["absent_controlled"]),
                    **rep_j,
                })

    # Empirical MC-dropout baseline (clearly labelled non-conformal!)
    if mc_std8 is not None and mc_std9 is not None:
        ref_cov = [r["coverage"] for r in overall_rows if r["cohort"] == "fold8_calibration" and np.isclose(r["alpha"], alphas[0])]
        target_cov = ref_cov[0] if ref_cov and np.isfinite(ref_cov[0]) else 0.5
        q_level = float(np.clip(target_cov, 0.05, 0.95))
        std_thr = float(np.quantile(mc_std8[ok8], q_level)) if np.any(ok8) else 0.25
        for cohort, p, std_a, truth, ok in (
            ("fold8_calibration", p8, mc_std8, truth8, ok8),
            ("fold9_dev", p9, mc_std9, truth9, ok9),
        ):
            calls = np.zeros(p.shape, dtype=int)
            confident = std_a <= std_thr
            calls[confident & (p >= 0.5)] = 1
            calls[confident & (p < 0.5)] = -1
            rep = certificate_report(calls, truth, ok)
            overall_rows.append({
                "model": f"{model_name}_mc_empirical",
                "lead_set": lead_set,
                "cohort": cohort,
                "alpha": float("nan"),
                "t_hi": 0.5,
                "t_lo": 0.5,
                "present_controlled": False,
                "absent_controlled": False,
                "present_bound_fold8": float("nan"),
                "absent_bound_fold8": float("nan"),
                **rep,
            })
    return overall_rows, stmt_rows


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), 1e-7, 1.0 - 1e-7)
    h = -(q * np.log2(q) + (1.0 - q) * np.log2(1.0 - q))
    return h


def evaluate_escalation_pipeline(
    pipeline_name: str,
    stage_stmt_probs_8: List[np.ndarray],
    stage_stmt_probs_9: List[np.ndarray],
    truth8: np.ndarray,
    ok8: np.ndarray,
    stage_ref_probs_8: List[np.ndarray],
    stage_ref_probs_9: List[np.ndarray],
    needs_ref8: np.ndarray,
    needs_ref9: np.ndarray,
    cfg,
) -> Tuple[List[dict], List[dict]]:
    """Calibrate per-stage certificates and stopping threshold tau on Fold 8; evaluate on Fold 9."""
    alpha = float(cfg.get("certify.alpha"))
    t_hi_grid = list(cfg.get("certify.t_hi_grid"))
    t_lo_grid = list(cfg.get("certify.t_lo_grid"))
    tau_grid = [float(x) for x in cfg.get("certify.tau_grid")]
    betas = [float(cfg.get("certify.beta")), float(cfg.get("certify.alpha_sensitivity"))]
    target_spec = float(cfg.get("thresholds.target_specificity"))

    ref_stmt_names = list(cfg.get("certify.referral_statements"))
    ref_stmt_idx = [list(STATEMENTS).index(s) for s in ref_stmt_names]

    abstain8_cols, abstain9_cols = [], []
    alarm8_cols, alarm9_cols = [], []
    for s_idx in range(3):
        p8_s, p9_s = stage_stmt_probs_8[s_idx], stage_stmt_probs_9[s_idx]
        cal = calibrate_certificate(p8_s, truth8, ok8, alpha, alpha, t_hi_grid, t_lo_grid)
        c8 = apply_certificate(p8_s, cal["t_hi"], cal["t_lo"])
        c9 = apply_certificate(p9_s, cal["t_hi"], cal["t_lo"])
        abstain8_cols.append((c8[:, ref_stmt_idx] == 0).mean(axis=1))
        abstain9_cols.append((c9[:, ref_stmt_idx] == 0).mean(axis=1))

        r8, r9 = stage_ref_probs_8[s_idx], stage_ref_probs_9[s_idx]
        neg8 = r8[~needs_ref8 & np.isfinite(r8)]
        thr_r = quantile_threshold(neg8, target_spec)
        alarm8_cols.append(r8 >= thr_r)
        alarm9_cols.append(r9 >= thr_r)

    ab8 = np.column_stack(abstain8_cols)
    ab9 = np.column_stack(abstain9_cols)
    rp8 = np.column_stack(stage_ref_probs_8)
    rp9 = np.column_stack(stage_ref_probs_9)
    al8 = np.column_stack(alarm8_cols)
    al9 = np.column_stack(alarm9_cols)

    scores8, alarm8_cum = prepare_triage_inputs(ab8, rp8, al8)
    scores9, alarm9_cum = prepare_triage_inputs(ab9, rp9, al9)

    summary_rows: List[dict] = []
    curve_rows: List[dict] = []

    def _rule_metrics(rule_name: str, cohort: str, stage: np.ndarray, alarm_c: np.ndarray, y: np.ndarray, extra: dict):
        decided = alarm_c[np.arange(len(stage)), stage]
        miss = missed_referral(stage, alarm_c, y)
        n_ref = int(y.sum())
        n_neg = int((~y).sum())
        tp = int((y & decided).sum())
        tn = int((~y & ~decided).sum())
        miss_rate = float(miss.mean())
        ci_miss = wilson_ci(int(miss.sum()), len(miss))
        add_ii = float((stage >= 1).mean())
        add_v2 = float((stage >= 2).mean())
        mean_leads = float(np.mean(np.where(stage == 0, 1.0, np.where(stage == 1, 2.0, 3.0))))
        summary_rows.append({
            "pipeline": pipeline_name,
            "rule": rule_name,
            "cohort": cohort,
            "n_patients": int(len(y)),
            "add_lead_ii_or_more_pct": 100.0 * add_ii,
            "add_lead_v2_pct": 100.0 * add_v2,
            "mean_measured_leads": mean_leads,
            "referral_sensitivity": tp / n_ref if n_ref else float("nan"),
            "referral_specificity": tn / n_neg if n_neg else float("nan"),
            "unconditional_missed_referral": miss_rate,
            "missed_referral_ci_lo": ci_miss["lo"],
            "missed_referral_ci_hi": ci_miss["hi"],
            **extra,
        })

    for beta in betas:
        sel = calibrate_tau(scores8, alarm8_cum, needs_ref8, beta=beta, tau_grid=tau_grid)
        tau = sel["tau"]
        if tau is not None:
            st8 = stop_stage(scores8, tau)
            st9 = stop_stage(scores9, tau)
        else:
            st8 = np.full(len(needs_ref8), 2, dtype=int)
            st9 = np.full(len(needs_ref9), 2, dtype=int)
        _rule_metrics(
            f"conformal_tau_beta_{beta:g}", "fold8_calibration", st8, alarm8_cum, needs_ref8,
            {"beta": beta, "tau": float("nan") if tau is None else tau, "controlled": bool(sel["controlled"]),
             "fold8_bound": float("nan") if sel["bound"] is None else float(sel["bound"])},
        )
        _rule_metrics(
            f"conformal_tau_beta_{beta:g}", "fold9_dev", st9, alarm9_cum, needs_ref9,
            {"beta": beta, "tau": float("nan") if tau is None else tau, "controlled": bool(sel["controlled"]),
             "fold8_bound": float("nan") if sel["bound"] is None else float(sel["bound"])},
        )

    # Triage curve on Fold 9
    for t_val in tau_grid:
        st9 = stop_stage(scores9, t_val)
        mr9 = float(missed_referral(st9, alarm9_cum, needs_ref9).mean())
        curve_rows.append({
            "pipeline": pipeline_name, "cohort": "fold9_dev", "tau": t_val,
            "add_lead_rate": float((st9 > 0).mean()), "add_v2_rate": float((st9 == 2).mean()),
            "missed_referral": mr9,
        })

    # Fixed comparators: never escalate, always I+II, always I+II+V2
    for name, const_s in (("never_escalate_I", 0), ("always_I+II", 1), ("always_I+II+V2", 2)):
        for cohort, al_c, y_c in (("fold8_calibration", alarm8_cum, needs_ref8), ("fold9_dev", alarm9_cum, needs_ref9)):
            _rule_metrics(name, cohort, np.full(len(y_c), const_s, dtype=int), al_c, y_c,
                          {"beta": float("nan"), "tau": float("nan"), "controlled": False, "fold8_bound": float("nan")})

    # Comparator 4: empirical binary entropy threshold on referral_probability calibrated on Fold 8
    ent8 = np.where(alarm8_cum, 0.0, _binary_entropy(rp8))
    ent9 = np.where(alarm9_cum, 0.0, _binary_entropy(rp9))
    sel_ent = calibrate_tau(ent8, alarm8_cum, needs_ref8, beta=betas[0], tau_grid=tau_grid)
    ent_tau = sel_ent["tau"]
    st8_e = stop_stage(ent8, ent_tau) if ent_tau is not None else np.full(len(needs_ref8), 2, dtype=int)
    st9_e = stop_stage(ent9, ent_tau) if ent_tau is not None else np.full(len(needs_ref9), 2, dtype=int)
    for cohort, st_e, al_c, y_c in (("fold8_calibration", st8_e, alarm8_cum, needs_ref8),
                                    ("fold9_dev", st9_e, alarm9_cum, needs_ref9)):
        _rule_metrics(
            "empirical_entropy_tau", cohort, st_e, al_c, y_c,
            {"beta": betas[0], "tau": float("nan") if ent_tau is None else ent_tau,
             "controlled": False, "fold8_bound": float("nan")},
        )
    return summary_rows, curve_rows
