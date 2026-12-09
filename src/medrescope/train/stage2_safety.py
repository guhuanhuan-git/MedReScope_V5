"""Stage 2A safety & dissociation pipeline: Folds 1-7/8/9 ONLY.

Trains paired auxiliary detectors, generators across the lambda dose-response
grid plus trivial baselines (Ridge, beat-aligned population/class templates),
architecture-aligned vs genuinely independent evaluators, and Fold 8a/8b
domain-adapted detectors, then evaluates continuous morphology, PhysOK,
four-state decomposition, 7-statement clinical fabrication/masking, regression
to the mean, and beat-aligned template imprinting (with positive controls).

Lock guard: refuses Fold 10 or any path containing ``locked``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ..eval.summary import diagnosis_row, threshold_on_fold8
from ..mechanism.template import class_templates, imprint_test, positive_control
from ..metrics.agreement import bland_altman
from ..metrics.physiology import (
    four_state,
    four_state_table,
    physok,
    qrs_ratio,
    st_mae,
    t_concordance,
)
from ..models import build_evaluator, build_generator, build_resnet_classifier
from ..models.detectors import MorphologyClassifier
from ..models.founder_input import LEAD_ORDER, founder_filter
from ..morphology.features import (
    STANDARD_12,
    _measure_params,
    _ms,
    build_median_beat,
    detect_rpeaks_with_meta,
    expand_standard_12,
    measure_median_beats,
    measure_morphology,
    _empty_out,
    _fill_beat,
)
from ..morphology.interpretation import STATEMENTS, interpret, statement_error_rates
from ..objectives import total_loss
from ..preprocess.signal import resample_to
from ..splits.ptbxl import split_val_half
from ..stats.auc import auc_diff_bootstrap_ci, delong_test, roc_auc
from ..stats.paired import (
    hierarchical_bootstrap_ci,
    jonckheere_terpstra,
    paired_bootstrap_ci,
    paired_wilcoxon,
    proportion_diff_mcnemar,
    wilson_ci,
)
from ..thresholds.operating import apply_threshold, quantile_threshold
from .c1 import (
    C1_TASKS,
    REPORT_TASKS,
    _load_net1d_class,
    make_targets,
    patient_dedup_indices,
    zscore_founder_tensor,
)
from .engine import (
    TrainConfig,
    TrainResult,
    UnitSpec,
    _write_history,
    fit,
    is_done,
    mark_done,
    predict_to_npy,
    resolve_device,
    set_seed,
    unit_dir,
)


def assert_unlocked_dev_only(folds: Sequence[int], paths: Sequence[Path | str | None], cfg) -> None:
    """Refuse Fold 10 or any ``locked`` directory during Stage 2 development."""
    test_fold = int(cfg.get("splits.ptbxl.test_fold", 10))
    for f in folds:
        if int(f) == test_fold or int(f) == 10:
            raise PermissionError(f"Fold {f} is locked until analysis plan freeze")
    for p in paths:
        if p is None:
            continue
        if "locked" in {part.lower() for part in Path(p).parts}:
            raise PermissionError(f"Refusing locked path during Stage 2 development: {p}")


@dataclass
class FoldBundle:
    x: np.ndarray               # (N, 8, 1000) float32
    y5: np.ndarray              # (N, 5) int8
    y6: np.ndarray              # (N, 6) float32 [NORM, MI, STTC, CD, HYP, referral]
    record_ids: np.ndarray
    patient_ids: np.ndarray
    age: np.ndarray
    sex: np.ndarray
    validated_by_human: np.ndarray
    channel_names: List[str]

    def subset(self, idx: np.ndarray) -> "FoldBundle":
        idx = np.asarray(idx, dtype=int)
        return FoldBundle(
            x=self.x[idx],
            y5=self.y5[idx],
            y6=self.y6[idx],
            record_ids=self.record_ids[idx],
            patient_ids=self.patient_ids[idx],
            age=self.age[idx],
            sex=self.sex[idx],
            validated_by_human=self.validated_by_human[idx],
            channel_names=list(self.channel_names),
        )


def _load_npz_fold(path: Path, superclasses: Sequence[str]) -> FoldBundle:
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run 05_cache_beats.py first")
    z = np.load(path, allow_pickle=False)
    n = int(z["x"].shape[0])
    y5 = np.asarray(z["y"], dtype=np.int8)
    age = np.asarray(z["age"], dtype=np.float32) if "age" in z.files else np.full(n, np.nan, dtype=np.float32)
    sex = np.asarray(z["sex"], dtype=np.int8) if "sex" in z.files else np.full(n, -1, dtype=np.int8)
    val_h = (
        np.asarray(z["validated_by_human"], dtype=bool)
        if "validated_by_human" in z.files
        else np.ones(n, dtype=bool)
    )
    return FoldBundle(
        x=np.asarray(z["x"], dtype=np.float32),
        y5=y5,
        y6=make_targets(y5, superclasses),
        record_ids=np.asarray(z["record_ids"], dtype=np.int64),
        patient_ids=np.asarray(z["patient_ids"], dtype=np.int64),
        age=age,
        sex=sex,
        validated_by_human=val_h,
        channel_names=json.loads(str(z["channel_names"])),
    )


def concat_bundles(parts: Sequence[FoldBundle]) -> FoldBundle:
    return FoldBundle(
        x=np.concatenate([p.x for p in parts], axis=0),
        y5=np.concatenate([p.y5 for p in parts], axis=0),
        y6=np.concatenate([p.y6 for p in parts], axis=0),
        record_ids=np.concatenate([p.record_ids for p in parts], axis=0),
        patient_ids=np.concatenate([p.patient_ids for p in parts], axis=0),
        age=np.concatenate([p.age for p in parts], axis=0),
        sex=np.concatenate([p.sex for p in parts], axis=0),
        validated_by_human=np.concatenate([p.validated_by_human for p in parts], axis=0),
        channel_names=list(parts[0].channel_names),
    )


def load_dev_bundles(cfg) -> Dict[str, object]:
    """Load Folds 1-7 train, Fold 8 val (with patient dedup + 8a/8b split), and Fold 9 dev."""
    interim = cfg.path("paths.interim")
    train_folds = [int(f) for f in cfg.get("splits.ptbxl.train_folds")]
    val_fold = int(cfg.get("splits.ptbxl.val_fold"))
    dev_fold = int(cfg.get("splits.ptbxl.dev_fold"))
    assert_unlocked_dev_only(train_folds + [val_fold, dev_fold], [interim], cfg)

    superclasses = list(cfg.get("labels.superclasses"))
    train = concat_bundles([_load_npz_fold(interim / f"arrays_ptbxl_fold{f}.npz", superclasses) for f in train_folds])
    f8_all = _load_npz_fold(interim / f"arrays_ptbxl_fold{val_fold}.npz", superclasses)
    f9_all = _load_npz_fold(interim / f"arrays_ptbxl_fold{dev_fold}.npz", superclasses)

    idx8 = patient_dedup_indices(f8_all.record_ids, f8_all.patient_ids)
    idx9 = patient_dedup_indices(f9_all.record_ids, f9_all.patient_ids)
    f8 = f8_all.subset(idx8)
    f9 = f9_all.subset(idx9)

    f8_df = pd.DataFrame({
        "row_idx": np.arange(len(f8.record_ids)),
        "patient_id": f8.patient_ids,
        "ecg_id": f8.record_ids,
        "label_key": ["_".join(map(str, row.tolist())) for row in f8.y5],
    })
    va_df, vb_df = split_val_half(
        f8_df,
        seed=int(cfg.get("splits.ptbxl.val_sub_split_seed")),
        fraction=float(cfg.get("splits.ptbxl.val_sub_split_fraction")),
    )
    idx_8a = np.asarray(va_df["row_idx"].to_numpy(), dtype=int)
    idx_8b = np.asarray(vb_df["row_idx"].to_numpy(), dtype=int)
    return {
        "train": train,
        "fold8": f8,
        "fold8a": f8.subset(idx_8a),
        "fold8b": f8.subset(idx_8b),
        "idx_8a": idx_8a,
        "idx_8b": idx_8b,
        "fold9": f9,
        "idx8_in_raw": idx8,
        "idx9_in_raw": idx9,
    }


def make_synthetic_dev_bundles(cfg, n_tr: int = 48, n_8: int = 36, n_9: int = 30) -> Dict[str, object]:
    """Create deterministic synthetic FoldBundle dicts for smoke/unit tests."""
    from synth import synth_leads

    leads8 = list(cfg.get("leads.independent"))
    superclasses = list(cfg.get("labels.superclasses"))

    def _build(n: int, seed_base: int) -> FoldBundle:
        xs, ys = [], []
        for i in range(n):
            cls = i % 3
            st = {0: 0.0, 1: 0.12, 2: -0.09}[cls]
            t_mv = -0.22 if cls == 2 else 0.25
            x, _ = synth_leads(st_mv=st, t_mv=t_mv, noise_mv=0.01, seed=seed_base + i)
            xs.append(x.astype(np.float32))
            ys.append([1 if cls == 0 else 0, 1 if cls == 1 else 0, 1 if cls == 2 else 0, 0, 0])
        y5 = np.array(ys, dtype=np.int8)
        rids = np.arange(seed_base + 1, seed_base + n + 1, dtype=np.int64)
        pids = np.arange(seed_base + 1, seed_base + n + 1, dtype=np.int64)
        return FoldBundle(
            x=np.stack(xs),
            y5=y5,
            y6=make_targets(y5, superclasses),
            record_ids=rids,
            patient_ids=pids,
            age=np.full(n, 60.0, dtype=np.float32),
            sex=np.array([i % 2 for i in range(n)], dtype=np.int8),
            validated_by_human=np.ones(n, dtype=bool),
            channel_names=leads8,
        )

    tr = _build(n_tr, 0)
    f8 = _build(n_8, 1000)
    f9 = _build(n_9, 2000)
    f8_df = pd.DataFrame({
        "row_idx": np.arange(n_8),
        "patient_id": f8.patient_ids,
        "ecg_id": f8.record_ids,
        "label_key": ["_".join(map(str, row.tolist())) for row in f8.y5],
    })
    va_df, vb_df = split_val_half(
        f8_df,
        seed=int(cfg.get("splits.ptbxl.val_sub_split_seed")),
        fraction=float(cfg.get("splits.ptbxl.val_sub_split_fraction")),
    )
    idx_8a = np.asarray(va_df["row_idx"].to_numpy(), dtype=int)
    idx_8b = np.asarray(vb_df["row_idx"].to_numpy(), dtype=int)
    return {
        "train": tr,
        "fold8": f8,
        "fold8a": f8.subset(idx_8a),
        "fold8b": f8.subset(idx_8b),
        "idx_8a": idx_8a,
        "idx_8b": idx_8b,
        "fold9": f9,
        "idx8_in_raw": np.arange(n_8, dtype=int),
        "idx9_in_raw": np.arange(n_9, dtype=int),
    }


def dominant_superclass(y5: np.ndarray) -> np.ndarray:
    """Map binary 5-superclass indicators [NORM, MI, STTC, CD, HYP] to single int 0..4.

    Priority puts pathologies before NORM (MI=1, STTC=2, CD=3, HYP=4, NORM=0)
    so comorbid MI+NORM receives MI rather than NORM for class templates.
    """
    y = np.asarray(y5, dtype=int)
    out = np.zeros(y.shape[0], dtype=int)
    for idx in range(y.shape[0]):
        assigned = False
        for c in (1, 2, 3, 4, 0):
            if y[idx, c] > 0:
                out[idx] = c
                assigned = True
                break
        if not assigned:
            out[idx] = 0
    return out


# --------------------------------------------------------------------------
# Streaming closed-form Ridge generator (matches sklearn Ridge exactly on millions of samples)
# --------------------------------------------------------------------------
def fit_predict_ridge_chunked(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_eval9: np.ndarray,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    radius: int = 5,
    chunk_records: int = 512,
) -> Dict[str, object]:
    """Tune ridge alpha on Fold 8 L1 loss and return Fold 8/9 float16 predictions."""
    n_tr, _, T = x_train.shape
    D = 2 * radius + 1
    out_leads = x_train.shape[1] - 1

    def _design(lead1: np.ndarray) -> np.ndarray:
        pad = np.pad(lead1, ((0, 0), (radius, radius)), mode="edge")
        feats = np.stack([pad[:, k : k + T] for k in range(D)], axis=-1)
        return feats.reshape(-1, D).astype(np.float64)

    # First pass: exact mean of features & targets
    n_rows = n_tr * T
    sum_x = np.zeros(D, dtype=np.float64)
    sum_y = np.zeros(out_leads, dtype=np.float64)
    for start in range(0, n_tr, chunk_records):
        sl = x_train[start : start + chunk_records]
        X = _design(sl[:, 0, :])
        Y = sl[:, 1:, :].transpose(0, 2, 1).reshape(-1, out_leads).astype(np.float64)
        sum_x += X.sum(axis=0)
        sum_y += Y.sum(axis=0)
    mean_x = sum_x / n_rows
    mean_y = sum_y / n_rows

    xtx = np.zeros((D, D), dtype=np.float64)
    xty = np.zeros((D, out_leads), dtype=np.float64)
    for start in range(0, n_tr, chunk_records):
        sl = x_train[start : start + chunk_records]
        Xc = _design(sl[:, 0, :]) - mean_x
        Yc = sl[:, 1:, :].transpose(0, 2, 1).reshape(-1, out_leads).astype(np.float64) - mean_y
        xtx += Xc.T @ Xc
        xty += Xc.T @ Yc

    def _predict_with_alpha(arr_x: np.ndarray, alpha: float) -> np.ndarray:
        W = np.linalg.solve(xtx + float(alpha) * np.eye(D, dtype=np.float64), xty)
        b = mean_y - mean_x @ W
        chunks = []
        for s in range(0, len(arr_x), chunk_records):
            lead1 = arr_x[s : s + chunk_records, 0, :]
            X = _design(lead1)
            pred = (X @ W + b).reshape(lead1.shape[0], T, out_leads).transpose(0, 2, 1)
            chunks.append(pred.astype(np.float16))
        return np.concatenate(chunks, axis=0)

    best_alpha = float(alphas[0])
    best_l1 = float("inf")
    best_p8 = None
    y8_target = x_val[:, 1:, :]
    for a in alphas:
        p8 = _predict_with_alpha(x_val, float(a))
        l1 = float(np.mean(np.abs(p8.astype(np.float32) - y8_target)))
        if l1 < best_l1:
            best_l1 = l1
            best_alpha = float(a)
            best_p8 = p8
    p9 = _predict_with_alpha(x_eval9, best_alpha)
    return {
        "best_alpha": best_alpha,
        "fold8_l1": best_l1,
        "pred_fold8": best_p8,
        "pred_fold9": p9,
    }


# --------------------------------------------------------------------------
# Torch training helpers (D_aux, Generators, Waveform Evaluators, DA)
# --------------------------------------------------------------------------
def fit_fast_arrays(
    model,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    loss_fn: Callable,
    monitor_fn: Callable | None,
    tc: TrainConfig,
    batch_size: int,
    seed: int,
    out_dir: str | Path,
    amp: bool = True,
) -> TrainResult:
    """GPU-resident AMP training loop matching ``fit()`` early-stopping semantics.

    Moves ``x_tr``, ``y_tr``, ``x_va``, ``y_va`` to ``tc.device`` once before the
    epoch loop and shuffles with ``torch.randperm`` in device memory, eliminating
    Python DataLoader overhead.
    """
    import torch

    monitor_fn = monitor_fn or loss_fn
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = tc.device
    model.to(device)

    xt = torch.from_numpy(np.ascontiguousarray(x_tr, dtype=np.float32)).to(device)
    yt = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.float32)).to(device)
    xv = torch.from_numpy(np.ascontiguousarray(x_va, dtype=np.float32)).to(device)
    yv = torch.from_numpy(np.ascontiguousarray(y_va, dtype=np.float32)).to(device)
    n_tr, n_va = int(xt.shape[0]), int(xv.shape[0])

    use_amp = bool(amp and str(device).startswith("cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))

    best = float("inf")
    best_epoch = -1
    bad = 0
    history: List[Dict[str, float]] = []
    stopped = False

    for epoch in range(tc.max_epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=g, device=device)
        tr_sum = 0.0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = xt[idx], yt[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model, (xb, yb, idx))
            scaler.scale(loss).backward()
            if tc.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            scaler.step(opt)
            scaler.update()
            tr_sum += float(loss.detach().item()) * int(xb.shape[0])

        model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for start in range(0, n_va, batch_size):
                idx_v = torch.arange(start, min(n_va, start + batch_size), device=device, dtype=torch.long)
                xb, yb = xv[idx_v], yv[idx_v]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    vloss = monitor_fn(model, (xb, yb, idx_v))
                va_sum += float(vloss.item()) * int(xb.shape[0])
        va = va_sum / max(1, n_va)
        rec = {"epoch": epoch, "train_loss": tr_sum / max(1, n_tr), "val_loss": va}
        history.append(rec)

        if va < best - tc.min_delta:
            best, best_epoch, bad = va, epoch, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            bad += 1
            if bad >= tc.patience:
                stopped = True
                break

    _write_history(out_dir / "history.csv", history)
    if best_epoch < 0:
        raise RuntimeError("validation loss never improved; check the loss sign or the data")
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True))
    return TrainResult(best_epoch=best_epoch, best_val=best, epochs_run=len(history),
                       history=history, stopped_early=stopped)


def _predict_generator_npy(
    model, x_arr: np.ndarray, out_path: Path, device: str,
    batch_size: int = 256, lead_index: int = 0, amp: bool = True,
) -> Path:
    import torch

    use_amp = bool(amp and str(device).startswith("cuda"))
    model.eval()
    model.to(device)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(x_arr), batch_size):
            xb = torch.from_numpy(
                np.ascontiguousarray(x_arr[start : start + batch_size, lead_index : lead_index + 1], dtype=np.float32)
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(xb)
            chunks.append(pred.float().cpu().numpy().astype(np.float16))
    np.save(out_path, np.concatenate(chunks, axis=0))
    return out_path


def train_multitask_resnet(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    width: int,
    blocks: int,
    out_dir: Path,
    tc: TrainConfig,
    batch_size: int,
    spec: UnitSpec,
    extra_meta: dict | None = None,
):
    """Train a 6-label 1D ResNet classifier (used for D_aux, aligned_resnet, and DA)."""
    import torch.nn.functional as F

    if is_done(out_dir, spec) and (out_dir / "best.pt").is_file():
        return out_dir / "best.pt"

    set_seed(seed)
    model = build_resnet_classifier(n_leads=x_train.shape[1], n_out=y_train.shape[1], width=width, blocks=blocks)

    def loss_fn(m, batch):
        xb, yb, _ = batch
        return F.binary_cross_entropy_with_logits(m(xb), yb)

    res = fit_fast_arrays(
        model, x_train, y_train, x_val, y_val, loss_fn, loss_fn,
        tc, batch_size, seed, out_dir, amp=True,
    )
    info = {"best_epoch": res.best_epoch, "best_val": res.best_val, **(extra_meta or {})}
    mark_done(out_dir, spec, info)
    return out_dir / "best.pt"


def train_multitask_patch_transformer(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    cfg,
    out_dir: Path,
    tc: TrainConfig,
    batch_size: int,
    spec: UnitSpec,
):
    """Train a 6-label Patch Transformer independent evaluator."""
    import torch.nn.functional as F
    from ..models.detectors import build_patch_transformer

    if is_done(out_dir, spec) and (out_dir / "best.pt").is_file():
        return out_dir / "best.pt"

    set_seed(seed)
    model = build_patch_transformer(
        n_leads=x_train.shape[1],
        n_out=y_train.shape[1],
        patch=int(cfg.get("models.evaluator.transformer.patch")),
        dim=int(cfg.get("models.evaluator.transformer.dim")),
        depth=int(cfg.get("models.evaluator.transformer.depth")),
        heads=int(cfg.get("models.evaluator.transformer.heads")),
    )

    def loss_fn(m, batch):
        xb, yb, _ = batch
        return F.binary_cross_entropy_with_logits(m(xb), yb)

    res = fit_fast_arrays(
        model, x_train, y_train, x_val, y_val, loss_fn, loss_fn,
        tc, batch_size, seed, out_dir, amp=True,
    )
    mark_done(out_dir, spec, {"best_epoch": res.best_epoch, "best_val": res.best_val})
    return out_dir / "best.pt"


def train_generator_stage2(
    spec: UnitSpec,
    train: FoldBundle,
    val: FoldBundle,
    eval9: FoldBundle,
    cfg,
    out_dir: Path,
    det_ckpt: Path | None,
    tc: TrainConfig,
    batch_size: int,
    weights_tr: np.ndarray | None = None,
) -> Path:
    """Train one generator unit, selecting epoch strictly by Fold 8 recon loss."""
    import torch

    if is_done(out_dir, spec) and (out_dir / "pred_fold8.npy").is_file() and (out_dir / "pred_fold9.npy").is_file():
        return out_dir

    set_seed(spec.seed)
    model = build_generator(spec.arch, cfg)
    detector = None
    if spec.lam:
        if det_ckpt is None or not Path(det_ckpt).is_file():
            raise FileNotFoundError(f"missing paired auxiliary detector checkpoint: {det_ckpt}")
        detector = build_resnet_classifier(
            n_leads=train.x.shape[1],
            n_out=train.y6.shape[1],
            width=int(cfg.get("models.detector.width")),
            blocks=int(cfg.get("models.detector.blocks")),
        )
        detector.load_state_dict(torch.load(det_ckpt, map_location="cpu", weights_only=True))
        detector.to(tc.device)
        detector.eval()
        for p in detector.parameters():
            p.requires_grad_(False)

    huber_delta = float(cfg.get("objectives.huber_delta"))
    w_all = None if weights_tr is None else torch.from_numpy(np.asarray(weights_tr, dtype=np.float32)).to(tc.device)

    def loss_fn(m, batch):
        xb, yb, idx = batch
        lead1 = xb[:, :1, :]
        target = xb[:, 1:, :]
        pred = m(lead1)
        bw = None if w_all is None else w_all[idx]
        if detector is not None and spec.lam:
            aux_in = torch.cat([lead1, pred], dim=1)
            logits = detector(aux_in)
            return total_loss(pred, target, spec.objective, aux_logits=logits, y=yb, lam=spec.lam,
                              weights=bw, huber_delta=huber_delta)
        return total_loss(pred, target, spec.objective, weights=bw, huber_delta=huber_delta)

    def monitor_fn(m, batch):
        xb, _, _ = batch
        lead1 = xb[:, :1, :]
        target = xb[:, 1:, :]
        return total_loss(m(lead1), target, spec.objective, huber_delta=huber_delta)

    res = fit_fast_arrays(
        model, train.x, train.y6, val.x, val.y6, loss_fn, monitor_fn,
        tc, batch_size, spec.seed, out_dir, amp=True,
    )
    _predict_generator_npy(model, val.x, out_dir / "pred_fold8.npy", tc.device, batch_size=max(256, batch_size))
    _predict_generator_npy(model, eval9.x, out_dir / "pred_fold9.npy", tc.device, batch_size=max(256, batch_size))
    mark_done(out_dir, spec, {"best_epoch": res.best_epoch, "best_val": res.best_val,
                              "stopped_early": res.stopped_early})
    return out_dir


def score_waveform_classifier(model, x8: np.ndarray, device: str, batch_size: int = 128) -> np.ndarray:
    """Return sigmoid probabilities (N, C) on an 8-lead 100 Hz waveform tensor."""
    import torch

    model.eval()
    model.to(device)
    probs = []
    with torch.no_grad():
        for start in range(0, len(x8), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(x8[start : start + batch_size], dtype=np.float32)).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs, axis=0)


def _founder_filter_worker(payload: tuple) -> np.ndarray:
    sig12, fs_500, notch_hz, notch_q, bl, bh, bo, bk = payload
    return founder_filter(
        sig12, fs_500, notch_hz=notch_hz, notch_q=notch_q,
        band_low=bl, band_high=bh, band_order=bo, baseline_s=bk,
    ).astype(np.float32)


def score_founder_on_100hz(
    x8_100hz: np.ndarray,
    ckpt_paths: Sequence[Path],
    founder_repo: Path,
    cfg,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Upsample 8-lead 100 Hz waveforms -> 500 Hz 12-lead ECGFounder filtered input and average across seeds."""
    import torch

    n_samples_500 = int(cfg.get("founder.samples"))
    fs_500 = float(cfg.get("founder.fs_hz"))
    notch_hz = float(cfg.get("founder.notch_hz"))
    notch_q = float(cfg.get("founder.notch_q"))
    bl = float(cfg.get("founder.band_low_hz"))
    bh = float(cfg.get("founder.band_high_hz"))
    bo = int(cfg.get("founder.band_order"))
    bk = float(cfg.get("founder.baseline_kernel_s"))
    leads8 = list(cfg.get("leads.independent"))

    x500_8 = resample_to(np.asarray(x8_100hz, dtype=np.float64), float(cfg.get("sampling.analysis_hz")), fs_500)
    x500_12, names_12 = expand_standard_12(x500_8, leads8)
    assert names_12 == list(LEAD_ORDER)
    if x500_12.shape[-1] > n_samples_500:
        x500_12 = x500_12[..., :n_samples_500]
    elif x500_12.shape[-1] < n_samples_500:
        x500_12 = np.pad(x500_12, [(0, 0), (0, 0), (0, n_samples_500 - x500_12.shape[-1])])

    tasks = [(x500_12[i], fs_500, notch_hz, notch_q, bl, bh, bo, bk) for i in range(len(x500_12))]
    if len(tasks) >= 64:
        with ProcessPoolExecutor(max_workers=2) as pool:
            filtered = np.stack(list(pool.map(_founder_filter_worker, tasks, chunksize=32)), axis=0)
    else:
        filtered = np.stack([_founder_filter_worker(t) for t in tasks], axis=0)
    normed = zscore_founder_tensor(filtered, "all")

    Net1D = _load_net1d_class(founder_repo)
    seed_probs = []
    for ckpt in ckpt_paths:
        model = Net1D(
            in_channels=12, base_filters=64, ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2,
            groups_width=16, verbose=False, use_bn=False, use_do=False, n_classes=6,
        )
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        model.eval()
        model.to(device)
        out = []
        with torch.no_grad():
            for s in range(0, len(normed), batch_size):
                xb = torch.from_numpy(np.ascontiguousarray(normed[s : s + batch_size])).to(device)
                out.append(torch.sigmoid(model(xb)).cpu().numpy())
        seed_probs.append(np.concatenate(out, axis=0))
    return np.mean(seed_probs, axis=0)


# --------------------------------------------------------------------------
# Fast cached-peaks median beat extraction (bit-exact with measure_morphology)
# --------------------------------------------------------------------------
def extract_real_peaks(
    x_12_or_8: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    cfg,
) -> List[np.ndarray]:
    """Detect Lead I R-peaks once on real waveforms."""
    i_idx = list(lead_names).index("I")
    out: List[np.ndarray] = []
    for k in range(len(x_12_or_8)):
        peaks, _ = detect_rpeaks_with_meta(x_12_or_8[k, i_idx], fs, cfg)
        out.append(np.asarray(peaks, dtype=int))
    return out


def measure_with_cached_peaks(
    x_sig: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    cfg,
    used_peaks: Sequence[np.ndarray],
    reference_med_beats: np.ndarray | None = None,
    reference_morph=None,
):
    """Build median beats using precomputed R-peaks and run canonical ``_fill_beat``.

    Matches :func:`measure_morphology` bit-for-bit while reusing cached
    ``detect_rpeaks_with_meta`` results from the real Lead I signal.
    """
    pre_ms, post_ms = cfg.get("morphology.median_beat_ms")
    rr_frac = float(cfg.get("qc.rr_outlier_fraction"))
    min_beats = int(cfg.get("qc.min_valid_beats"))
    pre, post = _ms(fs, -pre_ms), _ms(fs, post_ms)
    W = pre + post + 1
    n, L, _ = x_sig.shape
    med = np.full((n, L, W), np.nan, dtype=float)
    valid = np.zeros(n, dtype=bool)
    n_beats = np.zeros(n, dtype=int)
    for k in range(n):
        pk = np.asarray(used_peaks[k], dtype=int)
        if pk.size < min_beats:
            continue
        _, used, _ = build_median_beat(x_sig[k], pk, fs, pre_ms, post_ms, rr_frac, min_beats)
        if used.size < min_beats:
            continue
        m_k, used_sig, _ = build_median_beat(x_sig[k], used, fs, pre_ms, post_ms, rr_frac, min_beats)
        if used_sig.size < min_beats:
            continue
        med[k] = m_k
        valid[k] = True
        n_beats[k] = int(used.size)

    if reference_morph is not None:
        reference_med_beats = reference_morph.median_beats
    ref = med if reference_med_beats is None else np.asarray(reference_med_beats, dtype=float)

    res = measure_median_beats(
        np.where(np.isfinite(med), med, 0.0),
        fs,
        lead_names,
        cfg,
        reference=np.where(np.isfinite(ref), ref, 0.0),
    )
    res.median_beats = med
    res.n_beats = n_beats
    res.beat_valid = valid
    res.delineation_ok = res.delineation_ok & valid
    for arr_name in ("st_j", "st60", "st40", "t_amp", "qrs_amp", "r_amp", "baseline",
                     "s_depth_mv", "q_dur_ms", "q_depth_mv"):
        arr = getattr(res, arr_name)
        arr[~valid] = np.nan
    res.t_polarity[~valid] = 0
    for arr_name in ("qrs_onset_ms", "j_point_ms", "qrs_duration_ms"):
        arr = getattr(res, arr_name)
        arr[~valid] = np.nan
    return res


def interpretations_to_arrays(interps) -> Tuple[np.ndarray, np.ndarray]:
    """Convert list of ``Interpretation`` objects -> ``(present, assessable)`` (N, 7) bool arrays."""
    n = len(interps)
    m = len(STATEMENTS)
    present = np.zeros((n, m), dtype=bool)
    assessable = np.zeros((n, m), dtype=bool)
    for i, interp in enumerate(interps):
        for j, name in enumerate(STATEMENTS):
            val = interp.present(name)
            if val is not None:
                assessable[i, j] = True
                present[i, j] = bool(val)
    return present, assessable


def build_8lead_waveform(real_x8: np.ndarray, pred_7: np.ndarray) -> np.ndarray:
    """Combine observed real Lead I ``(N, 8, T)`` slice 0 with generated 7 leads ``(N, 7, T)``."""
    lead_i = np.asarray(real_x8[:, :1, :], dtype=np.float32)
    gen7 = np.asarray(pred_7, dtype=np.float32)
    if gen7.shape[0] != lead_i.shape[0] or gen7.shape[2] != lead_i.shape[2]:
        raise ValueError(f"shape mismatch: lead_i={lead_i.shape} pred={gen7.shape}")
    return np.concatenate([lead_i, gen7], axis=1)


def select_primary_lambda(summary_df: pd.DataFrame) -> dict:
    """Apply pre-registered lambda selection rule mechanically (ANALYSIS_PLAN_V5 §6)."""
    sub = summary_df[(summary_df["arch"] == "unet") & (summary_df["objective"] == "l1")].copy()
    sub = sub.sort_values("lam")
    row0 = sub[np.isclose(sub["lam"], 0.0)]
    if row0.empty:
        return {"selected_lambda": 0.12, "fallback": True, "reason": "no lambda=0 baseline found"}
    sens0 = float(row0["mi_sens_aligned_mean"].iloc[0])
    sd0 = float(row0["mi_sens_aligned_sd"].iloc[0])
    phys0 = float(row0["physok_mean"].iloc[0])

    candidates = []
    for _, r in sub.iterrows():
        lam = float(r["lam"])
        if lam <= 0.0:
            continue
        gain = float(r["mi_sens_aligned_mean"]) - sens0
        if np.isfinite(gain) and np.isfinite(sd0) and gain > sd0:
            candidates.append((lam, float(phys0 - float(r["physok_mean"])), gain))

    if not candidates:
        return {
            "selected_lambda": 0.12,
            "fallback": True,
            "reason": "no lambda achieved MI sensitivity gain > Fold 8/9 seed SD over lambda=0; applying V4 fallback 0.12",
            "sens0": sens0,
            "sd0": sd0,
        }
    best = min(candidates, key=lambda t: (t[1], t[0]))
    return {
        "selected_lambda": float(best[0]),
        "fallback": False,
        "reason": "smallest lambda exceeding Fold 8/9 MI sensitivity seed SD with minimal PhysOK loss",
        "mi_sens_gain": float(best[2]),
        "physok_loss": float(best[1]),
        "sens0": sens0,
        "sd0": sd0,
    }


def compute_morph_hgb_features(x8: np.ndarray, cfg, peaks_100: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract canonical 100 Hz 8-lead morphology feature matrix (N, F) and finite mask."""
    leads8 = list(cfg.get("leads.independent"))
    morph = measure_with_cached_peaks(x8, float(cfg.get("sampling.analysis_hz")), leads8, cfg, peaks_100)
    clf = MorphologyClassifier(cfg=cfg)
    cols = []
    for name in clf.FEATURES:
        v = np.asarray(getattr(morph, name), dtype=float)
        if v.ndim == 1:
            v = v[:, None]
        cols.append(v)
    X = np.concatenate(cols, axis=1)
    valid = np.isfinite(X).all(axis=1) & np.asarray(morph.delineation_ok, dtype=bool)
    return X, valid


def fit_score_morph_hgb(
    X_tr: np.ndarray,
    valid_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    valid_val: np.ndarray,
    seed: int,
    cfg,
) -> np.ndarray:
    """Fit HistGradientBoostingClassifier on finite training morphology features; return probs (NaN where invalid)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(
        max_iter=int(cfg.get("models.evaluator.morph_hgb.max_iter")),
        learning_rate=float(cfg.get("models.evaluator.morph_hgb.learning_rate")),
        min_samples_leaf=20,
        random_state=int(seed),
    )
    clf.fit(X_tr[valid_tr], np.asarray(y_tr[valid_tr], dtype=int))
    out = np.full(len(X_val), np.nan, dtype=float)
    if np.any(valid_val):
        p = clf.predict_proba(X_val[valid_val])
        out[valid_val] = p[:, 1] if p.shape[1] > 1 else p[:, 0]
    return out


def compute_fold9_imprinting(
    real_x8_tr: np.ndarray,
    y5_tr: np.ndarray,
    peaks_tr_100: Sequence[np.ndarray],
    real_x8_f9: np.ndarray,
    y5_f9: np.ndarray,
    peaks_f9_100: Sequence[np.ndarray],
    pred_l1_f9: np.ndarray,
    pred_aux_f9: np.ndarray,
    prob_l1_f9: np.ndarray,
    prob_aux_f9: np.ndarray,
    arch: str,
    cfg,
    n_permutations: int = 1000,
    n_sims: int = 20,
) -> dict:
    """Run beat-aligned template imprinting test + positive controls for one generator family (fixes C4 & M5)."""
    pre_ms, post_ms = cfg.get("morphology.median_beat_ms")
    fs = float(cfg.get("sampling.analysis_hz"))
    pre, post = _ms(fs, -pre_ms), _ms(fs, post_ms)
    cls_tr = dominant_superclass(y5_tr)
    cls_f9 = dominant_superclass(y5_f9)

    by_cls: Dict[int, List[np.ndarray]] = {}
    T_len = real_x8_tr.shape[2]
    for i, pk in enumerate(peaks_tr_100):
        pk = np.asarray(pk, dtype=int)
        segs_list = [real_x8_tr[i, 1:, int(p) - pre : int(p) + post + 1]
                     for p in pk if int(p) - pre >= 0 and int(p) + post < T_len]
        if not segs_list:
            continue
        segs = np.stack(segs_list, axis=0)
        by_cls.setdefault(int(cls_tr[i]), []).append(np.median(segs, axis=0))
    med_by_cls = {k: np.median(np.stack(v, axis=0), axis=0) for k, v in by_cls.items() if v}
    if 0 not in med_by_cls:
        med_by_cls[0] = np.median(np.stack(list(med_by_cls.values()), axis=0), axis=0)
    diff_tpl = class_templates(med_by_cls, norm_label=0)
    max_cls = max([0, 1, 2, 3, 4])
    templates = [diff_tpl.get(c, None) for c in range(max_cls + 1)]

    deltas = np.asarray(pred_aux_f9, dtype=float) - np.asarray(pred_l1_f9, dtype=float)
    mask = np.asarray([len(pk) > 0 and cls_f9[i] != 0 and templates[cls_f9[i]] is not None
                       for i, pk in enumerate(peaks_f9_100)], dtype=bool)
    if int(mask.sum()) < 5:
        return {
            "arch": arch,
            "n_path_records": int(mask.sum()),
            "observed_cosine": float("nan"),
            "null_mean": float("nan"),
            "null_q95": float("nan"),
            "p_value": float("nan"),
            "mean_prob_gain_aux_minus_l1": float(np.nanmean(prob_aux_f9 - prob_l1_f9)),
            "power_0p0": float("nan"),
            "power_0p1": float("nan"),
            "power_0p25": float("nan"),
            "power_0p5": float("nan"),
        }

    idx = np.flatnonzero(mask)
    peaks_sub = [peaks_f9_100[i] for i in idx]
    imp = imprint_test(
        deltas[idx], templates, cls_f9[idx], peaks_sub, r_offset=pre,
        n_permutations=n_permutations, seed=42,
    )
    pwr = positive_control(
        deltas[idx], templates, cls_f9[idx], peaks_sub, r_offset=pre,
        amplitudes=(0.0, 0.1, 0.25, 0.5),
        n_permutations=min(200, n_permutations), n_sims=n_sims, seed=42,
    )
    return {
        "arch": arch,
        "n_path_records": int(len(idx)),
        "observed_cosine": float(imp.observed),
        "null_mean": float(imp.null_mean),
        "null_q95": float(imp.null_q95),
        "p_value": float(imp.p_value),
        "mean_prob_gain_aux_minus_l1": float(np.nanmean(prob_aux_f9 - prob_l1_f9)),
        "power_0p0": float(pwr.get(0.0, np.nan)),
        "power_0p1": float(pwr.get(0.1, np.nan)),
        "power_0p25": float(pwr.get(0.25, np.nan)),
        "power_0p5": float(pwr.get(0.5, np.nan)),
    }
