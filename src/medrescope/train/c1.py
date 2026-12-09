"""Stage 1 C1 backbone training, ECGFounder adapters, and Fold 8 summary alias selection."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..eval.summary import diagnosis_row, threshold_on_fold8
from ..models.detectors import build_patch_transformer, build_resnet_classifier
from ..models.founder_input import LEAD_ORDER, founder_filter
from ..models.leads import needs_referral
from ..stats.auc import roc_auc
from .engine import set_seed

C1_TASKS: Tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP", "referral")
REPORT_TASKS: Tuple[str, ...] = ("referral", "MI", "STTC", "CD", "HYP")

LEAD_SET_INDEP: Dict[str, List[str]] = {
    "I": ["I"],
    "I+II": ["I", "II"],
    "I+V2": ["I", "V2"],
    "I+II+V2": ["I", "II", "V2"],
    "all": ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"],
}

LEAD_SET_12: Dict[str, List[str]] = {
    "I": ["I"],
    "I+II": ["I", "II", "III", "aVR", "aVL", "aVF"],
    "I+V2": ["I", "V2"],
    "I+II+V2": ["I", "II", "III", "aVR", "aVL", "aVF", "V2"],
    "all": list(LEAD_ORDER),
}

ALIAS_NAMES = ("best_single", "I+II", "all")


def patient_dedup_indices(record_ids: np.ndarray, patient_ids: np.ndarray) -> np.ndarray:
    """Return sorted array indices keeping the earliest record_id per patient_id."""
    rec = np.asarray(record_ids, dtype=np.int64)
    pat = np.asarray(patient_ids, dtype=np.int64)
    best: Dict[int, Tuple[int, int]] = {}
    for idx, (r, p) in enumerate(zip(rec.tolist(), pat.tolist())):
        if p not in best or r < best[p][0]:
            best[p] = (r, idx)
    return np.asarray(sorted(v[1] for v in best.values()), dtype=int)


def make_targets(y5: np.ndarray, superclasses: Sequence[str]) -> np.ndarray:
    """Return (N, 6) float32 multi-label matrix: [NORM, MI, STTC, CD, HYP, referral]."""
    y5 = np.asarray(y5, dtype=np.float32)
    ref = needs_referral(y5, superclasses).astype(np.float32)[:, None]
    return np.concatenate([y5, ref], axis=1)


def zscore_founder_tensor(x12: np.ndarray, lead_set: str) -> np.ndarray:
    """Normalize a post-founder_filter (12, T) or (N, 12, T) tensor on observed leads only."""
    if lead_set not in LEAD_SET_12:
        raise KeyError(f"unknown lead_set '{lead_set}'; have {list(LEAD_SET_12)}")
    arr = np.asarray(x12, dtype=np.float32)
    keep_names = set(LEAD_SET_12[lead_set])
    keep = np.asarray([name in keep_names for name in LEAD_ORDER], dtype=bool)
    obs = arr[..., keep, :]
    mean = np.mean(obs, axis=(-2, -1), keepdims=True)
    std = np.std(obs, axis=(-2, -1), keepdims=True) + 1e-8
    normed = (arr - mean) / std
    out = np.array(normed, dtype=np.float32, copy=True)
    out[..., ~keep, :] = 0.0
    return out


def apply_indep_lead_mask(x8: np.ndarray, channel_names: Sequence[str], lead_set: str) -> np.ndarray:
    """Zero unobserved independent leads in an (8, T) or (N, 8, T) 100 Hz array."""
    if lead_set not in LEAD_SET_INDEP:
        raise KeyError(f"unknown lead_set '{lead_set}'; have {list(LEAD_SET_INDEP)}")
    keep_names = set(LEAD_SET_INDEP[lead_set])
    keep = np.asarray([name in keep_names for name in channel_names], dtype=bool)
    out = np.array(x8, dtype=np.float32, copy=True)
    out[..., ~keep, :] = 0.0
    return out


def _load_net1d_class(founder_repo: Path):
    net1d_path = Path(founder_repo) / "net1d.py"
    if not net1d_path.is_file():
        raise FileNotFoundError(f"ECGFounder net1d.py not found at {net1d_path}")
    spec = importlib.util.spec_from_file_location("ecgfounder_net1d", net1d_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.Net1D


def build_founder_model(
    kind: str, ckpt_path: Path, founder_repo: Path, n_classes: int, device: str
):
    """Construct Net1D (1-lead or 12-lead), load pretrained ECGFounder weights, replace head."""
    import torch
    import torch.nn as nn

    if kind not in ("founder1l", "founder12l"):
        raise ValueError(f"unknown founder kind '{kind}'")
    in_ch = 1 if kind == "founder1l" else 12
    Net1D = _load_net1d_class(founder_repo)
    model = Net1D(
        in_channels=in_ch,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=n_classes,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    sd = {k: v for k, v in sd.items() if not k.startswith("dense.")}
    model.load_state_dict(sd, strict=False)
    model.dense = nn.Linear(model.dense.in_features, n_classes)
    model.to(device)
    return model


def build_c1_backbone(
    family: str, n_leads: int, n_classes: int, cfg, device: str,
    founder_repo: Path | None = None, founder_models: Path | None = None,
):
    """Build a multi-label classifier for C1 (resnet1d, patch_transformer, or ECGFounder)."""
    if family == "resnet1d":
        model = build_resnet_classifier(
            n_leads=n_leads, n_out=n_classes,
            width=int(cfg.get("models.detector.width")),
            blocks=int(cfg.get("models.detector.blocks")),
        )
        return model.to(device)
    if family == "patch_transformer":
        model = build_patch_transformer(
            n_leads=n_leads, n_out=n_classes,
            dim=int(cfg.get("models.evaluator.transformer.dim")),
        )
        return model.to(device)
    if family == "founder1l":
        assert founder_repo is not None and founder_models is not None
        return build_founder_model(
            "founder1l", Path(founder_models) / "1_lead_ECGFounder.pth",
            Path(founder_repo), n_classes, device,
        )
    if family in ("founder12l_masked", "founder12l_perset"):
        assert founder_repo is not None and founder_models is not None
        return build_founder_model(
            "founder12l", Path(founder_models) / "12_lead_ECGFounder.pth",
            Path(founder_repo), n_classes, device,
        )
    raise KeyError(f"unknown C1 backbone family '{family}'")


def filter_founder_record(x8_mv: np.ndarray, fs: float, leads8: Sequence[str], cfg) -> np.ndarray:
    """Compute post-founder_filter (12, 5000) float16 for one raw 8-lead record."""
    from ..morphology.features import expand_standard_12
    from ..preprocess.signal import resample_to

    twelve, _ = expand_standard_12(np.asarray(x8_mv, dtype=float)[None, ...], leads8)
    twelve = twelve[0]
    target_fs = float(cfg.get("founder.fs_hz"))
    if abs(fs - target_fs) > 1e-6:
        twelve = resample_to(twelve, fs, target_fs)
    n_samples = int(cfg.get("founder.samples"))
    if twelve.shape[-1] > n_samples:
        twelve = twelve[:, :n_samples]
    elif twelve.shape[-1] < n_samples:
        twelve = np.pad(twelve, [(0, 0), (0, n_samples - twelve.shape[-1])])
    filtered = founder_filter(
        twelve, target_fs,
        notch_hz=float(cfg.get("founder.notch_hz")),
        notch_q=float(cfg.get("founder.notch_q")),
        band_low=float(cfg.get("founder.band_low_hz")),
        band_high=float(cfg.get("founder.band_high_hz")),
        band_order=int(cfg.get("founder.band_order")),
        baseline_s=float(cfg.get("founder.baseline_kernel_s")),
    )
    return filtered.astype(np.float16)


def unit_spec_hash(meta: dict) -> str:
    blob = json.dumps(meta, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def is_c1_done(unit_out: Path, meta: dict) -> bool:
    marker = unit_out / "DONE.json"
    if not marker.is_file():
        return False
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
        return saved.get("hash") == unit_spec_hash(meta)
    except Exception:
        return False


def _predict_probs(model, x_arr: np.ndarray, batch_size: int, device: str, amp: bool,
                   transform_fn=None) -> np.ndarray:
    import torch

    model.eval()
    probs_list = []
    use_amp = amp and device == "cuda"
    with torch.no_grad():
        for start in range(0, len(x_arr), batch_size):
            xb_np = x_arr[start : start + batch_size]
            if transform_fn is not None:
                xb_np = transform_fn(xb_np)
            xb = torch.from_numpy(np.ascontiguousarray(xb_np, dtype=np.float32)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
            probs_list.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def train_multilabel_classifier(
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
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
) -> Dict[str, object]:
    """Train a 6-task binary classifier with Fold 8 early stopping and save predictions."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    unit_out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    class _ArrayDS(Dataset):
        def __init__(self, x, y, fn=None):
            self.x = x
            self.y = y
            self.fn = fn

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            xi = self.x[i]
            if self.fn is not None:
                xi = self.fn(xi)
            return torch.from_numpy(np.ascontiguousarray(xi, dtype=np.float32)), torch.from_numpy(self.y[i])

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(_ArrayDS(x_train, y_train, train_transform), batch_size=batch_size,
                           shuffle=True, generator=g, drop_last=False)

    if head_lr is not None and any(n.startswith("dense.") for n, _ in model.named_parameters()):
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith("dense.")]
        head_params = [p for n, p in model.named_parameters() if n.startswith("dense.")]
        opt = torch.optim.AdamW(
            [{"params": backbone_params, "lr": lr}, {"params": head_params, "lr": head_lr}],
            weight_decay=weight_decay,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs))
    use_amp = amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    val_sets = eval_transforms or {"default": None}
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    ckpt_path = unit_out / "best.pt"

    def _val_bce() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for tf in val_sets.values():
                for start in range(0, len(x_val), batch_size):
                    xb_np = x_val[start : start + batch_size]
                    if tf is not None:
                        xb_np = tf(xb_np)
                    xb = torch.from_numpy(np.ascontiguousarray(xb_np, dtype=np.float32)).to(device)
                    yb = torch.from_numpy(y_val[start : start + batch_size]).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        logits = model(xb)
                        loss = F.binary_cross_entropy_with_logits(logits, yb)
                    losses.append(float(loss.item()) * len(xb))
        return sum(losses) / max(1, len(x_val) * len(val_sets))

    for epoch in range(max_epochs):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_sum += float(loss.item()) * len(xb)
            tr_n += len(xb)
        scheduler.step()

        val_loss = _val_bce()
        history.append({"epoch": epoch, "train_loss": tr_sum / max(1, tr_n), "val_loss": val_loss})
        if val_loss < best_val - min_delta:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    with open(unit_out / "history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_loss"])
        w.writeheader()
        w.writerows(history)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    preds8 = {}
    preds9 = {}
    for key, tf in val_sets.items():
        preds8[key] = _predict_probs(model, x_val, batch_size, device, amp, transform_fn=tf)
        preds9[key] = _predict_probs(model, x_eval9, batch_size, device, amp, transform_fn=tf)

    np.savez_compressed(unit_out / "pred_fold8.npz", **preds8)
    np.savez_compressed(unit_out / "pred_fold9.npz", **preds9)
    (unit_out / "DONE.json").write_text(
        json.dumps({"hash": unit_spec_hash(meta), "meta": meta, "best_epoch": best_epoch,
                    "best_val": best_val}, indent=2),
        encoding="utf-8",
    )
    return {"best_epoch": best_epoch, "best_val": best_val, "preds8": preds8, "preds9": preds9}


def write_summary_predictions(
    pred_dir: Path,
    method: str,
    cohort: str,
    y6: np.ndarray,
    probs6: np.ndarray,
    record_ids: np.ndarray,
    patient_ids: np.ndarray,
) -> List[Path]:
    """Write ``{cohort}__{method}__{task}.npz`` consumed by ``scripts/06_summarise.py``."""
    pred_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for task in REPORT_TASKS:
        col = C1_TASKS.index(task)
        out_path = pred_dir / f"{cohort}__{method}__{task}.npz"
        np.savez_compressed(
            out_path,
            y=np.asarray(y6[:, col], dtype=np.int8),
            scores=np.asarray(probs6[:, col], dtype=np.float32),
            method=np.array(method),
            task=np.array(task),
            cohort=np.array(cohort),
            record_ids=np.asarray(record_ids, dtype=np.int64),
            patient_ids=np.asarray(patient_ids, dtype=np.int64),
        )
        written.append(out_path)
    return written


def evaluate_probs_table(
    method: str,
    seed_label: str,
    y8: np.ndarray,
    probs8: np.ndarray,
    y9: np.ndarray,
    probs9: np.ndarray,
    target_specificity: float,
) -> List[dict]:
    """Compute Fold 8 and Fold 9 metrics using strictly Fold 8 thresholds."""
    rows = []
    for task in REPORT_TASKS:
        col = C1_TASKS.index(task)
        thr = threshold_on_fold8(y8[:, col], probs8[:, col], target_specificity)
        r8 = diagnosis_row("fold8", method, task, y8[:, col], probs8[:, col], thr)
        r9 = diagnosis_row("fold9", method, task, y9[:, col], probs9[:, col], thr)
        r8["seed"] = seed_label
        r9["seed"] = seed_label
        rows.extend([r8, r9])
    return rows


def select_best_single_and_write_aliases(
    pred_dir: Path, out_dir: Path | None = None, family_prefix: str | None = None
) -> Dict[str, dict]:
    """Pick ``best_single``, ``I+II``, and ``all`` STRICTLY by Fold 8 referral AUROC."""
    pred_dir = Path(pred_dir)
    candidates: Dict[str, Dict[str, float]] = {"best_single": {}, "I+II": {}, "all": {}}

    for p in sorted(pred_dir.glob("fold8__*__referral.npz")):
        z = np.load(p, allow_pickle=False)
        method = str(z["method"])
        if method in ALIAS_NAMES:
            continue
        if family_prefix is not None and not method.startswith(family_prefix):
            continue
        auc = roc_auc(z["y"], z["scores"])
        if method.endswith("_I"):
            candidates["best_single"][method] = auc
        elif method.endswith("_I+II"):
            candidates["I+II"][method] = auc
        elif method.endswith("_all"):
            candidates["all"][method] = auc

    selection: Dict[str, dict] = {}
    for alias, pool in candidates.items():
        if not pool:
            continue
        winner = max(sorted(pool.keys()), key=lambda m: (-1.0 if np.isnan(pool[m]) else float(pool[m])))
        selection[alias] = {"winner": winner, "fold8_referral_auroc": float(pool[winner]),
                            "candidates": pool}
        for cohort in ("fold8", "fold9"):
            for task in REPORT_TASKS:
                src = pred_dir / f"{cohort}__{winner}__{task}.npz"
                if not src.is_file():
                    continue
                z = np.load(src, allow_pickle=False)
                np.savez_compressed(
                    pred_dir / f"{cohort}__{alias}__{task}.npz",
                    y=z["y"],
                    scores=z["scores"],
                    method=np.array(alias),
                    task=z["task"],
                    cohort=z["cohort"],
                    record_ids=z["record_ids"],
                    patient_ids=z["patient_ids"],
                )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "alias_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return selection
