"""Training engine: determinism, early stopping on Fold 8, resumable units.

Every training unit is one (architecture, objective, lambda, seed) cell. A unit is
skipped if its directory already holds a ``DONE.json`` whose specification hash
matches, so an interrupted overnight batch resumes instead of restarting (brief
§3.3). Early stopping monitors Fold 8 only; an evaluation fold reached through
this file would be a violation, so the loaders are passed in by the caller and
this module never touches labels of its own accord.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

import numpy as np

# Must be set before cuBLAS initialises, or deterministic mode cannot be honoured
# on CUDA (harmless elsewhere). Recorded here rather than in a shell profile so a
# fresh clone gets it automatically.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# --------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG. Called *before* the model is constructed (fixes N3)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover - torch is optional for non-torch paths
        pass


def pick_device(preferred: str | None = None) -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if preferred and preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(cfg) -> str:
    return pick_device(str(cfg.get("training.device", "auto")))


def loader_generator(seed: int):
    """Fixed generator for DataLoader shuffling, plus a worker init function."""
    import torch

    g = torch.Generator()
    g.manual_seed(seed)

    def init_worker(worker_id: int) -> None:
        base = seed + worker_id
        np.random.seed(base)
        random.seed(base)
        torch.manual_seed(base)

    return g, init_worker


# --------------------------------------------------------------------------
# unit bookkeeping
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class UnitSpec:
    arch: str
    objective: str
    lam: float
    seed: int
    role: str = "generator"
    detector_seed: int | None = None

    @property
    def name(self) -> str:
        lam = "0" if self.lam == 0 else f"{self.lam:g}".replace(".", "p")
        det = "" if self.detector_seed is None else f"_det{self.detector_seed}"
        return f"{self.role}_{self.arch}_{self.objective}_lam{lam}_seed{self.seed}{det}"

    def fingerprint(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def unit_dir(results_root: str | Path, spec: UnitSpec) -> Path:
    return Path(results_root) / spec.role / spec.name


def is_done(path: str | Path, spec: UnitSpec) -> bool:
    done = Path(path) / "DONE.json"
    if not done.is_file():
        return False
    try:
        return json.loads(done.read_text(encoding="utf-8"))["fingerprint"] == spec.fingerprint()
    except Exception:  # noqa: BLE001 - a corrupt marker means "not done"
        return False


def mark_done(path: str | Path, spec: UnitSpec, extra: Dict | None = None) -> Path:
    payload = {"fingerprint": spec.fingerprint(), "spec": asdict(spec),
               "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    payload.update(extra or {})
    p = Path(path) / "DONE.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


# --------------------------------------------------------------------------
# training loop
# --------------------------------------------------------------------------
@dataclass
class TrainConfig:
    max_epochs: int = 60
    patience: int = 8
    min_delta: float = 1e-5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"
    grad_clip: float = 1.0


@dataclass
class TrainResult:
    best_epoch: int
    best_val: float
    epochs_run: int
    history: List[Dict[str, float]] = field(default_factory=list)
    stopped_early: bool = False


def _move(obj, device):
    """Recursively move tensors in a batch (dict/list/tuple) to ``device``."""
    import torch

    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_move(v, device) for v in obj)
    return obj


def fit(model, loss_fn: Callable, train_loader, val_loader, tc: TrainConfig,
        out_dir: str | Path, log: Callable[[str], None] | None = None,
        monitor_fn: Callable | None = None) -> TrainResult:
    """Standard supervised loop with early stopping on the validation loss.

    ``monitor_fn`` lets a unit train on the total loss (reconstruction + auxiliary)
    while selecting its epoch on a *comparable* quantity. Without it, a run with a
    large lambda would be selected for diagnostic fit rather than reconstruction
    quality, and the lambda comparison would confound two stopping rules.
    """
    import torch

    monitor_fn = monitor_fn or loss_fn
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = tc.device
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)

    best = float("inf")
    best_epoch = -1
    bad = 0
    history: List[Dict[str, float]] = []
    stopped = False

    for epoch in range(tc.max_epochs):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for batch in train_loader:
            batch = _move(batch, device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch)
            loss.backward()
            if tc.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            tr_sum += float(loss.detach()) * _batch_size(batch)
            tr_n += _batch_size(batch)

        va = evaluate_loss(model, monitor_fn, val_loader, device)
        rec = {"epoch": epoch, "train_loss": tr_sum / max(1, tr_n), "val_loss": va}
        history.append(rec)
        if log:
            log(f"epoch {epoch:03d} train {rec['train_loss']:.6f} val {va:.6f}")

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
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    return TrainResult(best_epoch=best_epoch, best_val=best, epochs_run=len(history),
                       history=history, stopped_early=stopped)


def evaluate_loss(model, loss_fn: Callable, loader, device: str) -> float:
    import torch

    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, device)
            loss = loss_fn(model, batch)
            total += float(loss) * _batch_size(batch)
            n += _batch_size(batch)
    return total / max(1, n)


def _batch_size(batch) -> int:
    if isinstance(batch, dict):
        for v in batch.values():
            if hasattr(v, "shape"):
                return int(v.shape[0])
    if isinstance(batch, (list, tuple)) and batch and hasattr(batch[0], "shape"):
        return int(batch[0].shape[0])
    return 1


def _write_history(path: Path, history: Sequence[Dict[str, float]]) -> None:
    if not history:
        return
    keys = list(history[0].keys())
    lines = [",".join(keys)] + [",".join(str(r[k]) for k in keys) for r in history]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# prediction dumps
# --------------------------------------------------------------------------
def predict_to_npy(model, loader, path: str | Path, lead_axis: int = 1,
                   dtype=np.float16, lead_index: int | None = None) -> Path:
    """Stream predictions to a ``.npy`` in float16 (V4's caches are the reason).

    ``lead_index`` selects a single input channel (the generator sees Lead I only).
    Generated waveforms for a 12-lead cohort are large; float16 halves them and
    the storage decision is recorded in the run manifest of the calling script.
    """
    import torch

    path = Path(path)
    chunks = []
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"] if isinstance(batch, dict) else batch[0]
            if lead_index is not None:
                x = x[:, lead_index : lead_index + 1]
            y = model(x.to(device)).cpu().numpy()
            chunks.append(y.astype(dtype))
    arr = np.concatenate(chunks, axis=0)
    if lead_axis != 1:
        arr = np.moveaxis(arr, lead_axis, 1)
    np.save(path, arr)
    return path
