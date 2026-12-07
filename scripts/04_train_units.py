"""Stage E-G: train one unit (generator, auxiliary detector, or evaluator).

Every unit is a directory under ``results/<run_id>/<role>/<unit name>/`` holding
``best.pt``, ``history.csv``, the predictions (float16) and a ``DONE.json`` whose
fingerprint makes an interrupted batch resumable.

``--smoke`` runs a complete unit on synthetic waveforms, so the wiring can be
verified before the archives exist. Smoke output is marked as such in its manifest
and must never be quoted. With real data the script reads the interim cache
written by the data-preparation stage:

    interim/arrays_ptbxl_fold<N>.npz
        x             (n, 8, 1000) float32, mV, channels in base.yaml order
        y             (n, 5) int8, superclass indicators
        record_ids    (n,) int
        patient_ids   (n,) int
        channel_names json list of 8 lead names
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from medrescope.config import Config  # noqa: E402
from medrescope.io.dataset import Arrays, generator_lead_index, make_loader  # noqa: E402
from medrescope.models import build_evaluator, build_generator, build_resnet_classifier  # noqa: E402
from medrescope.objectives import morph_weight_mask, total_loss  # noqa: E402
from medrescope.run import RunContext  # noqa: E402
from medrescope.train import (  # noqa: E402
    TrainConfig,
    UnitSpec,
    fit,
    is_done,
    mark_done,
    predict_to_npy,
    resolve_device,
    set_seed,
    unit_dir,
)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_fold(cfg, name: str) -> Arrays:
    path = cfg.path("paths.interim") / f"arrays_{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Prepare the interim cache first (Stage B); the "
            "expected keys are documented at the top of this script. Until then use "
            "--smoke to verify the wiring."
        )
    z = np.load(path, allow_pickle=False)
    return Arrays(x=z["x"], y=z["y"], record_ids=z["record_ids"],
                  patient_ids=z["patient_ids"],
                  channel_names=json.loads(str(z["channel_names"])),
                  weights=z["morph_weights"] if "morph_weights" in z.files else None)


def synthetic_arrays(n: int = 48, seed: int = 0, names=None) -> Arrays:
    from synth import synth_leads

    names = names or ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    xs, ys = [], []
    for i in range(n):
        cls = i % 3
        st = {0: 0.0, 1: 0.08, 2: -0.06}[cls]
        x, _ = synth_leads(st_mv=st, t_mv=0.25, noise_mv=0.01, seed=seed + i)
        xs.append(x)
        ys.append([1 if cls == 0 else 0, 1 if cls == 1 else 0, 1 if cls == 2 else 0,
                   0, 0])
    return Arrays(x=np.stack(xs), y=np.array(ys, dtype=np.int8),
                  record_ids=np.arange(n), patient_ids=np.arange(n),
                  channel_names=names)


# --------------------------------------------------------------------------
# detectors
# --------------------------------------------------------------------------
def train_aux_detector(train: Arrays, val: Arrays, seed: int, cfg, out: Path,
                       smoke: bool):
    """D_aux: 8 measured leads -> superclass. Frozen when the generator trains."""
    set_seed(seed)
    model = build_resnet_classifier(
        n_leads=train.x.shape[1], width=int(cfg.get("models.detector.width")),
        blocks=int(cfg.get("models.detector.blocks")))
    tc = TrainConfig(max_epochs=2 if smoke else int(cfg.get("training.max_epochs")),
                     patience=int(cfg.get("training.early_stopping.patience")),
                     min_delta=float(cfg.get("training.early_stopping.min_delta")),
                     lr=float(cfg.get("training.lr")),
                     weight_decay=float(cfg.get("training.weight_decay")),
                     device=resolve_device(cfg))
    bs = int(cfg.get("training.batch_size"))
    tr = make_loader(train, bs, True, seed, task_col=1)
    va = make_loader(val, bs, False, seed, task_col=1)

    def loss_fn(m, batch):
        import torch.nn.functional as F

        return F.binary_cross_entropy_with_logits(m(batch["x"]), batch["y"].view(-1, 1))

    res = fit(model, loss_fn, tr, va, tc, out)
    return model, res


# --------------------------------------------------------------------------
# generator units
# --------------------------------------------------------------------------
def generator_loss_fn(kind: str, lam: float, detector, i_in: int, out_idx: np.ndarray,
                      cfg, weights_all=None):
    import torch

    def loss_fn(model, batch):
        x = batch["x"]
        lead1 = x[:, i_in : i_in + 1]
        pred = model(lead1)
        target = x[:, out_idx]
        weights = None if weights_all is None else weights_all[batch["idx"]]
        if lam and detector is not None:
            aux_in = torch.cat([lead1, pred], dim=1)
            with torch.no_grad():
                logits = detector(aux_in)
            return total_loss(pred, target, kind, aux_logits=logits, y=batch["y"], lam=lam)
        return total_loss(pred, target, kind, weights=weights,
                          huber_delta=float(cfg.get("objectives.huber_delta")))
    return loss_fn


def run_generator_unit(spec: UnitSpec, train: Arrays, val: Arrays, cfg, out: Path,
                       smoke: bool, log, root: Path | None = None) -> dict:
    import torch

    set_seed(spec.seed)  # before any module is constructed (fixes N3)
    i_in, out_idx = generator_lead_index(train)
    model = build_generator(spec.arch, cfg)

    detector = None
    if spec.lam and spec.detector_seed is not None:
        det_root = Path(root) if root is not None else out.parent.parent
        det_spec = UnitSpec(arch="resnet1d", objective="bce", lam=0.0,
                            seed=spec.detector_seed, role="detector")
        det_path = unit_dir(det_root, det_spec) / "best.pt"
        if not det_path.is_file():
            raise FileNotFoundError(
                f"auxiliary detector missing at {det_path}; train the detector role first "
                "(one detector per generator seed, paired)")
        detector = build_resnet_classifier(n_leads=train.x.shape[1],
                                          width=int(cfg.get("models.detector.width")),
                                          blocks=int(cfg.get("models.detector.blocks")))
        detector.load_state_dict(torch.load(det_path, map_location="cpu"))
        detector.to(resolve_device(cfg))
        detector.eval()
        for p in detector.parameters():
            p.requires_grad_(False)

    bs = int(cfg.get("training.batch_size"))
    tc = TrainConfig(max_epochs=2 if smoke else int(cfg.get("training.max_epochs")),
                     patience=int(cfg.get("training.early_stopping.patience")),
                     min_delta=float(cfg.get("training.early_stopping.min_delta")),
                     lr=float(cfg.get("training.lr")),
                     weight_decay=float(cfg.get("training.weight_decay")),
                     device=resolve_device(cfg))
    tr = make_loader(train, bs, True, spec.seed, task_col=1)
    va = make_loader(val, bs, False, spec.seed, task_col=1)
    weights_all = None
    if spec.objective == "morph_weighted":
        if train.weights is None:
            raise SystemExit(
                "morph_weighted needs per-sample weights derived from the canonical "
                "delineation (interim key 'morph_weights'); they are not recomputed here "
                "so the ST window keeps exactly one definition"
            )
        weights_all = torch.from_numpy(np.asarray(train.weights, dtype=np.float32))
    loss_fn = generator_loss_fn(spec.objective, spec.lam, detector, i_in, out_idx, cfg,
                                weights_all)
    monitor = generator_loss_fn(spec.objective, 0.0, None, i_in, out_idx, cfg, weights_all)
    res = fit(model, loss_fn, tr, va, tc, out, log=log, monitor_fn=monitor)

    pred_path = out / "pred_fold8.npy"
    model.to("cpu")
    predict_to_npy(model, va, pred_path, lead_index=i_in)
    return {"best_epoch": res.best_epoch, "best_val": res.best_val,
            "stopped_early": res.stopped_early, "pred": str(pred_path)}


def run_evaluator_unit(spec: UnitSpec, train: Arrays, val: Arrays, cfg, out: Path,
                       smoke: bool, log) -> dict:
    set_seed(spec.seed)
    model = build_evaluator(spec.arch, train.x.shape[1], cfg)
    if spec.arch == "morph_hgb":
        raise SystemExit(
            "morph_hgb trains on morphology features, not waveforms: use "
            "05_evaluate.py once the canonical features are cached per fold"
        )
    tc = TrainConfig(max_epochs=2 if smoke else int(cfg.get("training.max_epochs")),
                     patience=int(cfg.get("training.early_stopping.patience")),
                     min_delta=float(cfg.get("training.early_stopping.min_delta")),
                     lr=float(cfg.get("training.lr")),
                     weight_decay=float(cfg.get("training.weight_decay")),
                     device=resolve_device(cfg))
    bs = int(cfg.get("training.batch_size"))
    tr = make_loader(train, bs, True, spec.seed, task_col=1)
    va = make_loader(val, bs, False, spec.seed, task_col=1)

    def loss_fn(m, batch):
        import torch.nn.functional as F

        return F.binary_cross_entropy_with_logits(m(batch["x"]), batch["y"].view(-1, 1))

    res = fit(model, loss_fn, tr, va, tc, out, log=log)
    return {"best_epoch": res.best_epoch, "best_val": res.best_val,
            "stopped_early": res.stopped_early}


# --------------------------------------------------------------------------
# smoke
# --------------------------------------------------------------------------
def smoke(cfg, ctx: RunContext) -> int:
    names = list(cfg.get("leads.independent"))
    train = synthetic_arrays(n=36, seed=0, names=names)
    val = synthetic_arrays(n=18, seed=500, names=names)
    log = lambda m: print("  " + m)  # noqa: E731

    det_spec = UnitSpec(arch="resnet1d", objective="bce", lam=0.0, seed=11, role="detector")
    det_dir = unit_dir(ctx.path, det_spec)
    det_dir.mkdir(parents=True, exist_ok=True)
    print(f"[detector] {det_spec.name}")
    _, det_res = train_aux_detector(train, val, det_spec.seed, cfg, det_dir, smoke=True)
    mark_done(det_dir, det_spec, {"smoke": True})
    log(f"detector val loss {det_res.best_val:.4f}")

    for arch, kind, lam in (("unet", "l1", 0.0), ("unet", "l1", 0.12), ("ridge", "l1", 0.0)):
        spec = UnitSpec(arch=arch, objective=kind, lam=lam, seed=11, role="generator",
                        detector_seed=11 if lam else None)
        out = unit_dir(ctx.path, spec)
        out.mkdir(parents=True, exist_ok=True)
        print(f"[generator] {spec.name}")
        if arch in ("ridge", "template"):
            log("skipped in smoke: the trivial baselines need peak positions, "
                "exercised by tests/test_models.py")
            continue
        info = run_generator_unit(spec, train, val, cfg, out, smoke=True, log=log, root=ctx.path)
        mark_done(out, spec, {"smoke": True, **info})
        log(f"best epoch {info['best_epoch']} val {info['best_val']:.4f}")

    ev_spec = UnitSpec(arch="patch_transformer", objective="bce", lam=0.0, seed=11,
                       role="evaluator")
    out = unit_dir(ctx.path, ev_spec)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[evaluator] {ev_spec.name}")
    info = run_evaluator_unit(ev_spec, train, val, cfg, out, smoke=True, log=log)
    mark_done(out, ev_spec, {"smoke": True, **info})
    log(f"val loss {info['best_val']:.4f}")

    (ctx.path / "SMOKE_README.md").write_text(
        "# Smoke run\n\nThis directory was produced with `--smoke` on synthetic "
        "waveforms. It proves the training wiring executes and writes artifacts. "
        "It is not a result and must not be quoted anywhere.\n", encoding="utf-8")
    ctx.add_output(ctx.path / "SMOKE_README.md")
    print("\nSmoke run complete. Nothing here is a result.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="synthetic wiring check; no data needed")
    ap.add_argument("--arch", default=None, help="restrict to one architecture")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = Config.load(ROOT / "configs" / "base.yaml")
    run_id = "smoke_synthetic" if args.smoke else "stage_e_g"
    ctx = RunContext.start(ROOT / "results" / run_id, "units" if not args.smoke else "smoke",
                           cfg=cfg, require_clean_git=not args.smoke)
    if args.smoke:
        code = smoke(cfg, ctx)
        ctx.finish()
        return code

    train = load_fold(cfg, "ptbxl_fold1_7")
    val = load_fold(cfg, "ptbxl_fold8")
    seeds = [args.seed] if args.seed else list(cfg.get("training.seeds"))
    arches = [args.arch] if args.arch else ["unet", "resnet"]

    # detectors first: one per generator seed, paired
    for seed in seeds:
        spec = UnitSpec(arch="resnet1d", objective="bce", lam=0.0, seed=seed, role="detector")
        out = unit_dir(ctx.path, spec)
        if is_done(out, spec):
            print(f"skip {spec.name} (done)")
            continue
        train_aux_detector(train, val, seed, cfg, out, smoke=False)
        mark_done(out, spec, {"smoke": False})

    grid = list(cfg.get("training.lambda_grid"))
    for arch in arches:
        for kind in ("l1", "l2", "huber", "morph_weighted"):
            for lam in ([0.0] if kind != "l1" else grid):
                for seed in seeds:
                    spec = UnitSpec(arch=arch, objective=kind, lam=lam, seed=seed,
                                    role="generator",
                                    detector_seed=seed if lam else None)
                    out = unit_dir(ctx.path, spec)
                    if is_done(out, spec):
                        print(f"skip {spec.name} (done)")
                        continue
                    print(f"train {spec.name}")
                    info = run_generator_unit(spec, train, val, cfg, out, smoke=False, log=None, root=ctx.path)
                    mark_done(out, spec, {"smoke": False, **info})
    print(f"manifest: {ctx.finish()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
