"""Stage 2A training CLI: D_aux, generators (UNet/ResNet + baselines), evaluators, and Fold 8a/8b DA.

Strictly restricted to Folds 1-7 (train), Fold 8 / 8a / 8b (val/DA), Fold 9 (dev).
Refuses Fold 10 or any path containing ``locked``. Supports ``--smoke``,
``--benchmark``, and ``--resume`` with atomic Drive syncing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from medrescope.config import Config  # noqa: E402
from medrescope.io.cache_beats import atomic_copy  # noqa: E402
from medrescope.models import build_generator  # noqa: E402
from medrescope.morphology.features import _ms  # noqa: E402
from medrescope.runlog import write_run_note  # noqa: E402
from medrescope.train.engine import TrainConfig, UnitSpec, is_done, mark_done, resolve_device, unit_dir  # noqa: E402
from medrescope.train.stage2_safety import (  # noqa: E402
    assert_unlocked_dev_only,
    dominant_superclass,
    extract_real_peaks,
    fit_predict_ridge_chunked,
    load_dev_bundles,
    make_synthetic_dev_bundles,
    train_generator_stage2,
    train_multitask_patch_transformer,
    train_multitask_resnet,
)


def _sync_unit(u_dir: Path, copy_root: Path | None, rel: Path) -> None:
    if copy_root is None:
        return
    dst_dir = copy_root / rel
    for fn in ("DONE.json", "history.csv", "best.pt", "pred_fold8.npy", "pred_fold9.npy", "meta.json"):
        src = u_dir / fn
        if src.is_file():
            dst = dst_dir / fn
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                atomic_copy(src, dst)


def _get_or_build_peaks(bundle, out_path: Path, cfg, fs: float) -> List[np.ndarray]:
    if out_path.is_file():
        z = np.load(out_path, allow_pickle=True)
        if list(z["record_ids"]) == bundle.record_ids.tolist():
            return [np.asarray(p, dtype=int) for p in z["peaks"]]
    t0 = time.perf_counter()
    peaks = extract_real_peaks(bundle.x, fs, bundle.channel_names, cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        record_ids=bundle.record_ids,
        peaks=np.array(peaks, dtype=object),
    )
    print(f"[peaks] cached {out_path.name} ({len(peaks)} records, {time.perf_counter() - t0:.1f}s)", flush=True)
    return peaks


def run_stage2_training(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    out_root = args.out_dir if args.out_dir is not None else cfg.path("paths.results") / (
        "stage2_safety_smoke" if args.smoke else "stage2_safety"
    )
    assert_unlocked_dev_only([], [out_root, args.copy_to], cfg)
    out_root.mkdir(parents=True, exist_ok=True)
    write_run_note(out_root, cfg)

    if args.smoke:
        bundles = make_synthetic_dev_bundles(cfg)
        seeds = [11]
        lam_grid = [0.0, 0.12]
        eval_seeds = [101]
        max_ep = 2
        da_ep = 2
        bs = 16
        resnet_lams = [0.0, 0.12]
        extra_objs = ["l2"]
    else:
        bundles = load_dev_bundles(cfg)
        seeds = list(args.seeds) if args.seeds else [int(s) for s in cfg.get("certify.seeds")]
        lam_grid = [float(x) for x in args.lambdas] if args.lambdas else [0.0, 0.03, 0.05, 0.12, 0.5]
        eval_seeds = [101, 202, 303]
        max_ep = int(args.epochs) if args.epochs > 0 else int(cfg.get("training.max_epochs"))
        da_ep = 25
        bs = int(args.batch_size) if args.batch_size > 0 else int(cfg.get("training.batch_size"))
        resnet_lams = [0.0, 0.12]
        extra_objs = ["l2", "huber"]

    train_b = bundles["train"]
    f8_b = bundles["fold8"]
    f8a_b = bundles["fold8a"]
    f8b_b = bundles["fold8b"]
    f9_b = bundles["fold9"]
    idx_8a = bundles["idx_8a"]

    device = resolve_device(cfg)
    tc = TrainConfig(
        max_epochs=max_ep,
        patience=2 if args.smoke else int(cfg.get("training.early_stopping.patience")),
        min_delta=float(cfg.get("training.early_stopping.min_delta")),
        lr=float(cfg.get("training.lr")),
        weight_decay=float(cfg.get("training.weight_decay")),
        device=device,
    )

    # Benchmark mode: time 1 unit (UNet L1 lambda=0, seed=seeds[0]) and report ETA.
    if args.benchmark:
        spec = UnitSpec(arch="unet", objective="l1", lam=0.0, seed=seeds[0], role="benchmark")
        u_dir = unit_dir(out_root, spec)
        t0 = time.perf_counter()
        train_generator_stage2(spec, train_b, f8_b, f9_b, cfg, u_dir, det_ckpt=None, tc=tc, batch_size=bs)
        dt = time.perf_counter() - t0
        hist_lines = (u_dir / "history.csv").read_text(encoding="utf-8").strip().splitlines()
        n_ep = max(1, len(hist_lines) - 1)
        report = {
            "device": device,
            "epochs_run": n_ep,
            "elapsed_s": dt,
            "sec_per_epoch": dt / n_ep,
            "estimated_total_40_units_min": (dt * 40.0) / 60.0,
        }
        (out_root / "benchmark_timing.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[benchmark] {json.dumps(report)}", flush=True)
        return 0

    # 1. Paired auxiliary detectors (D_aux, Folds 1-7 train -> Fold 8 early stop)
    det_ckpts: Dict[int, Path] = {}
    for seed in seeds:
        spec = UnitSpec(arch="resnet1d", objective="bce", lam=0.0, seed=seed, role="detector")
        u_dir = unit_dir(out_root, spec)
        ckpt = train_multitask_resnet(
            train_b.x, train_b.y6, f8_b.x, f8_b.y6, seed=seed,
            width=int(cfg.get("models.detector.width")),
            blocks=int(cfg.get("models.detector.blocks")),
            out_dir=u_dir, tc=tc, batch_size=bs, spec=spec,
        )
        det_ckpts[seed] = ckpt
        _sync_unit(u_dir, args.copy_to, Path("detector") / spec.name)
        print(f"[D_aux] ready {spec.name}", flush=True)

    # 2. Trivial Baselines: Ridge & Beat-Aligned Templates
    fs_100 = float(cfg.get("sampling.analysis_hz"))
    peaks_dir = out_root / "peaks_cache"
    pk_tr = _get_or_build_peaks(train_b, peaks_dir / "peaks_100hz_train.npz", cfg, fs_100)
    pk_8 = _get_or_build_peaks(f8_b, peaks_dir / "peaks_100hz_fold8.npz", cfg, fs_100)
    pk_9 = _get_or_build_peaks(f9_b, peaks_dir / "peaks_100hz_fold9.npz", cfg, fs_100)

    ridge_spec = UnitSpec(arch="ridge", objective="l1", lam=0.0, seed=0, role="generator")
    ridge_dir = unit_dir(out_root, ridge_spec)
    if not (args.resume and is_done(ridge_dir, ridge_spec) and (ridge_dir / "pred_fold9.npy").is_file()):
        ridge_dir.mkdir(parents=True, exist_ok=True)
        r_res = fit_predict_ridge_chunked(
            train_b.x, f8_b.x, f9_b.x,
            alphas=(0.1, 1.0, 10.0, 100.0, 1000.0),
            radius=int(cfg.get("models.generator.ridge.radius")),
        )
        np.save(ridge_dir / "pred_fold8.npy", r_res["pred_fold8"])
        np.save(ridge_dir / "pred_fold9.npy", r_res["pred_fold9"])
        mark_done(ridge_dir, ridge_spec, {"best_alpha": r_res["best_alpha"], "fold8_l1": r_res["fold8_l1"]})
    _sync_unit(ridge_dir, args.copy_to, Path("generator") / ridge_spec.name)
    print(f"[baseline] ready {ridge_spec.name}", flush=True)

    for tpl_kind in ("template_pop", "template_cls"):
        t_spec = UnitSpec(arch=tpl_kind, objective="l1", lam=0.0, seed=0, role="generator")
        t_dir = unit_dir(out_root, t_spec)
        if not (args.resume and is_done(t_dir, t_spec) and (t_dir / "pred_fold9.npy").is_file()):
            t_dir.mkdir(parents=True, exist_ok=True)
            tpl_gen = build_generator("template", cfg)
            if tpl_kind == "template_pop":
                y_tr_lbl = np.zeros(len(train_b.y5), dtype=int)
                y_8_lbl = np.zeros(len(f8_b.y5), dtype=int)
                y_9_lbl = np.zeros(len(f9_b.y5), dtype=int)
            else:
                y_tr_lbl = dominant_superclass(train_b.y5)
                y_8_lbl = dominant_superclass(f8_b.y5)
                y_9_lbl = dominant_superclass(f9_b.y5)
            tpl_gen.fit(train_b.x[:, 0, :], train_b.x[:, 1:, :], y_tr_lbl, pk_tr)
            p8 = tpl_gen.predict(f8_b.x[:, 0, :], labels=y_8_lbl, peaks_per_record=pk_8).astype(np.float16)
            p9 = tpl_gen.predict(f9_b.x[:, 0, :], labels=y_9_lbl, peaks_per_record=pk_9).astype(np.float16)
            np.save(t_dir / "pred_fold8.npy", p8)
            np.save(t_dir / "pred_fold9.npy", p9)
            mark_done(t_dir, t_spec, {"n_templates": len(tpl_gen.templates_), "oracle_labels": tpl_kind == "template_cls"})
        _sync_unit(t_dir, args.copy_to, Path("generator") / t_spec.name)
        print(f"[baseline] ready {t_spec.name}", flush=True)

    # 3. Neural generators: UNet lambda sweep + alternative recon losses + ResNet
    gen_specs: List[UnitSpec] = []
    for lam in lam_grid:
        for seed in seeds:
            gen_specs.append(UnitSpec(arch="unet", objective="l1", lam=float(lam), seed=seed,
                                      role="generator", detector_seed=seed if lam else None))
    for obj in extra_objs:
        for seed in seeds:
            gen_specs.append(UnitSpec(arch="unet", objective=obj, lam=0.0, seed=seed, role="generator"))
    for lam in resnet_lams:
        for seed in seeds:
            gen_specs.append(UnitSpec(arch="resnet", objective="l1", lam=float(lam), seed=seed,
                                      role="generator", detector_seed=seed if lam else None))

    for spec in gen_specs:
        u_dir = unit_dir(out_root, spec)
        det_ckpt = det_ckpts.get(spec.detector_seed) if spec.detector_seed is not None else None
        train_generator_stage2(spec, train_b, f8_b, f9_b, cfg, u_dir, det_ckpt=det_ckpt, tc=tc, batch_size=bs)
        _sync_unit(u_dir, args.copy_to, Path("generator") / spec.name)
        print(f"[generator] ready {spec.name}", flush=True)

    # 4. Evaluators trained on REAL Folds 1-7 (fixes C6: aligned vs independent)
    for es in eval_seeds:
        al_spec = UnitSpec(arch="aligned_resnet", objective="bce", lam=0.0, seed=es, role="evaluator")
        al_dir = unit_dir(out_root, al_spec)
        train_multitask_resnet(
            train_b.x, train_b.y6, f8_b.x, f8_b.y6, seed=es,
            width=int(cfg.get("models.evaluator.aligned.width")),
            blocks=int(cfg.get("models.evaluator.aligned.blocks")),
            out_dir=al_dir, tc=tc, batch_size=bs, spec=al_spec,
        )
        _sync_unit(al_dir, args.copy_to, Path("evaluator") / al_spec.name)

        pt_spec = UnitSpec(arch="patch_transformer", objective="bce", lam=0.0, seed=es, role="evaluator")
        pt_dir = unit_dir(out_root, pt_spec)
        train_multitask_patch_transformer(
            train_b.x, train_b.y6, f8_b.x, f8_b.y6, seed=es, cfg=cfg,
            out_dir=pt_dir, tc=tc, batch_size=bs, spec=pt_spec,
        )
        _sync_unit(pt_dir, args.copy_to, Path("evaluator") / pt_spec.name)
        print(f"[evaluator] ready seed={es}", flush=True)

    # 5. Domain-Adapted (DA) detectors: train strictly on Fold 8a (with internal 85/15 val), freeze threshold on Fold 8b
    da_targets = [
        ("unet", l) for l in (0.0, 0.12)
    ] + [("resnet", l) for l in (0.0, 0.12)]
    n8a = len(f8a_b.x)
    split_cut = max(1, int(round(0.85 * n8a)))
    for g_arch, lam in da_targets:
        for seed in seeds:
            g_spec = UnitSpec(arch=g_arch, objective="l1", lam=float(lam), seed=seed,
                              role="generator", detector_seed=seed if lam else None)
            g_dir = unit_dir(out_root, g_spec)
            p8 = np.load(g_dir / "pred_fold8.npy", allow_pickle=False).astype(np.float32)
            gen_8a = np.concatenate([f8a_b.x[:, :1, :], p8[idx_8a]], axis=1)
            da_spec = UnitSpec(arch=f"da_{g_arch}", objective="bce", lam=float(lam), seed=seed, role="da_detector")
            da_dir = unit_dir(out_root, da_spec)
            rng_da = np.random.default_rng(int(cfg.get("splits.ptbxl.val_sub_split_seed")) + seed)
            perm = rng_da.permutation(n8a)
            tr_i, va_i = perm[:split_cut], perm[split_cut:] if split_cut < n8a else perm[:1]
            tc_da = TrainConfig(
                max_epochs=da_ep,
                patience=2 if args.smoke else 5,
                min_delta=tc.min_delta,
                lr=tc.lr,
                weight_decay=tc.weight_decay,
                device=device,
            )
            train_multitask_resnet(
                gen_8a[tr_i], f8a_b.y6[tr_i], gen_8a[va_i], f8a_b.y6[va_i],
                seed=seed + 5000,
                width=int(cfg.get("models.evaluator.aligned.width")),
                blocks=int(cfg.get("models.evaluator.aligned.blocks")),
                out_dir=da_dir, tc=tc_da, batch_size=min(bs, len(tr_i)), spec=da_spec,
                extra_meta={"generator_unit": g_spec.name, "trained_on": "fold8a_only"},
            )
            _sync_unit(da_dir, args.copy_to, Path("da_detector") / da_spec.name)
            print(f"[DA] ready {da_spec.name}", flush=True)

    # Sync peak cache to Drive too if needed
    if args.copy_to is not None:
        for p in sorted(peaks_dir.glob("*.npz")):
            atomic_copy(p, args.copy_to / "peaks_cache" / p.name)
    return 0


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 2A safety & dissociation training CLI")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--benchmark", action="store_true", help="Time 1 UNet L1 seed and exit")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--lambdas", nargs="+", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    return run_stage2_training(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
