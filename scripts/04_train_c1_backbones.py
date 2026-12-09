"""Stage 1 C1 backbone training & Fold 8/9 evaluation CLI.

Trains multi-label classifiers (NORM, MI, STTC, CD, HYP, referral) on PTB-XL Folds 1-7
with early stopping and operating thresholds selected strictly on patient-deduplicated
Fold 8, and evaluates on patient-deduplicated Fold 9. Refuses any ``locked`` path and
never reads Fold 10.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from medrescope.config import Config  # noqa: E402
from medrescope.io.cache_beats import atomic_copy  # noqa: E402
from medrescope.io.readers import read_wfdb_mv  # noqa: E402
from medrescope.runlog import write_run_note  # noqa: E402
from medrescope.train.c1 import (  # noqa: E402
    LEAD_SET_INDEP,
    apply_indep_lead_mask,
    build_c1_backbone,
    evaluate_probs_table,
    filter_founder_record,
    is_c1_done,
    make_targets,
    patient_dedup_indices,
    select_best_single_and_write_aliases,
    train_multilabel_classifier,
    write_summary_predictions,
    zscore_founder_tensor,
)
from medrescope.train.engine import resolve_device  # noqa: E402


def _has_locked(path: Path | None) -> bool:
    return path is not None and "locked" in {part.lower() for part in path.parts}


def _load_arrays_npz(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run 05_cache_beats.py first")
    z = np.load(path, allow_pickle=False)
    return {
        "x": np.asarray(z["x"], dtype=np.float32),
        "y": np.asarray(z["y"], dtype=np.int8),
        "record_ids": np.asarray(z["record_ids"], dtype=np.int64),
        "patient_ids": np.asarray(z["patient_ids"], dtype=np.int64),
        "channel_names": json.loads(str(z["channel_names"])),
    }


def _load_dev_100hz(cfg: Config) -> tuple[dict, dict, dict]:
    interim = cfg.path("paths.interim")
    train_parts = [_load_arrays_npz(interim / f"arrays_ptbxl_fold{f}.npz") for f in cfg.get("splits.ptbxl.train_folds")]
    train = {
        "x": np.concatenate([p["x"] for p in train_parts], axis=0),
        "y": np.concatenate([p["y"] for p in train_parts], axis=0),
        "record_ids": np.concatenate([p["record_ids"] for p in train_parts], axis=0),
        "patient_ids": np.concatenate([p["patient_ids"] for p in train_parts], axis=0),
        "channel_names": train_parts[0]["channel_names"],
    }
    f8 = _load_arrays_npz(interim / f"arrays_ptbxl_fold{int(cfg.get('splits.ptbxl.val_fold'))}.npz")
    f9 = _load_arrays_npz(interim / f"arrays_ptbxl_fold{int(cfg.get('splits.ptbxl.dev_fold'))}.npz")
    return train, f8, f9


def _founder_worker(payload: tuple) -> tuple[int, np.ndarray]:
    filename_hr, ptbxl_root, leads8, cfg = payload
    sig, fs, names, _ = read_wfdb_mv(Path(ptbxl_root) / filename_hr)
    x8 = np.asarray(sig[[names.index(l) for l in leads8]], dtype=float)
    return int(Path(filename_hr).stem.split("_")[0]), filter_founder_record(x8, float(fs), leads8, cfg)


def build_founder_cache(cfg: Config, workers: int = 2) -> Path:
    ptbxl_dir = cfg.path("paths.ptbxl")
    interim = cfg.path("paths.interim")
    fdir = interim / "founder_filtered"
    fdir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(ptbxl_dir / "ptbxl_database.csv")
    test_fold = int(cfg.get("splits.ptbxl.test_fold"))
    meta = meta[meta["strat_fold"] != test_fold].set_index("ecg_id")
    leads8 = list(cfg.get("leads.independent"))

    dev_folds = list(cfg.get("splits.ptbxl.train_folds")) + [
        int(cfg.get("splits.ptbxl.val_fold")),
        int(cfg.get("splits.ptbxl.dev_fold")),
    ]
    for fold in dev_folds:
        npy_path = fdir / f"founder_fold{fold}.npy"
        meta_json = fdir / f"meta_fold{fold}.json"
        arr_npz = interim / f"arrays_ptbxl_fold{fold}.npz"
        z = np.load(arr_npz, allow_pickle=False)
        rec_ids = np.asarray(z["record_ids"], dtype=np.int64)
        if npy_path.is_file() and meta_json.is_file():
            saved = json.loads(meta_json.read_text(encoding="utf-8"))
            if saved.get("record_ids") == rec_ids.tolist():
                print(f"[founder_cache fold {fold}] already built ({len(rec_ids)})", flush=True)
                continue
        t0 = time.perf_counter()
        tasks = [
            (str(meta.loc[int(rid), "filename_hr"]), ptbxl_dir, leads8, cfg)
            for rid in rec_ids.tolist()
        ]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                out_list = [res[1] for res in pool.map(_founder_worker, tasks, chunksize=32)]
        else:
            out_list = [_founder_worker(t)[1] for t in tasks]
        stacked = np.stack(out_list).astype(np.float16)
        np.save(npy_path, stacked)
        meta_json.write_text(json.dumps({"fold": fold, "record_ids": rec_ids.tolist()}), encoding="utf-8")
        dt = time.perf_counter() - t0
        print(f"[founder_cache fold {fold}] n={len(stacked)} shape={stacked.shape} elapsed={dt:.1f}s", flush=True)
    return fdir


def _load_dev_founder(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fdir = cfg.path("paths.interim") / "founder_filtered"
    tr_parts = [np.load(fdir / f"founder_fold{f}.npy", mmap_mode="r") for f in cfg.get("splits.ptbxl.train_folds")]
    tr_x = np.concatenate([np.asarray(p, dtype=np.float16) for p in tr_parts], axis=0)
    f8_x = np.load(fdir / f"founder_fold{int(cfg.get('splits.ptbxl.val_fold'))}.npy", allow_pickle=False)
    f9_x = np.load(fdir / f"founder_fold{int(cfg.get('splits.ptbxl.dev_fold'))}.npy", allow_pickle=False)
    return tr_x, f8_x, f9_x


def _synthetic_dev_100hz(cfg: Config) -> tuple[dict, dict, dict]:
    from synth import synth_leads

    leads8 = list(cfg.get("leads.independent"))

    def _make(n: int, seed_base: int) -> dict:
        xs, ys, rids, pids = [], [], [], []
        for i in range(n):
            cls = i % 3
            st = {0: 0.0, 1: 0.10, 2: -0.08}[cls]
            t_mv = -0.20 if cls == 2 else 0.25
            x, _ = synth_leads(st_mv=st, t_mv=t_mv, noise_mv=0.01, seed=seed_base + i)
            xs.append(x.astype(np.float32))
            ys.append([1 if cls == 0 else 0, 1 if cls == 1 else 0, 1 if cls == 2 else 0, 0, 0])
            rids.append(seed_base + i + 1)
            pids.append(seed_base + (i // 2) + 1 if i >= n - 4 else seed_base + i + 1)
        return {
            "x": np.stack(xs), "y": np.array(ys, dtype=np.int8),
            "record_ids": np.array(rids, dtype=np.int64),
            "patient_ids": np.array(pids, dtype=np.int64),
            "channel_names": leads8,
        }

    return _make(36, 0), _make(18, 1000), _make(18, 2000)


def _load_06_summarise():
    path = ROOT / "scripts" / "06_summarise.py"
    spec = importlib.util.spec_from_file_location("summarise_mod", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def run_c1(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    out_dir = args.out_dir if args.out_dir is not None else cfg.path("paths.results") / "c1_backbones"
    pred_dir = args.pred_dir if args.pred_dir is not None else cfg.path("paths.interim") / "predictions"
    if _has_locked(out_dir) or _has_locked(pred_dir) or _has_locked(args.copy_to):
        raise PermissionError("refusing to write C1 outputs under a locked path")

    if args.build_founder_cache:
        build_founder_cache(cfg, workers=args.workers)

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    write_run_note(out_dir, cfg)

    superclasses = list(cfg.get("labels.superclasses"))
    if args.smoke:
        d_tr, d_8, d_9 = _synthetic_dev_100hz(cfg)
        families = ["resnet1d", "patch_transformer"]
        lead_sets = ["I", "I+II", "all"]
        seeds = [11]
    else:
        d_tr, d_8, d_9 = _load_dev_100hz(cfg)
        all_fams = ["resnet1d", "patch_transformer", "founder1l", "founder12l_masked", "founder12l_perset"]
        fam_list = [args.family] if isinstance(args.family, str) else list(args.family)
        families = []
        for f in fam_list:
            for item in (all_fams if f == "all" else [f]):
                if item not in families:
                    families.append(item)
        lead_sets = list(args.lead_sets)
        seeds = list(args.seeds)

    idx8 = patient_dedup_indices(d_8["record_ids"], d_8["patient_ids"])
    idx9 = patient_dedup_indices(d_9["record_ids"], d_9["patient_ids"])
    y_tr = make_targets(d_tr["y"], superclasses)
    y_8 = make_targets(d_8["y"][idx8], superclasses)
    y_9 = make_targets(d_9["y"][idx9], superclasses)
    rec8, pat8 = d_8["record_ids"][idx8], d_8["patient_ids"][idx8]
    rec9, pat9 = d_9["record_ids"][idx9], d_9["patient_ids"][idx9]
    ch_names = d_tr["channel_names"]

    needs_founder = any(f.startswith("founder") for f in families)
    if needs_founder:
        fx_tr, fx_8_all, fx_9_all = _load_dev_founder(cfg)
        fx_8, fx_9 = fx_8_all[idx8], fx_9_all[idx9]

    device = resolve_device(cfg)
    target_spec = float(cfg.get("thresholds.target_specificity"))
    all_seed_rows: List[dict] = []
    # (method -> list of (probs8, probs9)) across seeds
    method_probs: Dict[str, List[tuple[np.ndarray, np.ndarray]]] = {}

    for fam in families:
        is_founder = fam.startswith("founder")
        ep = args.epochs if args.epochs > 0 else (2 if args.smoke else (12 if is_founder else 35))
        pat = 2 if args.smoke else (4 if is_founder else 6)
        bs = args.batch_size if args.batch_size > 0 else (32 if is_founder else 128)
        lr = 1e-4 if is_founder else float(cfg.get("training.lr"))
        head_lr = 1e-3 if is_founder else None

        if fam == "founder12l_masked":
            run_sets = ["MASKED"]
        elif fam == "founder1l":
            run_sets = ["I"] if "I" in lead_sets else []
        else:
            run_sets = lead_sets

        for ls in run_sets:
            if not is_founder:
                xtr = apply_indep_lead_mask(d_tr["x"], ch_names, ls)
                x8 = apply_indep_lead_mask(d_8["x"][idx8], ch_names, ls)
                x9 = apply_indep_lead_mask(d_9["x"][idx9], ch_names, ls)
                train_tf, eval_tfs = None, None
            elif fam == "founder1l":
                xtr = fx_tr
                x8, x9 = fx_8, fx_9
                train_tf = lambda xi: zscore_founder_tensor(xi, "I")[:1]
                eval_tfs = {"I": lambda xb: zscore_founder_tensor(xb, "I")[:, :1, :]}
            elif fam == "founder12l_perset":
                xtr = fx_tr
                x8, x9 = fx_8, fx_9
                train_tf = lambda xi, _ls=ls: zscore_founder_tensor(xi, _ls)
                eval_tfs = {ls: lambda xb, _ls=ls: zscore_founder_tensor(xb, _ls)}
            else:  # founder12l_masked
                xtr = fx_tr
                x8, x9 = fx_8, fx_9
                rng_mask = np.random.default_rng(args.seeds[0] if args.seeds else 11)
                mask_choices = tuple(LEAD_SET_INDEP.keys())
                train_tf = lambda xi: zscore_founder_tensor(
                    xi, mask_choices[int(rng_mask.integers(0, len(mask_choices)))]
                )
                eval_tfs = {
                    mls: (lambda xb, _mls=mls: zscore_founder_tensor(xb, _mls))
                    for mls in mask_choices
                }

            for seed in seeds:
                unit_name = f"{fam}_{ls}_seed{seed}".replace("+", "p")
                u_dir = out_dir / "units" / unit_name
                meta = {"family": fam, "lead_set": ls, "seed": int(seed), "epochs": ep, "batch_size": bs}

                if args.resume and is_c1_done(u_dir, meta) and (u_dir / "pred_fold8.npz").is_file():
                    z8 = np.load(u_dir / "pred_fold8.npz", allow_pickle=False)
                    z9 = np.load(u_dir / "pred_fold9.npz", allow_pickle=False)
                    p8_dict = {k: z8[k] for k in z8.files}
                    p9_dict = {k: z9[k] for k in z9.files}
                    print(f"[c1] skip {unit_name} (done)", flush=True)
                else:
                    print(f"[c1] train {unit_name} device={device} ep={ep} bs={bs}", flush=True)
                    model = build_c1_backbone(
                        fam, n_leads=len(ch_names), n_classes=len(y_8[0]), cfg=cfg, device=device,
                        founder_repo=args.founder_repo, founder_models=args.founder_models,
                    )
                    res = train_multilabel_classifier(
                        model, xtr, y_tr, x8, y_8, x9, u_dir, meta,
                        seed=seed, device=device, max_epochs=ep, patience=pat,
                        min_delta=float(cfg.get("training.early_stopping.min_delta")),
                        batch_size=bs, lr=lr, head_lr=head_lr,
                        weight_decay=float(cfg.get("training.weight_decay")),
                        amp=args.amp, train_transform=train_tf, eval_transforms=eval_tfs,
                    )
                    p8_dict, p9_dict = res["preds8"], res["preds9"]

                if fam == "founder12l_masked":
                    for mls, p8 in p8_dict.items():
                        mname = f"{fam}_{mls}"
                        p9 = p9_dict[mls]
                        method_probs.setdefault(mname, []).append((p8, p9))
                        all_seed_rows.extend(
                            evaluate_probs_table(mname, str(seed), y_8, p8, y_9, p9, target_spec)
                        )
                else:
                    key = ls if is_founder else "default"
                    mname = f"{fam}_{ls}"
                    p8, p9 = p8_dict[key], p9_dict[key]
                    method_probs.setdefault(mname, []).append((p8, p9))
                    all_seed_rows.extend(
                        evaluate_probs_table(mname, str(seed), y_8, p8, y_9, p9, target_spec)
                    )

    for mname, pair_list in sorted(method_probs.items()):
        avg8 = np.mean([p[0] for p in pair_list], axis=0)
        avg9 = np.mean([p[1] for p in pair_list], axis=0)
        write_summary_predictions(pred_dir, mname, "fold8", y_8, avg8, rec8, pat8)
        write_summary_predictions(pred_dir, mname, "fold9", y_9, avg9, rec9, pat9)
        all_seed_rows.extend(
            evaluate_probs_table(mname, "ensemble_mean", y_8, avg8, y_9, avg9, target_spec)
        )

    seed_csv = out_dir / "c1_seed_metrics.csv"
    new_df = pd.DataFrame(all_seed_rows)
    if seed_csv.is_file() and not new_df.empty:
        old_df = pd.read_csv(seed_csv, dtype={"seed": str})
        new_df["seed"] = new_df["seed"].astype(str)
        merged_df = pd.concat([old_df, new_df], ignore_index=True)
        merged_df = merged_df.drop_duplicates(subset=["cohort", "method", "task", "seed"], keep="last")
        merged_df.to_csv(seed_csv, index=False)
    else:
        new_df.to_csv(seed_csv, index=False)
    select_best_single_and_write_aliases(pred_dir, out_dir=out_dir)

    if not args.smoke and (pred_dir == cfg.path("paths.interim") / "predictions"):
        mod06 = _load_06_summarise()
        mod06.main()

    if args.copy_to is not None:
        atomic_copy(seed_csv, args.copy_to / "c1_seed_metrics.csv")
        if (out_dir / "alias_selection.json").is_file():
            atomic_copy(out_dir / "alias_selection.json", args.copy_to / "alias_selection.json")
        pred_drive = args.copy_to / "predictions"
        for p in sorted(pred_dir.glob("*.npz")):
            atomic_copy(p, pred_drive / p.name)
        summary_src = ROOT / "results" / "summary"
        for sname in ("diagnosis.csv", "gap.csv"):
            sp = summary_src / sname
            if sp.is_file():
                atomic_copy(sp, args.copy_to / "summary" / sname)

    return 0


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Stage 1 C1 backbones across lead sets (Folds 1-7/8/9)")
    ap.add_argument(
        "--family",
        nargs="+",
        choices=["resnet1d", "patch_transformer", "founder1l", "founder12l_masked", "founder12l_perset", "all"],
        default=["all"],
    )
    ap.add_argument("--lead-sets", nargs="+", default=["I", "I+II", "I+V2", "I+II+V2", "all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--build-founder-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--founder-repo", type=Path, default=Path("/content/external/ECGFounder"))
    ap.add_argument("--founder-models", type=Path, default=Path("/content/models"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--pred-dir", type=Path, default=None)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    return run_c1(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
