"""PTB-XL splits, patient-level.

Folds are the official ``strat_fold`` values, unchanged. Within a fold the unit
of analysis is the patient: the earliest ``ecg_id`` is kept. Fold 8 is split into
two patient-stratified halves with a fixed seed, because the domain-adapted
detector must train on 8a and freeze its threshold on 8b.

Held-out cohorts (Fold 10, the Chinese lock, SJLIFE) stay out of development by
convention: their caches live under ``data/locked/`` and development scripts do
not read that directory. The analysis plan is committed before the first test-set
run; that commit is the freeze. There is no code-level lock.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd


@dataclass
class PtbxlSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    val_a: pd.DataFrame
    val_b: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame
    locked: Dict[str, pd.DataFrame]

    def summary(self) -> Dict[str, int]:
        return {k: int(len(getattr(self, k))) for k in
                ("train", "val", "val_a", "val_b", "dev", "test")}


def load_metadata(path: str | Path) -> pd.DataFrame:
    meta = pd.read_csv(path)
    required = {"ecg_id", "patient_id", "strat_fold", "filename_hr"}
    missing = required - set(meta.columns)
    if missing:
        raise KeyError(f"ptbxl_database.csv is missing columns: {sorted(missing)}")
    return meta


def patient_level(df: pd.DataFrame, rule: str = "earliest") -> pd.DataFrame:
    """One record per patient. ``rule`` is 'earliest' or 'random' (tie-broken by ecg_id)."""
    df = df.sort_values(["patient_id", "ecg_id"])
    if rule == "earliest":
        return df.drop_duplicates("patient_id", keep="first").reset_index(drop=True)
    if rule == "random":
        return (df.sample(frac=1.0, random_state=0)
                  .sort_values(["patient_id", "ecg_id"], kind="stable")
                  .drop_duplicates("patient_id", keep="first")
                  .reset_index(drop=True))
    raise ValueError(f"unknown patient-level rule: {rule}")


def _stable_seed(seed: int, key: str) -> int:
    """Deterministic across processes: Python's hash() is salted for strings."""
    import hashlib

    return int(hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()[:8], 16)


def split_val_half(val: pd.DataFrame, seed: int, fraction: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Patient-stratified 8a/8b split.

    Stratification is on the patient's label combination, so the halves have the
    same class mix; if a stratum has one patient, it goes to 8b, which is the half
    that only ever sets a threshold.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be inside (0, 1)")
    label_col = "label_key" if "label_key" in val.columns else None
    strata = val[label_col] if label_col is not None else pd.Series("all", index=val.index)
    rng_ids = val.assign(_key=strata).sort_values(["_key", "patient_id"])
    a_idx, b_idx = [], []
    for key, grp in rng_ids.groupby("_key", sort=True):
        ids = list(grp.index)
        perm = pd.Series(ids).sample(frac=1.0, random_state=_stable_seed(seed, str(key))).tolist()
        if len(perm) == 1:
            b_idx.extend(perm)
            continue
        cut = max(1, int(round(len(perm) * fraction)))
        a_idx.extend(perm[:cut])
        b_idx.extend(perm[cut:])
    return val.loc[sorted(a_idx)].reset_index(drop=True), val.loc[sorted(b_idx)].reset_index(drop=True)


def make_splits(meta: pd.DataFrame, cfg, rule: str = "earliest") -> PtbxlSplits:
    s = cfg.get("splits.ptbxl")
    fold_of = meta["strat_fold"]

    def pick(folds):
        return patient_level(meta[fold_of.isin(list(folds))], rule)

    train = pick(s["train_folds"])
    val = pick([s["val_fold"]])
    dev = pick([s["dev_fold"]])
    test = pick([s["test_fold"]])
    val_a, val_b = split_val_half(val, int(s["val_sub_split_seed"]),
                                  float(s["val_sub_split_fraction"]))
    return PtbxlSplits(train=train, val=val, val_a=val_a, val_b=val_b, dev=dev, test=test,
                       locked={"fold10": test})
