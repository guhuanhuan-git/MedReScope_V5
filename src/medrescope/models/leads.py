"""Which leads a model is allowed to see, and the asynchronous-watch case.

The single fine-tuned model is trained on a fixed list of lead sets, not on an
arbitrary mask. The separate per-set models use one entry of that list each.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .founder_input import LEAD_ORDER

# The sets named in the protocol. "all" is the 12 standard leads.
LEAD_SETS = {
    "I": ["I"],
    "I+II": ["I", "II"],
    "I+V2": ["I", "V2"],
    "I+II+V2": ["I", "II", "V2"],
    "all": list(LEAD_ORDER),
}

REFERRAL_CLASSES = ("MI", "STTC", "CD", "HYP")


def sample_lead_set(rng: np.random.Generator) -> str:
    names = list(LEAD_SETS)
    return names[int(rng.integers(0, len(names)))]


def apply_lead_set(x: np.ndarray, lead_names: Sequence[str], set_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Zero every lead not in the set. ``x`` is (..., leads, time)."""
    if set_name not in LEAD_SETS:
        raise KeyError(f"unknown lead set {set_name}; have {list(LEAD_SETS)}")
    keep = set(LEAD_SETS[set_name])
    names = list(lead_names)
    missing = keep - set(names)
    if missing:
        raise ValueError(f"lead set {set_name} needs {sorted(missing)}")
    mask = np.array([name in keep for name in names], dtype=bool)
    out = np.array(x, dtype=float, copy=True)
    out[..., ~mask, :] = 0.0
    return out, mask


def asynchronous_windows(x: np.ndarray, fs: float, lead_names: Sequence[str],
                         windows: dict[str, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Copy each named lead from its own time window and zero the rest of it.

    A watch records leads one after another. The default used by the protocol
    is lead I on [0, 5] s and lead II on [5, 10] s. Samples outside a lead's
    window are not observed; they are not filled with another lead's voltage.
    """
    x = np.asarray(x, dtype=float)
    names = list(lead_names)
    out = np.zeros_like(x)
    seen = np.zeros(x.shape[-1], dtype=bool)
    mask = np.zeros(len(names), dtype=bool)
    for lead, (start, end) in windows.items():
        i = names.index(lead)
        a = int(round(start * fs))
        b = int(round(end * fs))
        a = max(0, a)
        b = min(x.shape[-1], b)
        if b <= a:
            raise ValueError(f"empty window for {lead}: {(start, end)}")
        out[..., i, a:b] = x[..., i, a:b]
        seen[a:b] = True
        mask[i] = True
    if not seen.any():
        raise ValueError("asynchronous windows covered no samples")
    return out, mask


def needs_referral(y: np.ndarray, class_names: Sequence[str]) -> np.ndarray:
    """True when any of MI, STTC, CD, HYP is positive. ``y`` is (n, classes)."""
    y = np.asarray(y)
    idx = [list(class_names).index(name) for name in REFERRAL_CLASSES]
    return np.any(y[:, idx] > 0, axis=1)
