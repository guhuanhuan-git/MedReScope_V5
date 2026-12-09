"""BeatDiff beat tensor, and nothing else.

The NeurIPS 2024 paper specifies the crop exactly: resample to 250 Hz, then the
window [R − 192 ms, R + 512 ms], which is 176 samples. Leads are I, II, III,
V1–V6. Augmented leads are not modelled; they are derived when a 12-lead
statement is needed.

Posterior sampling is EM-BeatDiff in LisaBedin/BeatDiff. This repository does
not reimplement that sampler. ``BeatDiffSampler`` checks that the checkout and
the beat tensor match the paper, and refuses to invent draws.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from ..preprocess.signal import resample_to

BEAT_LEADS = ["I", "II", "III", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 250.0
PRE_MS = 192.0
POST_MS = 512.0
N_SAMPLES = 176


def crop_beat(x: np.ndarray, r_index: int, fs: float, lead_names: Sequence[str]) -> np.ndarray:
    """Return one beat, shape (9, 176), in the BeatDiff lead order.

    ``x`` is (leads, time). ``r_index`` is the R peak in ``x``'s own sampling rate.
    """
    names = list(lead_names)
    if "III" not in names:
        if "I" not in names or "II" not in names:
            raise ValueError("III is missing and cannot be derived without I and II")
        third = x[names.index("II")] - x[names.index("I")]
        x = np.concatenate([x, third[None, :]], axis=0)
        names = names + ["III"]
    missing = [lead for lead in BEAT_LEADS if lead not in names]
    if missing:
        raise ValueError(f"BeatDiff crop needs {missing}")
    ordered = np.stack([x[names.index(lead)] for lead in BEAT_LEADS], axis=0)
    if abs(fs - FS) > 1e-6:
        ordered = resample_to(ordered, fs, FS)
        r_index = int(round(r_index * FS / fs))
    pre = int(round(PRE_MS * FS / 1000.0))
    post = int(round(POST_MS * FS / 1000.0))
    if pre + post != N_SAMPLES:
        raise RuntimeError("the BeatDiff window is no longer 176 samples")
    start = r_index - pre
    stop = r_index + post
    if start < 0 or stop > ordered.shape[-1]:
        raise ValueError("R peak is too close to the edge for a 176-sample beat")
    beat = ordered[:, start:stop]
    if beat.shape != (len(BEAT_LEADS), N_SAMPLES):
        raise RuntimeError(f"beat shape {beat.shape} is not (9, 176)")
    if not np.isfinite(beat).all():
        raise ValueError("beat crop has NaN or Inf")
    return beat.astype(np.float32)


class BeatDiffSampler:
    """Holder for a local BeatDiff checkout. It does not sample by itself."""

    def __init__(self, repo: str | Path):
        self.repo = Path(repo)
        entry = self.repo / "EMbeat_diff_inpainting.py"
        if not entry.is_file():
            raise FileNotFoundError(
                f"{entry} is not present. Clone LisaBedin/BeatDiff and point "
                "beatdiff.repo at it. Draws are not synthesised here."
            )

    def sample(self, beat: np.ndarray, observed: Sequence[str], k: int) -> np.ndarray:
        if tuple(beat.shape) != (len(BEAT_LEADS), N_SAMPLES):
            raise ValueError("beat must be (9, 176)")
        unknown = [lead for lead in observed if lead not in BEAT_LEADS]
        if unknown:
            raise ValueError(f"observed leads not in the BeatDiff set: {unknown}")
        if k < 1:
            raise ValueError("k must be positive")
        raise NotImplementedError(
            "EM-BeatDiff is called from the cloned repository once its weights "
            "and config are in place. This method checks the contract only."
        )
