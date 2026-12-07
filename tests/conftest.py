import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from helpers import make_cfg  # noqa: E402
from medrescope.config import Config  # noqa: E402


@pytest.fixture(scope="session")
def base_cfg():
    return Config.load(ROOT / "configs" / "base.yaml")


@pytest.fixture(scope="session")
def analytic_cfg(base_cfg):
    """Hermetic config: our own detector, no optional neurokit version drift."""
    return make_cfg(
        base_cfg,
        **{
            "morphology.rpeak.method": "analytic",
            "morphology.delineate.method": "derivative_threshold",
            "physok.st_tolerance_mv": 0.05,
            "physok.t_concordance_min": 0.70,
            "physok.qrs_ratio_min": 0.65,
            "physok.qrs_ratio_max": 1.50,
        },
    )
