"""Config resolution: no absolute path may appear in code, only in the environment."""

from __future__ import annotations

from pathlib import Path

import pytest

from medrescope.config import Config, REPO_ROOT


def test_paths_resolve_to_the_repo_under_the_default_data_root():
    cfg = Config.load(REPO_ROOT / "configs" / "base.yaml")
    raw = cfg.path("paths.raw")
    assert raw == REPO_ROOT / "data" / "raw"
    assert cfg.path("paths.ptbxl") == REPO_ROOT / "data" / "raw" / "ptbxl"
    assert not Path(cfg.get("paths.ptbxl")).is_absolute()


def test_data_root_is_overridable_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path / "ssd"))
    cfg = Config.load(REPO_ROOT / "configs" / "base.yaml")
    assert cfg.path("paths.raw") == tmp_path / "ssd" / "raw"
    assert cfg.path("paths.china") == tmp_path / "ssd" / "raw" / "china"


def test_absolute_data_root_is_honoured(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path))
    cfg = Config.load(REPO_ROOT / "configs" / "base.yaml")
    p = cfg.path("paths.data_root")
    assert p == tmp_path


def test_cyclic_reference_raises():
    with pytest.raises(ValueError):
        Config({"a": "${b}", "b": "${a}"}, Path("x.yaml"))


def test_unset_placeholder_is_none_not_zero():
    """A null threshold must stay null, so physok() can refuse to run."""
    cfg = Config({"physok": {"st_tolerance_mv": None}}, Path("x.yaml"))
    assert cfg.get("physok.st_tolerance_mv") is None


def test_calibrated_physok_bounds_in_base_yaml():
    cfg = Config.load(REPO_ROOT / "configs" / "base.yaml")
    assert cfg.get("physok.st_tolerance_mv") == pytest.approx(0.050)
    assert cfg.get("physok.t_concordance_min") == pytest.approx(0.70)
    assert cfg.get("physok.qrs_ratio_min") == pytest.approx(0.65)
    assert cfg.get("physok.qrs_ratio_max") == pytest.approx(1.50)
    strict = cfg.get("physok.sensitivity_bands.strict")
    assert strict == {
        "st_tolerance_mv": 0.035,
        "t_concordance_min": 0.75,
        "qrs_ratio_min": 0.70,
        "qrs_ratio_max": 1.40,
    }
    lenient = cfg.get("physok.sensitivity_bands.lenient")
    assert lenient == {
        "st_tolerance_mv": 0.075,
        "t_concordance_min": 0.65,
        "qrs_ratio_min": 0.60,
        "qrs_ratio_max": 1.60,
    }
