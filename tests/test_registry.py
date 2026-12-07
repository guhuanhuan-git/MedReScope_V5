from __future__ import annotations

import json

import pytest

from medrescope.registry import NumberEntry, NumberRegistry


def build():
    reg = NumberRegistry()
    reg.add_value(
        "fold10_st_diff_mean",
        0.00963,
        source_file="results/run_x/fold10_paired.csv",
        selector="metric==ST_MAE & cohort==fold10 | mean(diff)",
        producer="medrescope.stats.paired.paired_bootstrap_ci",
        run_id="run_x",
        fmt="{:.4f}",
        unit="mV",
    )
    reg.add_value(
        "fold10_n_patients",
        1904,
        source_file="results/run_x/cohorts.csv",
        selector="cohort==fold10 | n_unique",
        producer="medrescope.splits.registry",
        run_id="run_x",
        fmt="{:,.0f}",
    )
    return reg


def test_render_replaces_placeholders():
    reg = build()
    text = reg.render("Δ = {{fold10_st_diff_mean}} mV in {{fold10_n_patients}} patients")
    assert text == "Δ = 0.0096 mV in 1,904 patients"


def test_missing_placeholder_is_an_error():
    reg = build()
    with pytest.raises(KeyError, match="no registry entry"):
        reg.render("{{not_a_key}}")
    assert reg.missing_placeholders("{{fold10_st_diff_mean}} {{nope}}") == ["nope"]


def test_unverified_numbers_detected():
    reg = build()
    bad = reg.unverified_numbers("We found 0.0096 mV in 1,904 patients and 0.0312 mV elsewhere.",
                                 allow={"2"})
    assert bad == ["0.0312"]


def test_roundtrip(tmp_path):
    reg = build()
    path = tmp_path / "NUMBERS_REGISTRY.json"
    reg.to_json(path, run_id="run_x")
    payload = json.loads(path.read_text())
    assert payload["n_entries"] == 2
    again = NumberRegistry.from_json(path)
    assert again.digest() == reg.digest()
