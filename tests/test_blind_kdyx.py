"""Tests for Day 5 blind zero-shot KDYX second-site wind-farm generalization & falsification."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_blind_kdyx_validation as kdyx_mod
from weather_dsp.clutter_baselines import (
    FuzzyClutterConfig,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
    run_naive_rhohv_clutter_excision,
)
from weather_dsp.dataset import DATASET_CATALOG, build_clutter_features_from_sweep
from weather_dsp.models_clutter import load_clutter_checkpoint, predict_clutter_sweep

METRICS_PATH = ROOT / "out" / "day5_blind_kdyx" / "kdyx_blind_metrics.json"
FIG_PATH = ROOT / "out" / "day5_blind_kdyx" / "kdyx_blind_generalization.png"


def test_kdyx_strictly_disjoint_from_all_train_val_test_sites() -> None:
    """KDYX must never appear in any train, val, or held-out KDDC/KFWS catalog split."""
    sites = {spec.site for spec in DATASET_CATALOG}
    assert "KDYX" not in sites
    assert "KDDC" in sites
    assert "KFWS" in sites

    info = kdyx_mod.verify_kdyx_strictly_blind()
    assert info["strictly_disjoint"] is True
    assert "KDYX" not in info["catalog_sites_train"]
    assert "KDYX" not in info["catalog_sites_val"]
    assert "KDYX" not in info["catalog_sites_test"]

    # Also verify KDYX is absent from the training history JSON if present
    hist_path = ROOT / "out" / "day4" / "checkpoints" / "clutter_train_history.json"
    if hist_path.exists():
        assert "KDYX" not in hist_path.read_text()


def test_stored_artifacts_and_schema() -> None:
    """Stored metrics JSON and 4-panel PNG must exist and contain complete provenance & sweeps."""
    assert METRICS_PATH.exists(), f"Missing {METRICS_PATH}"
    assert FIG_PATH.exists(), f"Missing {FIG_PATH}"
    assert FIG_PATH.stat().st_size > 100_000, "Generated PNG appears unexpectedly small"
    assert FIG_PATH.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    m = json.loads(METRICS_PATH.read_text())
    assert m["blind_split_verification"]["strictly_disjoint"] is True
    assert m["radar_metadata"]["site"] == "KDYX"
    assert m["radar_metadata"]["grid_shape"] == [720, 512]
    assert abs(m["radar_metadata"]["lat_deg"] - 32.5385) < 0.02
    assert abs(m["radar_metadata"]["lon_deg"] - (-99.2543)) < 0.02

    assert m["usgs_turbine_summary"]["turbines_within_100km"] > 100
    assert m["objective_mask_counts"]["usgs_wf_gates_z_ge_25_within_1p5km_r_le_100km"] > 500

    for key in (
        "naive_rhohv_lt_0p88",
        "fuzzy_cmd_t45",
        "polar_clutter_unet_t50",
        "polar_clutter_unet_t50_classical_support_gate_ablation",
    ):
        assert key in m["operating_points"]

    assert len(m["pareto_sweeps"]["fuzzy_cmd"]) == len(kdyx_mod.FUZZY_PARETO_THRESHOLDS)
    assert len(m["pareto_sweeps"]["polar_clutter_unet"]) == len(kdyx_mod.UNET_PARETO_THRESHOLDS)
    assert "reproducibility_receipt" in m
    assert len(m["reproducibility_receipt"]["checkpoint_sha256"]) == 64


def test_live_inference_matches_stored_metrics() -> None:
    """Re-run live zero-shot inference on KDYX and verify exact match against stored JSON."""
    if not kdyx_mod.DEFAULT_RAW_PATH.exists() or not kdyx_mod.DEFAULT_CKPT_PATH.exists():
        pytest.skip("Raw KDYX archive or Day 4 clutter checkpoint not present locally")

    stored = json.loads(METRICS_PATH.read_text())

    sweep, meta = kdyx_mod.load_kdyx_standardized_sweep(kdyx_mod.DEFAULT_RAW_PATH)
    assert sweep.reflectivity.shape == (720, 512)
    assert meta["site"] == "KDYX"

    turbines_all = kdyx_mod.fetch_kdyx_usgs_turbines(
        cache_path=kdyx_mod.DEFAULT_TURBINE_CACHE,
        lat0=meta["lat_deg"],
        lon0=meta["lon_deg"],
        max_year=2024,
        query_radius_km=135.0,
    )
    turbines_100 = [t for t in turbines_all if t["range_km"] <= 100.0]
    assert len(turbines_100) > 100
    assert len(turbines_100) == stored["usgs_turbine_summary"]["turbines_within_100km"]
    assert all(t["year"] <= 2024 for t in turbines_all)

    masks = kdyx_mod.build_usgs_objective_masks(sweep, turbines_all)
    tex = extract_dualpol_textures(sweep)
    feats = build_clutter_features_from_sweep(sweep)
    assert np.all(np.isfinite(feats))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_clutter_checkpoint(kdyx_mod.DEFAULT_CKPT_PATH, device=device)

    naive_res = run_naive_rhohv_clutter_excision(sweep, rho_threshold=0.88, textures=tex)
    fuzzy_res = run_fuzzy_clutter_excision(
        sweep, config=FuzzyClutterConfig(name="fuzzy_cmd_t45", score_threshold=0.45), textures=tex
    )
    ai_res, ai_raw = predict_clutter_sweep(
        model,
        sweep,
        threshold=0.50,
        device=device,
        use_neural_inpaint=True,
        textures=tex,
        features=feats,
        method_name="polar_clutter_unet_t50",
    )

    assert np.all(np.isfinite(ai_raw["clutter_prob"]))
    assert np.all(np.isfinite(ai_raw["weather_behind_prob"]))
    assert np.all(np.isfinite(ai_raw["z_inpaint_dbz"]))

    for key, res in (
        ("naive_rhohv_lt_0p88", naive_res),
        ("fuzzy_cmd_t45", fuzzy_res),
        ("polar_clutter_unet_t50", ai_res),
    ):
        live = kdyx_mod.evaluate_kdyx_result(sweep, res, masks, turbines_all)
        ref = stored["operating_points"][key]
        assert live["usgs_wind_farm_1p5km"]["gates_z_ge_25"] == ref["usgs_wind_farm_1p5km"]["gates_z_ge_25"]
        assert abs(
            live["usgs_wind_farm_1p5km"]["excised_recall_pct"] - ref["usgs_wind_farm_1p5km"]["excised_recall_pct"]
        ) <= 0.15
        assert abs(
            live["usgs_wind_farm_1p5km"]["cleanly_blanked_pct"] - ref["usgs_wind_farm_1p5km"]["cleanly_blanked_pct"]
        ) <= 0.15
        for k_st in ("rain_z15_rho_ge_0p92", "storm_z40", "storm_z45"):
            assert live["storm_preservation_full_canonical_129p9km"][k_st]["gates"] == (
                ref["storm_preservation_full_canonical_129p9km"][k_st]["gates"]
            )
            assert abs(
                live["storm_preservation_full_canonical_129p9km"][k_st]["false_carveout_pct"]
                - ref["storm_preservation_full_canonical_129p9km"][k_st]["false_carveout_pct"]
            ) <= 0.05 + 1e-6
