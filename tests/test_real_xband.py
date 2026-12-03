"""Tests for Real-Hardware Furuno X-Band Validation & Ku-Band (13.6 GHz) Benchmark.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) so tests never contend for the GPU.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.models_attenuation import load_attenuation_checkpoint
from weather_dsp.real_xband import (
    derive_kuband_gamma_h,
    evaluate_kuband_volume,
    evaluate_real_furuno_sweep,
    load_furuno_xband_sweep,
)

FURUNO_V3 = ROOT / "data" / "raw" / "real_xband" / "0080_20210730_160000_01_02.scn.gz"
FURUNO_V10 = ROOT / "data" / "raw" / "real_xband" / "2006_20220324_000000_000.scnx.gz"
CKPT_PATH = ROOT / "out" / "day4" / "checkpoints" / "attenuation_polar_unet.pt"
KFWS_NPZ = ROOT / "data" / "processed" / "sweeps" / "test" / "kfws_bowecho_2024.npz"
KDDC_NPZ = ROOT / "data" / "processed" / "sweeps" / "test" / "kddc_supercell_2016.npz"


@pytest.fixture(scope="module")
def cpu_model():
    torch.set_num_threads(2)
    assert CKPT_PATH.exists(), f"Missing checkpoint: {CKPT_PATH}"
    return load_attenuation_checkpoint(CKPT_PATH, device="cpu")


def test_furuno_loading_and_phidp_baseline() -> None:
    """Verify both real Furuno archives parse cleanly onto physical (720, 512) dr=0.25 km grids."""
    sw3 = load_furuno_xband_sweep(FURUNO_V3)
    assert sw3.z_obs_dbz.shape == (720, 512)
    assert sw3.dr_km == pytest.approx(0.25)
    assert sw3.native_shape == (1376, 602)
    assert sw3.native_dr_m == pytest.approx(50.0)
    assert int(np.sum(sw3.valid_mask)) > 15_000
    assert float(np.nanmax(sw3.z_obs_dbz[sw3.valid_mask])) >= 55.0

    # Baseline-subtracted Delta_Phi_DP should start near 0 deg (low 5th percentile near 0)
    fin_dphi = sw3.delta_phi_dp_deg[sw3.valid_mask & np.isfinite(sw3.delta_phi_dp_deg)]
    assert fin_dphi.size > 5_000
    assert -8.0 <= float(np.percentile(fin_dphi, 5)) <= 5.0
    assert float(np.max(fin_dphi)) >= 60.0

    sw10 = load_furuno_xband_sweep(FURUNO_V10)
    assert sw10.z_obs_dbz.shape == (720, 512)
    assert sw10.dr_km == pytest.approx(0.25)
    assert sw10.native_shape == (722, 936)
    assert sw10.native_dr_m == pytest.approx(75.0)
    assert sw10.elevation_deg == pytest.approx(0.5, abs=0.1)
    assert int(np.sum(sw10.valid_mask)) > 5_000


def test_real_furuno_v3_convective_physics_and_recovery(cpu_model) -> None:
    """Verify ZPHI & zero-shot AI physics consistency and severe-rain recovery on Furuno v3."""
    res = evaluate_real_furuno_sweep(FURUNO_V3, model=cpu_model, gamma_h_db_per_deg=0.28, device="cpu")
    m = res.metrics
    phys = m["physics_checks"]

    # Hard physics invariants
    assert phys["all_outputs_finite"] is True
    assert phys["zphi_pia_monotonic"] is True
    assert phys["ai_pia_monotonic"] is True
    assert phys["ai_mds_inequality_compliant_pct"] >= 95.0
    assert phys["clear_air_false_alarm_z15_pct"] < 1.0
    assert phys["clear_air_false_alarm_z40_pct"] == pytest.approx(0.0, abs=0.05)

    # Independent physical PIA_H vs 0.28 * Delta_Phi_DP consistency on high-rho rain
    pia_zphi = m["pia_vs_gamma_dphi_high_rho"]["zphi"]
    pia_ai = m["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_zeroshot"]
    assert pia_zphi["count"] >= 5_000
    assert pia_zphi["pearson_r"] >= 0.90
    assert pia_zphi["rmse_db"] <= 3.0
    assert pia_ai["pearson_r"] >= 0.85
    assert pia_ai["rmse_db"] <= 4.0

    # Tight surviving severe Z>=35 consistency between AI and ZPHI
    sev = m["surviving_severe_z35_consistency"]
    assert sev["count"] >= 5_000
    assert sev["ai_vs_zphi_rmse_db"] <= 1.5

    # Substantial far-side attenuated convective rain recovery behind heavy KDP > 3 deg/km cores
    fs = m["far_side_behind_kdp3_recovery"]
    assert fs["count"] >= 1_000
    assert fs["mean_zphi_gain_db"] >= 8.0
    assert fs["mean_ai_gain_db"] >= 8.0
    assert fs["zphi_promoted_ge_40dbz_gates"] >= 500
    assert fs["ai_promoted_ge_40dbz_gates"] >= 500


def test_real_furuno_v10_low_elev_clutter_stability(cpu_model) -> None:
    """Verify low-elevation Furuno v10 sweep maintains stability and zero clear-air hallucination."""
    res = evaluate_real_furuno_sweep(FURUNO_V10, model=cpu_model, gamma_h_db_per_deg=0.28, device="cpu")
    m = res.metrics
    phys = m["physics_checks"]

    assert phys["all_outputs_finite"] is True
    assert phys["zphi_pia_monotonic"] is True
    assert phys["ai_pia_monotonic"] is True
    assert phys["ai_mds_inequality_compliant_pct"] >= 95.0
    assert phys["clear_air_false_alarm_z15_pct"] < 1.0
    assert phys["clear_air_false_alarm_z40_pct"] < 0.05
    assert m["pia_vs_gamma_dphi_high_rho"]["zphi"]["rmse_db"] <= 4.0
    assert m["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_zeroshot"]["rmse_db"] <= 4.0


def test_kuband_benchmark_metrics(cpu_model) -> None:
    """Verify Ku-band (13.6 GHz) physics derivation, extinction severity, ZPHI & AI transfer."""
    gamma_ku = derive_kuband_gamma_h()
    assert 0.50 <= gamma_ku <= 0.55

    res_kfws = evaluate_kuband_volume(
        KFWS_NPZ, volume_id="kfws_bowecho_2024", lim_km=120.0, model=cpu_model, gamma_h_ku=gamma_ku, device="cpu"
    )
    m_kfws = res_kfws.metrics
    # Ku-band suffers >2x higher severe-core extinction than X-band (27.1% -> >55% on KFWS)
    assert m_kfws["raw_kuband_degradation"]["severe_core_counts"]["extinguished_pct"] >= 55.0
    assert m_kfws["classical_kuband_zphi"]["surviving_severe_z40"]["rmse_db"] <= 3.0
    assert m_kfws["zeroshot_xband_polar_unet_on_kuband"]["surviving_severe_z40"]["rmse_db"] <= 3.0
    assert m_kfws["zeroshot_xband_polar_unet_on_kuband"]["physics_checks"]["pia_monotonic_non_decreasing"] is True
    assert m_kfws["zeroshot_xband_polar_unet_on_kuband"]["physics_checks"]["mds_inequality_compliant_pct"] >= 95.0

    res_kddc = evaluate_kuband_volume(
        KDDC_NPZ, volume_id="kddc_supercell_2016", lim_km=100.0, model=cpu_model, gamma_h_ku=gamma_ku, device="cpu"
    )
    m_kddc = res_kddc.metrics
    # Ku-band extinction on KDDC (>35% vs 16.1% at X-band)
    assert m_kddc["raw_kuband_degradation"]["severe_core_counts"]["extinguished_pct"] >= 35.0
    assert m_kddc["classical_kuband_zphi"]["surviving_severe_z40"]["rmse_db"] <= 3.5
    assert m_kddc["zeroshot_xband_polar_unet_on_kuband"]["surviving_severe_z40"]["rmse_db"] <= 3.5
    assert m_kddc["zeroshot_xband_polar_unet_on_kuband"]["physics_checks"]["pia_monotonic_non_decreasing"] is True
