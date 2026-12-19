"""Independent falsification test suite for clutter modulation, MTI baselines,
and real NEXRAD Level-II KDDC empirical statistical validation.

Run standalone oracle self-tests (independent of Wave 1 modules):
    OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/pytest -v tests/test_clutter_falsification.py -k oracle_self

Run the full falsification audit (requires clutter_modulation + mti_baselines):
    OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/pytest -v tests/test_clutter_falsification.py
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from weather_dsp import falsification_oracle as oracle


def _assert_check_schema(check: dict) -> None:
    required = {"id", "category", "status", "measured", "expected_or_bound", "margin", "detail"}
    assert required.issubset(check.keys()), f"Missing keys in check: {required - set(check.keys())}"
    assert check["category"] in {
        "physics_invariant",
        "zero_doppler_leakage",
        "mti_baseline_sanity",
        "kddc_moment_validation",
    }
    assert check["status"] in {"PASS", "FAIL", "DIAGNOSTIC_DIVERGENCE"}
    # Must be strictly JSON serializable
    json.dumps(check, allow_nan=False)


# ---------------------------------------------------------------------------
# Standalone oracle self-tests (zero dependency on sim-core / baselines)
# ---------------------------------------------------------------------------
def test_oracle_self_analytical_formulas() -> None:
    v_a = oracle.ref_nyquist_velocity_ms(0.107, 1222.8)
    assert abs(v_a - 32.7099) < 1e-2

    sig_pt = oracle.ref_sigma_v_scan_ms(18.0, 0.107, 0.95, distributed=False)
    sig_dist = oracle.ref_sigma_v_scan_ms(18.0, 0.107, 0.95, distributed=True)
    assert abs(sig_pt - 0.2689) < 1e-3
    assert abs(sig_dist - sig_pt / math.sqrt(2.0)) < 1e-12


def test_oracle_self_pulse_pair_dz_eq626_factor() -> None:
    """Verify exact Doviak & Zrnić Eq. (6.26) sqrt(2)*v_a/pi factor (no 2x typo)."""
    prf, lam = 1222.8, 0.107
    v_a = oracle.ref_nyquist_velocity_ms(lam, prf)
    # Construct analytic signal with known autocorrelation ratio |R1|/R0 = exp(-pi^2 * sw^2 / (2*va^2))
    sw_true = 2.0
    t = np.arange(512, dtype=np.float64) / prf
    iq = oracle._ref_synthesize_periodic_gaussian(
        n_gates=512,
        n_pulses=256,
        prf_hz=prf,
        wavelength_m=lam,
        power_lin=3.0,
        mean_vel_ms=12.5,
        sigma_v_ms=sw_true,
        seed=2026,
    )
    v_psd, sw_psd = oracle.ref_periodogram_second_moment(iq, prf, lam, window="rect")
    v_pp, sw_pp = oracle.ref_ensemble_pulse_pair_width(iq, prf, lam)
    assert abs(v_psd - 12.5) < 0.1
    assert abs(v_pp - 12.5) < 0.1
    assert abs(sw_psd - sw_true) < 0.1
    assert abs(sw_pp - sw_true) < 0.1
    # Verify exact sign convention on pure receding tone v = +10 m/s
    tone = np.exp(-1j * 4.0 * math.pi * 10.0 * t / lam)[None, :]
    v_ax, psd = oracle.ref_doppler_psd(tone, prf, lam, window="rect")
    assert np.all(np.diff(v_ax) > 0.0)
    assert abs(float(v_ax[int(np.argmax(psd[0]))]) - 10.0) < (2.0 * v_a / 512.0)


def test_oracle_self_full_standalone_audit() -> None:
    report = oracle.run_oracle_self_test(seed=2026)
    json.dumps(report, allow_nan=False)
    assert report["overall_physics_pass"] is True, report["checks"]
    assert report["n_failed"] == 0
    for chk in report["checks"]:
        _assert_check_schema(chk)
    kddc = report["kddc_comparison"]["empirical_only"]
    assert kddc["n_turbines_le2016"] > 500
    assert kddc["split_cut_offset_s"] > 10.0
    wf_sw = kddc["regions"]["All_WF_Combined"]["spectrum_width_ms"]["median"]
    sc_sw = kddc["regions"]["Central_Tornadic_Supercell"]["spectrum_width_ms"]["median"]
    assert wf_sw > sc_sw + 2.0


# ---------------------------------------------------------------------------
# Full falsification audit against clutter_modulation + mti_baselines
# ---------------------------------------------------------------------------
def test_full_falsification_audit_all_six_checks() -> None:
    pytest.importorskip("weather_dsp.clutter_modulation")
    pytest.importorskip("weather_dsp.mti_baselines")

    audit = oracle.run_full_falsification_audit(seed=2026)
    # Strictly JSON-serializable payload with exact top-level contract
    encoded = json.dumps(audit, allow_nan=False)
    assert len(encoded) > 500
    for key in (
        "overall_physics_pass",
        "n_passed",
        "n_failed",
        "n_diagnostic",
        "checks",
        "kddc_comparison",
        "honest_failure_modes",
    ):
        assert key in audit

    assert audit["n_passed"] + audit["n_failed"] + audit["n_diagnostic"] == len(audit["checks"])
    assert len(audit["checks"]) >= 12
    for chk in audit["checks"]:
        _assert_check_schema(chk)

    # All required categories represented
    cats = {c["category"] for c in audit["checks"]}
    assert cats == {
        "physics_invariant",
        "zero_doppler_leakage",
        "mti_baseline_sanity",
        "kddc_moment_validation",
    }

    # Honest failure modes always capture remaining real KDDC split-cut & embedded WF5 outliers
    mode_ids = {h["id"] for h in audit["honest_failure_modes"]}
    assert "kddc_split_cut_and_censoring_artifacts" in mode_ids
    assert "wf5_embedded_sw_overprediction_reversal" in mode_ids
    # Spatial boundary weather interpolation closes WF4 & aggregate Z reflectivity gaps
    wf4_z_w1 = audit["kddc_comparison"]["distribution_comparisons"]["WF4_Spearville_ENE"]["reflectivity_dbz"]["wasserstein"]
    all_z_w1 = audit["kddc_comparison"]["distribution_comparisons"]["All_WF_Combined"]["reflectivity_dbz"]["wasserstein"]
    assert wf4_z_w1 < 3.5
    assert all_z_w1 < 3.5

    # Per-ROI checks present and Central_Tornadic_Supercell honestly tagged
    check_map = {c["id"]: c for c in audit["checks"]}
    for i in range(1, 6):
        assert f"kddc_wf{i}_reflectivity_dbz_distribution" in check_map
        assert f"kddc_wf{i}_spectrum_width_ms_distribution" in check_map
    assert "{" not in check_map["mti_passband_weather_preservation"]["detail"]
    sc_sim = audit["kddc_comparison"]["sim_moments"]["Central_Tornadic_Supercell"]
    sc_cmp = audit["kddc_comparison"]["distribution_comparisons"]["Central_Tornadic_Supercell"]
    assert sc_sim["provenance"] == "Empirical-Seeded Reference"
    assert sc_cmp["provenance"] == "Empirical-Seeded Reference"
    assert audit["kddc_comparison"]["sim_moments"]["All_WF_Combined"]["provenance"] == "Physics Simulation"

    # Hard physics invariants must pass cleanly
    failures = [c for c in audit["checks"] if c["status"] == "FAIL"]
    assert audit["overall_physics_pass"] is True, (
        "Hard physics invariant failure(s): "
        + "; ".join(f"{f['id']}: {f['detail']}" for f in failures)
    )
