"""Verification suite for scripts/run_clutter_modulation_study.py (--fast mode).

Tests the frozen metrics.json schema, strict JSON safety (no NaN/Inf),
physical sanity of sweeps, Parseval-aligned spot-check RDM dimensions,
serial benchmark fields, upstream GMAP hypothesis test, and KDDC PPI outputs.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "run_clutter_modulation_study.py"
_METHODS = (
    "mti_2pulse",
    "mti_3pulse",
    "elliptic_iir",
    "legendre_reg",
    "gmap_spectral",
)
_WF_ROIS = (
    "WF1_Cimarron_East_WNW",
    "WF2_Cimarron_West_WNW",
    "WF3_Ensign_WSW",
    "WF4_Spearville_ENE",
    "WF5_Bucklin_SE_Embedded",
)
_ALL_HIST_ROIS = _WF_ROIS + ("All_WF_Combined", "Central_Tornadic_Supercell")


def _assert_no_nonfinite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_nonfinite(item, f"{path}[{idx}]")


@pytest.fixture(scope="module")
def fast_metrics(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    out_path = tmp_path_factory.mktemp("clutter_study") / "metrics_fast.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    env["OMP_NUM_THREADS"] = "2"
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), "--fast", "--output", str(out_path)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_path.exists()

    raw_text = out_path.read_text(encoding="utf-8")
    # Strict parse rejecting NaN/Infinity tokens
    def _reject_const(token: str) -> None:
        raise AssertionError(f"Non-standard JSON constant found: {token}")

    data = json.loads(raw_text, parse_constant=_reject_const)
    # Re-dump strictly to guarantee downstream JSON safety
    json.dumps(data, allow_nan=False)
    _assert_no_nonfinite(data)
    return data, out_path


def test_top_level_schema_and_receipt(fast_metrics: tuple[dict, Path]) -> None:
    data, _ = fast_metrics
    expected_keys = {
        "receipt",
        "radar_config",
        "headline_kpis",
        "falsification_audit",
        "sweeps",
        "serial_benchmarks",
        "spot_check_rdms",
        "kddc_ppi_comparison",
        "zuboard_iq_replay",
    }
    assert set(data.keys()) == expected_keys

    rec = data["receipt"]
    assert rec["script"] == "scripts/run_clutter_modulation_study.py"
    assert rec["fast_mode"] is True
    assert rec["seeds"] == {"audit": 2026, "sweeps": 101, "kddc_ppi": 42, "spot_checks": 77}
    assert rec["hardware"]["mode"] == "offline_serial_no_fpga"
    assert set(rec["versions"].keys()) == {"python", "numpy", "scipy", "pyart"}
    assert rec["datasets"]["kddc_raw"]["provenance"] == "Empirical/Measured"
    assert rec["datasets"]["kddc_raw"]["site"] == "KDDC"
    assert rec["datasets"]["kddc_raw"]["timestamp"] == "2016-05-24T23:28:40Z"
    assert rec["datasets"]["usgs_turbines"]["provenance"] == "Empirical/Measured"
    assert rec["datasets"]["usgs_turbines"]["count"] == 874
    assert rec["git_sha"]
    assert rec["git_commit"] == rec["git_sha"]
    assert isinstance(rec["git_dirty"], bool)
    assert rec["timestamp"] == rec["timestamp_utc"]
    assert "Empirical/Measured" in rec["provenance"] and "Physics Simulation" in rec["provenance"]
    assert "KDDC20160524_232840_V06.gz" in rec["dataset"]
    assert rec["branch"]

    cfg = data["radar_config"]
    assert math.isclose(cfg["wavelength_m"], 0.107, abs_tol=1e-6)
    assert math.isclose(cfg["prf_hz"], 1222.8, abs_tol=1e-3)
    assert math.isclose(cfg["v_nyquist_ms"], 32.71, abs_tol=0.05)
    assert math.isclose(cfg["sigma_v_scan_ms"], 0.269, abs_tol=0.01)


def test_falsification_audit_passes(fast_metrics: tuple[dict, Path]) -> None:
    audit = fast_metrics[0]["falsification_audit"]
    assert audit["overall_physics_pass"] is True
    assert audit["n_failed"] == 0
    assert audit["n_passed"] >= 8
    assert isinstance(audit["checks"], list) and len(audit["checks"]) >= 10
    assert isinstance(audit["honest_failure_modes"], list) and len(audit["honest_failure_modes"]) >= 1
    assert "kddc_comparison" in audit


def test_sweeps_schema_and_physics_sanity(fast_metrics: tuple[dict, Path]) -> None:
    sweeps = fast_metrics[0]["sweeps"]
    assert sweeps["provenance"] == "Physics Simulation"

    # Exact grid lengths
    assert [p["csr_db"] for p in sweeps["csr_sweep"]] == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    assert [p["sigma_v_int_ms"] for p in sweeps["sigma_v_sweep"]] == [0.05, 0.15, 0.3, 0.6, 1.0, 1.5]
    assert [p["weather_vel_ms"] for p in sweeps["weather_vel_sweep"]] == [0.0, 1.0, 2.0, 4.0, 8.0, 14.0, 22.0]
    assert [p["yaw_deg"] for p in sweeps["turbine_yaw_sweep"]] == [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    assert [p["window"] for p in sweeps["window_leakage_sweep"]] == ["rect", "hann", "blackman", "blackman_harris"]

    for sweep_key in ("csr_sweep", "sigma_v_sweep", "weather_vel_sweep", "turbine_yaw_sweep"):
        for pt in sweeps[sweep_key]:
            assert set(pt["methods"].keys()) == set(_METHODS)
            for m in _METHODS:
                assert "clutter_attenuation_db" in pt["methods"][m]
                assert "median_gate_ca_db" in pt["methods"][m]
                assert "p10_gate_ca_db" in pt["methods"][m]
                assert "improvement_factor_db" in pt["methods"][m]
                assert "weather_power_bias_db" in pt["methods"][m]

    # Window leakage must strictly decrease from rect -> hann -> blackman -> blackman_harris
    floors = {p["window"]: p["rel_floor_db"] for p in sweeps["window_leakage_sweep"]}
    assert floors["rect"] > floors["hann"] > floors["blackman"] > floors["blackman_harris"]
    assert floors["rect"] > -45.0
    assert floors["blackman_harris"] < -80.0
    for p in sweeps["window_leakage_sweep"]:
        assert len(p["vel_axis_ms"]) == 128
        assert len(p["doppler_khz"]) == 128
        assert len(p["psd_db"]) == 128
        # Baseband DFT sign convention: f_d = -2*v/lambda -> strictly descending
        assert np.all(np.diff(np.asarray(p["doppler_khz"], dtype=np.float64)) < 0.0)

    # Broadside spinning turbine yields higher raw SW & lower CA than face-on
    yaw0 = sweeps["turbine_yaw_sweep"][0]
    yaw90 = sweeps["turbine_yaw_sweep"][-1]
    assert yaw90["v_tip_radial_ms"] > 75.0
    assert yaw0["v_tip_radial_ms"] == 0.0
    assert yaw90["raw_sw_ms"] > yaw0["raw_sw_ms"]
    assert yaw90["methods"]["mti_3pulse"]["clutter_attenuation_db"] < yaw0["methods"]["mti_3pulse"]["clutter_attenuation_db"] - 10.0

    # Zero-velocity embedded weather: GMAP preserves weather far better than MTI-3
    v0 = sweeps["weather_vel_sweep"][0]
    assert v0["methods"]["gmap_spectral"]["weather_power_bias_db"] > v0["methods"]["mti_3pulse"]["weather_power_bias_db"]


def test_serial_benchmarks_schema(fast_metrics: tuple[dict, Path]) -> None:
    bench = fast_metrics[0]["serial_benchmarks"]
    assert bench["provenance"] == "Physics Simulation (Serial CPU Benchmark)"
    assert bench["n_gates"] == 64
    assert bench["n_pulses"] == 128
    assert bench["n_repeats"] == 3
    assert bench["n_repeats_gmap"] == 3
    assert set(bench["methods"].keys()) == set(_METHODS)

    req_fields = {
        "median_ms",
        "p95_ms",
        "us_per_gate",
        "peak_mem_kb",
        "n_repeats",
        "flops_per_gate",
        "big_o",
        "memory_bytes_per_gate",
        "description",
    }
    for m in _METHODS:
        entry = bench["methods"][m]
        assert set(entry.keys()) == req_fields
        assert entry["median_ms"] > 0.0
        assert entry["p95_ms"] >= entry["median_ms"]
        assert entry["us_per_gate"] > 0.0
        assert entry["peak_mem_kb"] > 0.0
        assert entry["n_repeats"] == 3
        assert entry["flops_per_gate"] > 0
        assert entry["memory_bytes_per_gate"] > 0
    # Cached steady-state Legendre apply must be faster than elliptic IIR
    assert bench["methods"]["legendre_reg"]["median_ms"] < bench["methods"]["elliptic_iir"]["median_ms"]


def test_spot_check_rdms_orientation_and_scale(fast_metrics: tuple[dict, Path]) -> None:
    rdms = fast_metrics[0]["spot_check_rdms"]
    assert rdms["provenance"] == "Physics Simulation"

    for key, expected_filters in (
        ("nominal_ground_weather", ("mti_3pulse", "elliptic_iir", "legendre_reg", "gmap_spectral")),
        ("turbine_blade_flash", ("mti_3pulse", "legendre_reg", "gmap_spectral")),
        ("zero_vel_embedded_weather", ("mti_3pulse", "gmap_spectral")),
    ):
        item = rdms[key]
        r_km = np.asarray(item["range_km"], dtype=np.float64)
        v_ax = np.asarray(item["vel_axis_ms"], dtype=np.float64)
        fd_khz = np.asarray(item["doppler_khz"], dtype=np.float64)
        assert np.all(np.diff(r_km) > 0.0), f"{key}: range_km not strictly ascending"
        assert np.all(np.diff(v_ax) > 0.0), f"{key}: vel_axis_ms not strictly ascending"
        assert fd_khz.size == v_ax.size and np.all(np.diff(fd_khz) < 0.0), f"{key}: doppler_khz sign mismatch"

        unfilt = np.asarray(item["unfiltered_db"], dtype=np.float64)
        assert unfilt.shape == (r_km.size, v_ax.size)
        nf = float(item["noise_floor_db"])
        assert np.min(unfilt) <= nf <= np.max(unfilt)

        assert set(item["filtered_db"].keys()) == set(expected_filters)
        for fk in expected_filters:
            mat = np.asarray(item["filtered_db"][fk], dtype=np.float64)
            assert mat.shape == unfilt.shape, f"{key}.{fk} shape mismatch"

        # Verify GMAP PSD scale matches compute_rdm on clean weather gates (gate 0..10)
        if "gmap_spectral" in item["filtered_db"]:
            gmap_mat = np.asarray(item["filtered_db"]["gmap_spectral"], dtype=np.float64)
            peak_diff = abs(float(np.max(gmap_mat[:10])) - float(np.max(unfilt[:10])))
            assert peak_diff < 3.0, f"{key}: GMAP PSD scale mismatch ({peak_diff:.2f} dB)"

    # Broadside turbine spectrogram (true thermal noise floor, NOT +49 dB blade clutter!)
    spec = rdms["turbine_blade_flash"]["spectrogram"]
    t_s = np.asarray(spec["time_s"], dtype=np.float64)
    v_s = np.asarray(spec["vel_axis_ms"], dtype=np.float64)
    fd_s = np.asarray(spec["doppler_khz"], dtype=np.float64)
    stft = np.asarray(spec["stft_db"], dtype=np.float64)
    assert np.all(np.diff(t_s) > 0.0)
    assert np.all(np.diff(v_s) > 0.0)
    assert fd_s.size == v_s.size and np.all(np.diff(fd_s) < 0.0)
    assert stft.shape == (v_s.size, t_s.size)
    assert -5.0 <= float(spec["noise_floor_db"]) <= 5.0
    assert spec["thermal_noise_mean_db"] == 0.0

    # KDDC WF1 synthetic RDM slice
    wf1 = rdms["kddc_wf1_synthetic_rdm"]
    r_w = np.asarray(wf1["range_km"], dtype=np.float64)
    v_w = np.asarray(wf1["vel_axis_ms"], dtype=np.float64)
    fd_w = np.asarray(wf1["doppler_khz"], dtype=np.float64)
    z_w = np.asarray(wf1["rdm_db"], dtype=np.float64)
    assert np.all(np.diff(r_w) > 0.0)
    assert np.all(np.diff(v_w) > 0.0)
    assert fd_w.size == v_w.size and np.all(np.diff(fd_w) < 0.0)
    assert z_w.shape == (r_w.size, v_w.size)


def test_kddc_ppi_post_gmap_and_histograms(fast_metrics: tuple[dict, Path]) -> None:
    kddc = fast_metrics[0]["kddc_ppi_comparison"]
    assert 37.0 < kddc["radar_lat"] < 38.5
    assert -101.0 < kddc["radar_lon"] < -99.0
    assert kddc["provenance_empirical"] == "Empirical/Measured"
    assert kddc["provenance_synthetic"] == "Physics Simulation"

    # Turbines inside ROIs
    assert len(kddc["turbines_roi"]) >= 200
    for key in ("lat", "lon", "x_km", "y_km", "project", "rotor_diam_m"):
        assert key in kddc["turbines_roi"][0]

    # ROI bounding boxes in both km & lat/lon
    expected_rois = set(_WF_ROIS) | {"Central_Tornadic_Supercell"}
    assert set(kddc["rois"].keys()) == expected_rois
    for rbox in kddc["rois"].values():
        assert rbox["x_min_km"] < rbox["x_max_km"]
        assert rbox["y_min_km"] < rbox["y_max_km"]
        assert rbox["lat_min"] < rbox["lat_max"]
        assert rbox["lon_min"] < rbox["lon_max"]

    # Active points (fast mode cap ~2000 + small overhead if WF gates exceed budget)
    emp_pts = kddc["empirical_points"]
    syn_pts = kddc["synthetic_points"]
    assert 500 <= len(emp_pts) <= 6500
    assert 500 <= len(syn_pts) <= 6500
    for key in ("lat", "lon", "x_km", "y_km", "z_dbz", "vel_ms", "sw_ms", "roi_tag"):
        assert key in emp_pts[0]
        assert key in syn_pts[0]
    assert "z_diff_db" in syn_pts[0]
    assert "sw_diff_ms" in syn_pts[0]

    # Post-GMAP hypothesis test runs on matched beam-smeared sim_ppi ROI gate samples
    pg = kddc["synthetic_post_gmap_summary"]
    assert pg["sampling"] == "matched_beam_smeared_sim_ppi_roi_iq_samples"
    assert pg["n_pulses"] == 32  # matches --fast n_pulses_ppi
    medians = pg["roi_medians"]
    for roi in _WF_ROIS + ("All_WF_Combined",):
        row = medians[roi]
        assert row["n_sim_gates"] > 0
        for field in (
            "emp_z_med",
            "sim_raw_z_med",
            "sim_gmap_z_med",
            "emp_sw_med",
            "sim_raw_sw_med",
            "sim_gmap_sw_med",
        ):
            assert field in row and row[field] is not None
    assert medians["All_WF_Combined"]["sim_gmap_z_med"] <= medians["All_WF_Combined"]["sim_raw_z_med"]

    # ROI histograms
    hists = kddc["roi_histograms"]
    assert set(hists.keys()) == set(_ALL_HIST_ROIS)
    for roi in _ALL_HIST_ROIS:
        h = hists[roi]
        assert len(h["z_bins"]) == len(h["z_emp"]) == len(h["z_sim"])
        assert len(h["v_bins"]) == len(h["v_emp"]) == len(h["v_sim"])
        assert len(h["sw_bins"]) == len(h["sw_emp"]) == len(h["sw_sim"])
