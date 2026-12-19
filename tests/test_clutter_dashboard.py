"""Unit tests for scripts/build_clutter_modulation_dashboard.py."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER_SCRIPT = REPO_ROOT / "scripts" / "build_clutter_modulation_dashboard.py"
VOICE_GATE = Path("/gemini/gpu-dsp-ml-lab/prose_polisher/tech_voice_gate.py")


class _SimpleHtmlValidator(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.has_canvas = False
        self.tags_seen: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags_seen.add(tag.lower())
        if tag.lower() == "canvas":
            self.has_canvas = True


def _make_mock_method_metrics(ca: float, if_db: float, bias: float) -> dict:
    return {
        "method": "mock",
        "clutter_attenuation_db": ca,
        "improvement_factor_db": if_db,
        "weather_power_bias_db": bias,
        "weather_power_mae_db": abs(bias),
        "weather_vel_rmse_ms": 0.85,
        "weather_sw_bias_ms": 0.12,
        "zero_doppler_residual_db": -ca + 2.0,
        "notch_width_ms": 1.6,
        "complexity": "O(N log N)",
    }


def _make_rdm_matrix(n_r: int, n_v: int, noise_floor: float = -40.0, peak: float = -5.0, deep_null: float = -120.0) -> list[list[float]]:
    mat = [[round(noise_floor + ((r * 3 + v) % 7) * 0.4, 2) for v in range(n_v)] for r in range(n_r)]
    mat[0][0] = deep_null  # Sentinel deep null that MUST NOT flatten zmin
    mat[n_r // 2][n_v // 2] = peak
    return mat


def _build_mock_metrics() -> dict:
    methods = ["mti_2pulse", "mti_3pulse", "elliptic_iir", "legendre_reg", "gmap_spectral"]
    offsets = {"mti_2pulse": -10.0, "mti_3pulse": -4.0, "elliptic_iir": -1.5, "legendre_reg": -2.5, "gmap_spectral": 0.0}

    n_r, n_v = 16, 24
    # Intentionally provide descending range_km to verify normalization flips it ascending
    desc_range = [round(32.0 - i * 0.25, 2) for i in range(n_r)]
    vel_axis = [round(-32.0 + i * (64.0 / (n_v - 1)), 2) for i in range(n_v)]

    return {
        "receipt": {
            "script": "scripts/run_clutter_modulation_study.py",
            "command": "PYTHONPATH=src python scripts/run_clutter_modulation_study.py --output out/clutter_modulation/metrics.json",
            "git_sha": "deadbeef1234567890",
            "branch": "research/clutter-modulation-kddc-validation",
            "timestamp_utc": "2026-12-19T02:30:00Z",
            "seeds": {"audit": 2026, "sweeps": 101, "kddc_ppi": 42, "spot_checks": 77},
            "versions": {"python": "3.12.3", "numpy": "2.1.0", "scipy": "1.14.0", "pyart": "2.0.0"},
            "hardware": {"cpu": "Test x86_64 CPU", "omp_num_threads": 2, "mode": "offline_serial_no_fpga"},
            "datasets": {
                "kddc_raw": {
                    "path": "data/raw/KDDC20160524_232840_V06.gz",
                    "provenance": "Empirical/Measured",
                    "site": "KDDC",
                    "timestamp": "2016-05-24T23:28:40Z",
                },
                "usgs_turbines": {
                    "path": "data/external/usgs_kddc_turbines_le2016.json",
                    "provenance": "Empirical/Measured",
                    "count": 874,
                },
            },
        },
        "radar_config": {
            "wavelength_m": 0.107,
            "prf_hz": 1222.8,
            "n_pulses": 128,
            "beamwidth_deg": 0.95,
            "scan_rate_deg_s": 18.0,
            "range_spacing_m": 250.0,
            "v_nyquist_ms": 32.71,
            "sigma_v_scan_ms": 0.254,
        },
        "falsification_audit": {
            "overall_physics_pass": True,
            "n_passed": 2,
            "n_failed": 0,
            "n_diagnostic": 1,
            "checks": [
                {
                    "id": "nyquist_identity",
                    "category": "kinematics",
                    "status": "PASS",
                    "measured": 32.71,
                    "expected_or_bound": 32.71,
                    "margin": 0.0,
                    "detail": "Nyquist velocity matches lambda * PRF / 4.",
                },
                {
                    "id": "mti_narrowband_dc_clutter_attenuation",
                    "category": "mti_baselines",
                    "status": "PASS",
                    "measured": {
                        "mti_2pulse": {"ca_db": 31.8},
                        "mti_3pulse": {"ca_db": 61.0},
                        "elliptic_iir": {"ca_db": 46.4},
                        "legendre_reg": {"ca_db": 46.8},
                        "gmap_spectral": {"ca_db": 54.1},
                    },
                    "expected_or_bound": "all 5 filters >= 25 dB",
                    "margin": 6.8,
                    "detail": "All 5 classical filters suppress narrowband DC clutter.",
                },
                {
                    "id": "kddc_qualitative_sw_separation",
                    "category": "kddc_moment_validation",
                    "status": "PASS",
                    "measured": {"real_wf_sw_median_ms": 3.4, "real_supercell_sw_median_ms": 1.9},
                    "expected_or_bound": "WF SW > Supercell SW",
                    "margin": {"real_gap_ms": 1.5, "sim_gap_ms": 2.4},
                    "detail": "Both real and synthetic wind farms exceed supercell SW.",
                },
                {
                    "id": "kddc_all_wf_reflectivity_dbz_distribution",
                    "category": "kddc_moment_validation",
                    "status": "DIAGNOSTIC_DIVERGENCE",
                    "measured": {"wasserstein": 11.4, "ks_stat": 0.42, "real_median": 24.1, "sim_median": 35.5},
                    "expected_or_bound": "Wasserstein <= 5.0",
                    "margin": -6.4,
                    "detail": "Upstream operational GMAP suppresses raw turbine power in V06.",
                },
            ],
            "kddc_comparison": {
                "real_moments": {
                    "All_WF_Combined": {"spectrum_width_ms": {"median": 3.45}},
                    "Central_Tornadic_Supercell": {"spectrum_width_ms": {"median": 1.92}},
                },
                "sim_moments": {
                    "All_WF_Combined": {"spectrum_width_ms": {"median": 4.85}},
                    "Central_Tornadic_Supercell": {"spectrum_width_ms": {"median": 2.05}},
                },
                "distribution_comparisons": {
                    "All_WF_Combined": {
                        "reflectivity_dbz": {
                            "real_median": 24.1,
                            "sim_median": 35.5,
                            "median_diff_sim_minus_real": 11.4,
                            "wasserstein": 11.4,
                            "ks_stat": 0.42,
                            "n_real": 220,
                            "n_sim": 210,
                        }
                    }
                },
            },
            "honest_failure_modes": [
                {
                    "id": "sim_to_real_gap_reflectivity_dbz",
                    "region": "All_WF_Combined",
                    "field": "reflectivity_dbz",
                    "measured_gap": {"wasserstein": 11.4, "ks_stat": 0.42, "real_median": 24.1, "sim_median": 35.5},
                    "physical_root_cause": "Operational V06 applies upstream GMAP clutter filtering and beam blockage not yet modeled in raw synthetic gates.",
                }
            ],
        },
        "sweeps": {
            "provenance": "Physics Simulation",
            "csr_sweep": [
                {
                    "csr_db": float(csr),
                    "methods": {
                        m: _make_mock_method_metrics(38.0 + offsets[m] + 0.1 * csr, 35.0 + offsets[m], -0.4)
                        for m in methods
                    },
                }
                for csr in (0, 10, 20, 30, 40, 50)
            ],
            "sigma_v_sweep": [
                {
                    "sigma_v_int_ms": sv,
                    "sigma_v_tot_ms": round(sv + 0.25, 3),
                    "methods": {m: _make_mock_method_metrics(max(5.0, 44.0 - 15.0 * sv + offsets[m]), 30.0, -0.3) for m in methods},
                }
                for sv in (0.05, 0.15, 0.30, 0.60, 1.00, 1.50)
            ],
            "weather_vel_sweep": [
                {
                    "weather_vel_ms": v,
                    "methods": {
                        m: _make_mock_method_metrics(
                            39.0 + offsets[m],
                            35.0 + offsets[m],
                            (-0.9 if m == "gmap_spectral" else -14.6) if v == 0.0 else -0.3,
                        )
                        for m in methods
                    },
                }
                for v in (0.0, 1.0, 2.0, 4.0, 8.0, 14.0, 22.0)
            ],
            "turbine_yaw_sweep": [
                {
                    "yaw_deg": float(yaw),
                    "rpm": 14.0,
                    "v_tip_radial_ms": round(79.1 * (yaw / 90.0), 2),
                    "raw_sw_ms": round(0.4 + 0.08 * yaw, 2),
                    "methods": {
                        m: _make_mock_method_metrics(42.0 - 0.31 * yaw + offsets[m], 20.0, -0.5)
                        for m in methods
                    },
                }
                for yaw in (0, 15, 30, 45, 60, 75, 90)
            ],
            "window_leakage_sweep": [
                {
                    "window": wname,
                    "csr_db": 50.0,
                    "peak_db": 0.0,
                    "far_floor_db": fl,
                    "rel_floor_db": fl,
                    "vel_axis_ms": vel_axis,
                    "psd_db": [round(0.0 if i == n_v // 2 else fl + (i % 3), 2) for i in range(n_v)],
                }
                for wname, fl in (("rect", -32.0), ("hann", -56.0), ("blackman", -78.0), ("blackman_harris", -96.0))
            ],
        },
        "serial_benchmarks": {
            "provenance": "Physics Simulation (Serial CPU Benchmark)",
            "n_gates": 256,
            "n_pulses": 128,
            "n_repeats": 5,
            "methods": {
                "mti_2pulse": {"median_ms": 0.4, "p95_ms": 0.5, "us_per_gate": 1.6, "peak_mem_kb": 120.0, "flops_per_gate": 512.0, "big_o": "O(N)", "memory_bytes_per_gate": 2048, "description": "2-pulse canceller"},
                "mti_3pulse": {"median_ms": 0.6, "p95_ms": 0.7, "us_per_gate": 2.3, "peak_mem_kb": 135.0, "flops_per_gate": 768.0, "big_o": "O(N)", "memory_bytes_per_gate": 2048, "description": "3-pulse canceller"},
                "elliptic_iir": {"median_ms": 1.8, "p95_ms": 2.1, "us_per_gate": 7.0, "peak_mem_kb": 210.0, "flops_per_gate": 3200.0, "big_o": "O(N)", "memory_bytes_per_gate": 4096, "description": "Elliptic IIR"},
                "legendre_reg": {"median_ms": 2.4, "p95_ms": 2.9, "us_per_gate": 9.4, "peak_mem_kb": 310.0, "flops_per_gate": 6400.0, "big_o": "O(N P^2)", "memory_bytes_per_gate": 8192, "description": "Legendre regression"},
                "gmap_spectral": {"median_ms": 11.2, "p95_ms": 12.8, "us_per_gate": 43.8, "peak_mem_kb": 512.5, "flops_per_gate": 28500.0, "big_o": "O(N log N)", "memory_bytes_per_gate": 16384, "description": "Spectral GMAP"},
            },
        },
        "spot_check_rdms": {
            "provenance": "Physics Simulation",
            "nominal_ground_weather": {
                "title": "Nominal Ground Clutter + Weather",
                "range_km": desc_range,
                "vel_axis_ms": vel_axis,
                "noise_floor_db": -39.2,
                "unfiltered_db": _make_rdm_matrix(n_r, n_v),
                "filtered_db": {
                    "mti_3pulse": _make_rdm_matrix(n_r, n_v, peak=-14.0),
                    "elliptic_iir": _make_rdm_matrix(n_r, n_v, peak=-11.0),
                    "legendre_reg": _make_rdm_matrix(n_r, n_v, peak=-12.0),
                    "gmap_spectral": _make_rdm_matrix(n_r, n_v, peak=-10.0),
                },
                "metrics": {
                    "gmap_spectral": _make_mock_method_metrics(41.2, 38.1, -0.3),
                    "mti_3pulse": _make_mock_method_metrics(37.4, 34.2, -0.8),
                },
            },
            "turbine_blade_flash": {
                "title": "Turbine Rotating Blade-Flash",
                "range_km": list(reversed(desc_range)),
                "vel_axis_ms": vel_axis,
                "noise_floor_db": -39.0,
                "unfiltered_db": _make_rdm_matrix(n_r, n_v),
                "filtered_db": {
                    "mti_3pulse": _make_rdm_matrix(n_r, n_v, peak=-8.0),
                    "legendre_reg": _make_rdm_matrix(n_r, n_v, peak=-9.0),
                    "gmap_spectral": _make_rdm_matrix(n_r, n_v, peak=-7.5),
                },
                "spectrogram": {
                    "time_s": [round(i * 0.05, 3) for i in range(10)],
                    "vel_axis_ms": vel_axis,
                    "stft_db": _make_rdm_matrix(n_v, 10),
                    "noise_floor_db": -38.5,
                    "flash_freq_hz": 1.4,
                },
                "metrics": {"raw_sw_ms": 6.4, "v_tip_radial_ms": 79.1},
            },
            "zero_vel_embedded_weather": {
                "title": "Zero-Velocity Embedded Weather",
                "range_km": list(reversed(desc_range)),
                "vel_axis_ms": vel_axis,
                "noise_floor_db": -39.5,
                "unfiltered_db": _make_rdm_matrix(n_r, n_v),
                "filtered_db": {
                    "mti_3pulse": _make_rdm_matrix(n_r, n_v, peak=-22.0),
                    "gmap_spectral": _make_rdm_matrix(n_r, n_v, peak=-10.0),
                },
                "metrics": {
                    "mti_3pulse": _make_mock_method_metrics(36.0, 22.0, -14.6),
                    "gmap_spectral": _make_mock_method_metrics(38.0, 34.0, -0.9),
                },
            },
            "kddc_wf1_synthetic_rdm": {
                "title": "KDDC WF1 Cimarron East Synthetic",
                "range_km": list(reversed(desc_range)),
                "vel_axis_ms": vel_axis,
                "noise_floor_db": -38.8,
                "rdm_db": _make_rdm_matrix(n_r, n_v),
            },
        },
        "kddc_ppi_comparison": {
            "radar_lat": 37.760834,
            "radar_lon": -99.968887,
            "provenance_empirical": "Empirical/Measured",
            "provenance_synthetic": "Physics Simulation",
            "turbines_roi": [
                {"lat": 37.86, "lon": -100.28, "x_km": -25.8, "y_km": 11.0, "project": "Cimarron", "rotor_diam_m": 108.0, "roi": "WF1_Cimarron_East_WNW"},
                {"lat": 37.83, "lon": -99.72, "x_km": 21.9, "y_km": 7.7, "project": "Spearville", "rotor_diam_m": 100.0, "roi": "WF4_Spearville_ENE"},
            ],
            "rois": {
                "WF1_Cimarron_East_WNW": {"x_min_km": -32.0, "x_max_km": -22.0, "y_min_km": 8.5, "y_max_km": 16.0, "lat_min": 37.837, "lat_max": 37.905, "lon_min": -100.332, "lon_max": -100.219},
                "Central_Tornadic_Supercell": {"x_min_km": -22.0, "x_max_km": 10.0, "y_min_km": -16.0, "y_max_km": 6.0, "lat_min": 37.617, "lat_max": 37.815, "lon_min": -100.219, "lon_max": -99.855},
            },
            "empirical_points": [
                {"lat": 37.86, "lon": -100.27, "x_km": -25.0, "y_km": 11.0, "z_dbz": 24.5, "vel_ms": 2.1, "sw_ms": 3.5, "roi_tag": "WF1_Cimarron_East_WNW"},
                {"lat": 37.70, "lon": -100.02, "x_km": -4.5, "y_km": -6.7, "z_dbz": 58.0, "vel_ms": -18.4, "sw_ms": 1.9, "roi_tag": "Central_Tornadic_Supercell"},
            ],
            "synthetic_points": [
                {"lat": 37.86, "lon": -100.27, "x_km": -25.0, "y_km": 11.0, "z_dbz": 35.2, "vel_ms": 0.4, "sw_ms": 5.1, "roi_tag": "WF1_Cimarron_East_WNW", "z_diff_db": 10.7, "sw_diff_ms": 1.6},
                {"lat": 37.70, "lon": -100.02, "x_km": -4.5, "y_km": -6.7, "z_dbz": 57.6, "vel_ms": -18.0, "sw_ms": 2.0, "roi_tag": "Central_Tornadic_Supercell", "z_diff_db": -0.4, "sw_diff_ms": 0.1},
            ],
            "synthetic_post_gmap_summary": {
                "roi_medians": {
                    "WF1_Cimarron_East_WNW": {
                        "emp_z_med": 24.1,
                        "sim_raw_z_med": 35.5,
                        "sim_gmap_z_med": 27.8,
                        "gmap_z_attenuation_db": 7.7,
                        "z_gap_raw_db": 11.4,
                        "z_gap_gmap_db": 3.7,
                        "emp_sw_med": 3.4,
                        "sim_raw_sw_med": 5.1,
                        "sim_gmap_sw_med": 3.9,
                        "sw_gap_raw_ms": 1.7,
                        "sw_gap_gmap_ms": 0.5,
                    }
                },
                "note": "GMAP lowers stationary tower clutter while spinning-blade Doppler spread remains.",
            },
            "roi_histograms": {
                "All_WF_Combined": {
                    "units": "percent",
                    "z_bins": [7.5, 22.5, 37.5, 52.5],
                    "z_emp": [11.1, 50.0, 33.3, 5.6],
                    "z_sim": [4.4, 22.2, 53.3, 20.0],
                    "n_z_emp": 90,
                    "n_z_sim": 90,
                    "v_bins": [-22.5, -7.5, 7.5, 22.5],
                    "v_emp": [8.9, 38.9, 42.2, 10.0],
                    "v_sim": [5.6, 44.4, 44.4, 5.6],
                    "n_v_emp": 90,
                    "n_v_sim": 90,
                    "sw_bins": [1.0, 3.0, 5.0, 7.0],
                    "sw_emp": [13.3, 42.2, 31.1, 13.3],
                    "sw_sim": [4.4, 22.2, 40.0, 33.3],
                    "n_sw_emp": 90,
                    "n_sw_sim": 90,
                },
                "Central_Tornadic_Supercell": {
                    "units": "percent",
                    "z_bins": [7.5, 22.5, 37.5, 52.5],
                    "z_emp": [2.2, 11.1, 33.3, 53.3],
                    "z_sim": [2.2, 11.1, 33.3, 53.3],
                    "n_z_emp": 90,
                    "n_z_sim": 90,
                    "v_bins": [-22.5, -7.5, 7.5, 22.5],
                    "v_emp": [22.2, 27.8, 22.2, 27.8],
                    "v_sim": [22.2, 27.8, 22.2, 27.8],
                    "n_v_emp": 90,
                    "n_v_sim": 90,
                    "sw_bins": [1.0, 3.0, 5.0, 7.0],
                    "sw_emp": [50.0, 33.3, 11.1, 5.6],
                    "sw_sim": [48.9, 34.4, 11.1, 5.6],
                    "n_sw_emp": 90,
                    "n_sw_sim": 90,
                },
            },
        },
    }


def test_dashboard_build_and_standards(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.json"
    html_path = tmp_path / "dashboard.html"
    metrics_path.write_text(json.dumps(_build_mock_metrics()), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(BUILDER_SCRIPT), "--metrics", str(metrics_path), "--output", str(html_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert html_path.exists(), proc.stdout
    html_text = html_path.read_text(encoding="utf-8")

    # 1. Valid basic HTML & zero raw <canvas> elements
    validator = _SimpleHtmlValidator()
    validator.feed(html_text)
    assert "<!DOCTYPE html>" in html_text
    assert "</html>" in html_text
    assert not validator.has_canvas, "Dashboard must use Plotly.js, never raw <canvas>"
    assert "plotly-2.35.2.min.js" in html_text
    assert "Plotly.react" in html_text

    # 2. Zero literal NaN or undefined anywhere in emitted HTML
    assert "NaN" not in html_text, "Found literal NaN in generated dashboard HTML"
    assert "undefined" not in html_text, "Found literal undefined in generated dashboard HTML"

    # 3. Carbon Graphite dark theme + synced light toggle
    for token in ("#0D0E10", "#15171A", "#111316", "#272B31", "#ECEEF2", "#4DA3FF", "#F06A50", "#2EC492", "#E8B339", "#B084F5", "#969EA9"):
        assert token in html_text, f"Missing Carbon Graphite token: {token}"
    assert "carto-darkmatter" in html_text
    assert "carto-positron" in html_text
    assert "open-street-map" in html_text
    assert "World_Imagery" in html_text

    # 4. Exact MATLAB Parula stops
    for stop in ("#352A87", "#0F6CD6", "#1AA0B2", "#6EBE74", "#F6C437", "#F9FB0E"):
        assert stop in html_text, f"Missing Parula colorstop: {stop}"

    # 5. scattermap + uirevision + scrollZoom + provenance tags
    assert "scattermap" in html_text
    assert "uirevision" in html_text
    assert "scrollZoom" in html_text
    assert "Empirical/Measured" in html_text
    assert "Physics Simulation" in html_text
    assert "DIAGNOSTIC_DIVERGENCE" in html_text
    assert "deadbeef1234" in html_text

    # 6. KPI binding check (computed from mock metrics: GMAP -0.9 vs MTI-3 -14.6 => +13.7 dB)
    assert "+13.7 dB" in html_text
    assert "43.8 µs/gate" in html_text

    # 7. Extract embedded METRICS JSON to verify ascending Range axis & noise-floor dynamic range
    m = re.search(r"const METRICS = (\{.*?\});\s*const PARULA =", html_text, flags=re.S)
    assert m is not None, "Could not locate embedded METRICS JSON"
    embedded = json.loads(m.group(1))
    nom = embedded["spot_check_rdms"]["nominal_ground_weather"]
    assert nom["range_km"] == sorted(nom["range_km"]), "range_km must be normalized ascending (bottom-to-top)"
    assert nom["display_zmin"] == pytest.approx(-42.7, abs=0.1)  # noise_floor (-39.2) - 3.5
    assert nom["display_zmin"] > -100.0, "Deep null (-120 dB) must not pull zmin down"

    # 7b. Verify STFT spectrogram orientation & percent histogram/post-GMAP bindings
    turb_spec = embedded["spot_check_rdms"]["turbine_blade_flash"]["spectrogram"]
    assert len(turb_spec["stft_db"]) == len(turb_spec["vel_axis_ms"])
    assert len(turb_spec["stft_db"][0]) == len(turb_spec["time_s"])
    assert 'title: "Time (s)"' in html_text
    assert "Gate Share (%)" in html_text
    assert "z_gap_gmap_db" in html_text
    assert "flash_freq_hz" in html_text

    # 7c. Batch B polish, provenance, favicon, data-metric & scorecard regressions
    assert 'rel="icon" type="image/svg+xml"' in html_text
    assert "flex-shrink: 0;" in html_text
    assert 'data-metric="falsification_audit.n_passed"' in html_text
    assert 'data-metric="headline_kpis.gmap_zero_vel_advantage_db"' in html_text
    assert 'data-metric="serial_benchmarks.methods.gmap_spectral.us_per_gate"' in html_text
    assert "GMAP Turbine CA Collapse" in html_text
    assert "Broadside Turbine CA Collapse" not in html_text
    assert ".slice(0, 4)" not in html_text
    assert "Empirical-Seeded Reference" in html_text
    assert "doppler_khz" in html_text
    assert "git_dirty" in html_text
    assert "fast_mode" in html_text
    assert "const roiStroke = isLightMap ? \"#16191D\" : \"#ECEEF2\";" in html_text
    assert "ΔZ (sim−emp)" in html_text
    assert "[object Object]" not in html_text

    # 8. Optional prose voice gate check (if available in environment)
    if VOICE_GATE.exists():
        vg = subprocess.run(
            [sys.executable, str(VOICE_GATE), "--lint-html", str(html_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "[FLAG" not in vg.stdout, f"Prose voice gate flagged paragraphs:\n{vg.stdout}"
