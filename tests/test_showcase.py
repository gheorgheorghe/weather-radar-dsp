"""Automated verification for `scripts/build_showcase.py` -> `docs/showcase.html`."""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import build_showcase as showcase_mod  # noqa: E402


def _extract_embedded_json(html: str) -> dict:
    match = re.search(
        r'<script id="showcase-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None, "Missing embedded showcase-data JSON script block"
    raw_json = match.group(1).replace("<\\/", "</")
    assert "undefined" not in raw_json, "Found literal 'undefined' inside embedded JSON payload"
    return json.loads(raw_json)


def _decode_data_uri_size(data_uri: str) -> tuple[int, int]:
    assert data_uri.startswith("data:image/"), f"Expected image data URI, got {data_uri[:32]!r}"
    _, b64_part = data_uri.split(",", 1)
    img = Image.open(BytesIO(base64.b64decode(b64_part)))
    return img.size


def test_build_showcase_cli_and_html_integrity() -> None:
    """Run build_showcase.py strictly on CPU and validate generated docs/showcase.html."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "build_showcase.py")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote interactive showcase" in proc.stdout

    out_html = ROOT / "docs" / "showcase.html"
    assert out_html.exists(), "docs/showcase.html was not created"

    size_bytes = out_html.stat().st_size
    assert 50_000 < size_bytes < 3_500_000, f"Unexpected HTML size: {size_bytes} bytes (must be < 3.5 MB)"

    html = out_html.read_text(encoding="utf-8")
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert html.rstrip().endswith("</html>")

    # Zero broken template placeholders (ignore legitimate nested JSON/LaTeX closing '}}')
    assert "{{" not in html
    assert re.search(r"\{\{.*?\}\}", html) is None
    assert "__SHOWCASE_DATA_JSON__" not in html

    # Balanced script tags
    assert len(re.findall(r"<script\b", html)) == len(re.findall(r"</script>", html))

    # Required UI sections & controls
    required_snippets = [
        "plotly-2.35.2.min.js",
        "setAudience('executive')",
        "setAudience('engineer')",
        "Executive / Plain-English Story",
        "Radar Engineer Deep Dive",
        'id="curtain-c1"',
        'id="c1-slider"',
        'data-c1-stage="raw"',
        'data-c1-stage="zphi"',
        'data-c1-stage="ai"',
        'id="curtain-c2"',
        'id="c2-slider"',
        'data-c2-stage="raw"',
        'data-c2-stage="cmd"',
        'data-c2-stage="ai"',
        'href="#case-sim2real"',
        'id="case-sim2real"',
        'data-c3-view="furuno_v3"',
        'data-c3-view="furuno_v10"',
        'data-c3-view="kfws_ku"',
        'data-c3-view="kddc_ku"',
        'id="c3-gallery-img"',
        'id="plot-xband-kuband"',
        "setBandChartMode('recovery')",
        "setBandChartMode('rmse')",
        "setBandChartMode('blind')",
        'id="plot-kfws-radial"',
        'id="plot-kddc-pareto"',
        'id="plot-edge-latency"',
        'href="./index.html"',
    ]
    for snippet in required_snippets:
        assert snippet in html, f"Missing required element in showcase.html: {snippet}"

    data = _extract_embedded_json(html)

    # Pixel-for-pixel alignment check across all Case 1 (KFWS) curtain panels
    c1_imgs = [v for v in data["case1_kfws"]["images"].values() if v is not None]
    assert len(c1_imgs) >= 3
    c1_sizes = {_decode_data_uri_size(uri) for uri in c1_imgs}
    assert len(c1_sizes) == 1, f"Case 1 curtain images are not pixel-aligned: {c1_sizes}"

    # Pixel-for-pixel alignment check across all Case 2 (KDDC) curtain panels
    c2_imgs = [v for v in data["case2_kddc"]["images"].values() if v is not None]
    assert len(c2_imgs) >= 3
    c2_sizes = {_decode_data_uri_size(uri) for uri in c2_imgs}
    assert len(c2_sizes) == 1, f"Case 2 curtain images are not pixel-aligned: {c2_sizes}"

    # Case 3: Real-Hardware Furuno X-Band Sim-to-Real & Ku-Band (13.6 GHz) checks
    assert data["meta"]["real_xband_live"] is True
    c3 = data["case3_sim2real"]
    assert c3["ready"] is True
    assert c3["figures_ready"] is True

    # Verify all 4 compressed WebP validation figures decode cleanly
    for fig_key in ("furuno_v3", "furuno_v10", "kfws_ku", "kddc_ku"):
        uri = c3["images"][fig_key]
        assert uri is not None and uri.startswith("data:image/webp;base64,"), f"Expected WebP embed for {fig_key}"
        w, h = _decode_data_uri_size(uri)
        assert 400 <= w <= 1450 and h >= 300, f"Unexpected dimensions for {fig_key}: {(w, h)}"

    # Verify exact Furuno v3, Furuno v10, and Ku-Band metrics
    f3 = c3["furuno_v3"]
    assert f3["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_zeroshot"]["pearson_r"] == 0.91
    assert f3["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_zeroshot"]["rmse_db"] == 2.7
    assert f3["surviving_severe_z35_consistency"]["ai_vs_zphi_rmse_db"] == 0.27
    assert f3["far_side_behind_kdp3_recovery"]["mean_ai_gain_db"] == 12.53
    assert f3["physics_checks"]["clear_air_false_alarm_z40_pct"] == 0.0

    f10 = c3["furuno_v10"]
    assert f10["physics_checks"]["clear_air_false_alarm_z15_pct"] == 0.0
    assert f10["physics_checks"]["clear_air_false_alarm_z40_pct"] == 0.0
    assert f10["physics_checks"]["ai_mds_inequality_compliant_pct"] >= 99.0

    ku = c3["kuband"]
    assert ku["derived_gamma_h_ku_db_per_deg"] == 0.52
    assert ku["kfws"]["raw_kuband_degradation"]["severe_core_counts"]["extinguished_pct"] == 66.3
    assert ku["kfws"]["zeroshot_xband_polar_unet_on_kuband"]["surviving_severe_z40"]["rmse_db"] == 1.47
    assert ku["kfws"]["classical_kuband_zphi"]["surviving_severe_z40"]["rmse_db"] == 1.77
    assert ku["kddc"]["raw_kuband_degradation"]["severe_core_counts"]["extinguished_pct"] == 41.1

    # Verify Plotly X-Band vs Ku-Band grouped bar chart payload
    bc = c3["band_comparison"]
    assert [row["id"] for row in bc] == ["kfws_x", "kfws_ku", "kddc_x", "kddc_ku"]
    for row in bc:
        assert row["extinguished_pct"] > 0
        assert row["raw_surv_rmse_db"] > 0
        assert row["zphi_all_rec_pct"] > 0
        assert row["zphi_surv_rmse_db"] > 0

    # Plotly radial profile & Pareto payloads
    rad = data["case1_kfws"]["radial"]
    n_pts = len(rad["range_km"])
    assert n_pts > 400
    for key in ("z_true", "z_obs_x", "z_hb", "z_zphi", "mds_curve", "extinguished", "pia_true", "pia_zphi"):
        assert len(rad[key]) == n_pts, f"Radial array length mismatch for {key}"
    assert any(rad["extinguished"]), "Expected <MDS extinguished gates on KFWS diagnostic ray"

    pareto = data["case2_kddc"]["pareto"]
    assert len(pareto["cmd"]) >= 7
    assert pareto["naive"]["tds_carve_pct"] == 100.0

    # Classical CPU latency timings
    cpu_ms = data["benchmarks"]["classical_cpu_ms"]
    assert cpu_ms["zphi_720x512_ms"] > 0
    assert cpu_ms["fuzzy_cmd_720x512_ms"] > 0


def test_day4_artifact_autodetection_and_integration(tmp_path: Path) -> None:
    """Verify graceful empty-dir fallback and seamless Day 4 JSON integration in isolation."""
    empty_state = showcase_mod.detect_day4_artifacts(tmp_path)
    assert empty_state["attenuation_ready"] is False
    assert empty_state["clutter_ready"] is False
    assert empty_state["attenuation_ckpt_ready"] is False
    assert empty_state["clutter_ckpt_ready"] is False

    # Write mock Day 4 metrics matching exact train_attenuation.py & train_clutter.py schemas
    mock_att = {
        "train_summary": {"best_epoch": 68, "train_elapsed_sec": 310.4, "peak_train_vram_mb": 1420.0},
        "eval_sweeps": {
            "test": {
                "kfws_bowecho_2024": {
                    "site": "KFWS",
                    "eval_lim_km": 120.0,
                    "polar_attenuation_unet": {
                        "surviving_severe_z40": {"rmse_db": 1.18, "mae_db": 0.89, "bias_db": 0.12},
                        "extinguished_severe_z40": {"rmse_db": 5.42, "mae_db": 4.10, "bias_db": -0.8},
                        "severe_blindzone_recovery": {
                            "total_severe_gates": 40418,
                            "extinguished_severe_gates": 10955,
                            "extinguished_pct": 27.1,
                            "extinguished_recovered_ge_40dbz_pct": 64.5,
                            "extinguished_within_5db_pct": 58.2,
                            "all_severe_recovered_ge_40dbz_pct": 90.1,
                        },
                        "physics_checks": {
                            "pia_monotonic_non_decreasing": True,
                            "mds_inequality_compliant_pct": 98.7,
                            "clear_air_false_alarm_z40_pct": 0.012,
                        },
                    },
                }
            }
        },
        "latency_benchmark": {
            "sweep_shape": [1, 7, 720, 512],
            "device_name": "NVIDIA GeForce RTX 5070 Laptop GPU",
            "complexity": {
                "params": 3120000,
                "params_millions": 3.12,
                "weights_fp32_mb": 12.48,
                "weights_fp16_mb": 6.24,
                "weights_int8_mb": 3.12,
                "gmacs_per_sweep": 28.4,
                "gflops_per_sweep": 56.8,
            },
            "timings_ms": {
                "cuda_fp32_ms": 24.5,
                "cuda_fp32_vram_mb": 412.0,
                "cuda_fp16_ms": 11.2,
                "cuda_fp16_vram_mb": 228.5,
                "cpu_fp32_ms": 295.0,
                "onnx_cpu_fp32_ms": 182.4,
            },
        },
        "outputs": ["out/day4/kfws_attenuation_ai_showdown.png"],
    }

    mock_clt = {
        "train_summary": {"best_epoch": 39, "train_elapsed_sec": 215.0, "peak_train_vram_mb": 1180.0},
        "kddc_real_benchmarks": {
            "polar_clutter_unet_t50": {
                "wind_farms_overall": {
                    "total_gates_z_ge_25": 1562,
                    "excised_recall_pct": 96.4,
                    "cleanly_blanked_pct": 94.8,
                },
                "supercell_preservation": {
                    "core_false_carveout_pct": 0.8,
                    "low_rho_hail_tds_false_carveout_pct": 2.1,
                },
            },
            "polar_clutter_unet_pareto_sweep": [
                {
                    "threshold": 0.35,
                    "wind_farm_recall_pct": 97.9,
                    "wind_farm_blanked_pct": 96.5,
                    "supercell_core_false_carveout_pct": 1.5,
                    "low_rho_hail_tds_false_carveout_pct": 4.2,
                },
                {
                    "threshold": 0.50,
                    "wind_farm_recall_pct": 96.4,
                    "wind_farm_blanked_pct": 94.8,
                    "supercell_core_false_carveout_pct": 0.8,
                    "low_rho_hail_tds_false_carveout_pct": 2.1,
                },
                {
                    "threshold": 0.70,
                    "wind_farm_recall_pct": 93.1,
                    "wind_farm_blanked_pct": 91.0,
                    "supercell_core_false_carveout_pct": 0.3,
                    "low_rho_hail_tds_false_carveout_pct": 0.7,
                },
            ],
        },
        "latency_benchmark": {
            "sweep_shape": [1, 10, 720, 512],
            "device_name": "NVIDIA GeForce RTX 5070 Laptop GPU",
            "complexity": {
                "params": 2980000,
                "params_millions": 2.98,
                "weights_fp32_mb": 11.92,
                "weights_fp16_mb": 5.96,
                "weights_int8_mb": 2.98,
                "gmacs_per_sweep": 26.9,
                "gflops_per_sweep": 53.8,
            },
            "timings_ms": {
                "cuda_fp32_ms": 22.1,
                "cuda_fp32_vram_mb": 398.0,
                "cuda_fp16_ms": 10.4,
                "cuda_fp16_vram_mb": 215.0,
                "cpu_fp32_ms": 274.0,
                "onnx_cpu_fp32_ms": 169.5,
            },
        },
        "outputs": ["out/day4/kddc_clutter_ai_showdown.png"],
    }

    (tmp_path / "attenuation_metrics.json").write_text(json.dumps(mock_att), encoding="utf-8")
    (tmp_path / "clutter_metrics.json").write_text(json.dumps(mock_clt), encoding="utf-8")

    out_html = tmp_path / "showcase_day4_mock.html"
    showcase_mod.build_showcase(
        out_path=out_html,
        day4_dir=tmp_path,
        allow_checkpoint_inference=False,
    )

    data = _extract_embedded_json(out_html.read_text(encoding="utf-8"))
    assert data["meta"]["attenuation_day4_live"] is True
    assert data["meta"]["clutter_day4_live"] is True
    assert data["case1_kfws"]["stats"]["ai"]["surviving_severe_z40"]["rmse_db"] == 1.18
    assert data["case2_kddc"]["stats"]["ai"]["wind_farms_overall"]["excised_recall_pct"] == 96.4
    assert len(data["case2_kddc"]["pareto"]["ai"]) == 3
    assert data["benchmarks"]["attenuation_day4"]["timings_ms"]["cuda_fp16_ms"] == 11.2
    assert data["benchmarks"]["clutter_day4"]["timings_ms"]["onnx_cpu_fp32_ms"] == 169.5


def test_real_xband_and_multiband_v2_autowiring(tmp_path: Path) -> None:
    """Verify empty real_xband fallback and automatic Multi-Band v2 Ku-band chart wiring."""
    empty_rx = showcase_mod.detect_real_xband_artifacts(tmp_path)
    assert empty_rx["ready"] is False
    assert empty_rx["figures_ready"] is False
    assert empty_rx["multiband_v2"]["ready"] is False

    # Load real metrics JSON and inject mock Multi-Band v2 Ku-band AI evaluations
    real_json = json.loads((ROOT / "out" / "day4_real_xband" / "real_xband_metrics.json").read_text(encoding="utf-8"))
    real_json["kuband_13p6ghz_benchmark"]["volumes"]["kfws_bowecho_2024"]["multiband_v2_polar_unet_on_kuband"] = {
        "surviving_severe_z40": {"rmse_db": 1.31, "mae_db": 0.92, "bias_db": 0.21},
        "severe_blindzone_recovery": {
            "extinguished_pct": 66.3,
            "all_severe_recovered_ge_40dbz_pct": 78.4,
            "extinguished_recovered_ge_40dbz_pct": 67.8,
        },
    }
    real_json["kuband_13p6ghz_benchmark"]["volumes"]["kddc_supercell_2016"]["multiband_v2_polar_unet_on_kuband"] = {
        "surviving_severe_z40": {"rmse_db": 2.18, "mae_db": 1.54, "bias_db": 0.42},
        "severe_blindzone_recovery": {
            "extinguished_pct": 41.1,
            "all_severe_recovered_ge_40dbz_pct": 81.2,
            "extinguished_recovered_ge_40dbz_pct": 58.6,
        },
    }

    rx_dir = tmp_path / "rx_v2"
    rx_dir.mkdir()
    (rx_dir / "real_xband_metrics.json").write_text(json.dumps(real_json), encoding="utf-8")

    out_html = tmp_path / "showcase_v2_mock.html"
    showcase_mod.build_showcase(
        out_path=out_html,
        day4_dir=tmp_path,
        real_xband_dir=rx_dir,
        allow_checkpoint_inference=False,
    )

    html = out_html.read_text(encoding="utf-8")
    assert "{{" not in html
    assert "__SHOWCASE_DATA_JSON__" not in html
    data = _extract_embedded_json(html)
    assert data["meta"]["real_xband_live"] is True
    assert data["meta"]["multiband_v2_live"] is True

    by_id = {row["id"]: row for row in data["case3_sim2real"]["band_comparison"]}
    assert by_id["kfws_ku"]["ai_v2_all_rec_pct"] == 78.4
    assert by_id["kfws_ku"]["ai_v2_ext_rec_pct"] == 67.8
    assert by_id["kfws_ku"]["ai_v2_surv_rmse_db"] == 1.31
    assert by_id["kddc_ku"]["ai_v2_all_rec_pct"] == 81.2
    assert by_id["kddc_ku"]["ai_v2_ext_rec_pct"] == 58.6
    assert by_id["kddc_ku"]["ai_v2_surv_rmse_db"] == 2.18
