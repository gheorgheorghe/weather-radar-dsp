"""Lightweight verification suite for `scripts/build_report.py` ->
`out/report.html` and `docs/index.html` (Days 1–4 + v2 auto-detection hook).
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from PIL import Image

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import build_report as report_mod  # noqa: E402


def _extract_report_json(html: str) -> tuple[str, dict]:
    m = re.search(
        r'<script id="report-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert m is not None, "Missing embedded <script id='report-data'> JSON block"
    raw = m.group(1)
    assert "undefined" not in raw, "Found literal 'undefined' inside embedded JSON payload"
    assert re.search(r"\bNaN\b", raw) is None, "Found literal 'NaN' inside embedded JSON payload"
    assert re.search(r"\bInfinity\b", raw) is None, "Found literal 'Infinity' inside embedded JSON payload"
    parsed = json.loads(raw.replace("<\\/", "</"))
    return raw, parsed


def test_report_html_and_docs_mirror_integrity() -> None:
    """Verify out/report.html and docs/index.html exist, match, have zero JS errors,
    contain all Days 1–4 sections, Plotly payloads, and ./showcase.html CTA links."""
    out_html = ROOT / "out" / "report.html"
    docs_html = ROOT / "docs" / "index.html"
    assert out_html.exists(), "out/report.html missing; run scripts/build_report.py first"
    assert docs_html.exists(), "docs/index.html missing"

    html = out_html.read_text(encoding="utf-8")
    docs_text = docs_html.read_text(encoding="utf-8")
    assert html == docs_text, "docs/index.html is out of sync with out/report.html"

    size_bytes = out_html.stat().st_size
    assert 500_000 < size_bytes < 11_000_000, f"Unexpected HTML size: {size_bytes / 1e6:.2f} MB"

    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert html.rstrip().endswith("</html>")

    # Zero unreplaced template placeholders
    unreplaced = re.findall(r"__[A-Z0-9_]+__", html)
    assert unreplaced == [], f"Found unreplaced placeholders: {unreplaced}"

    # Balanced script tags
    assert len(re.findall(r"<script\b", html)) == len(re.findall(r"</script>", html))

    # Zero JS syntax errors via `node --check` on every inline JS block
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.DOTALL)
    js_blocks = [s for s in scripts if s.strip() and not s.lstrip().startswith("{")]
    assert len(js_blocks) >= 1, "Expected at least one inline JS block"
    for idx, block in enumerate(js_blocks):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
            tmp.write(block)
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(["node", "--check", str(tmp_path)], capture_output=True, text=True)
            assert proc.returncode == 0, f"JS syntax error in script block #{idx}:\n{proc.stderr}"
        finally:
            tmp_path.unlink(missing_ok=True)

    # Required UI sections, Days 1–5 badges, Plotly divs, and bidirectional ./showcase.html links
    required_snippets = [
        "plotly-2.35.2.min.js",
        "Days 1–5 Complete",
        'href="./showcase.html"',
        "Open Interactive Executive Showcase",
        'id="overview"',
        'id="day1"',
        'id="day2"',
        'id="day3"',
        'id="day4"',
        'id="day4-attenuation"',
        'id="day4-clutter"',
        'id="day4-sim2real"',
        'id="day4-edge"',
        'id="day4_v2_card"',
        'id="day5"',
        'id="table_day5_cascade"',
        'id="table_day5_kdyx"',
        'id="roadmap"',
        'id="plot_day1_kddc_map"',
        'id="plot_day1_kfws_map"',
        'id="plot_day2_radial"',
        'id="plot_day2_spatial"',
        'id="plot_day2_pareto"',
        'id="plot_day2_zoom"',
        'id="plot_day3_splits"',
        'id="plot_day3_patch"',
        'id="plot_day4_att_compare"',
        'id="plot_day4_clutter_pareto"',
        'id="plot_day4_band_stress"',
        'id="plot_day4_edge_latency"',
        "98.5%",
        "493&times;",
        "r = 0.910",
    ]
    for snippet in required_snippets:
        assert snippet in html, f"Missing expected HTML snippet: {snippet!r}"

    # Verify embedded WebP figures decode cleanly
    webp_uris = re.findall(r"data:image/webp;base64,[A-Za-z0-9+/=]+", html)
    assert len(webp_uris) >= 9, f"Expected >= 9 WebP figures, found {len(webp_uris)}"
    for uri in webp_uris[:12]:
        _, b64 = uri.split(",", 1)
        img = Image.open(BytesIO(base64.b64decode(b64)))
        assert img.width >= 300 and img.height >= 200


def test_report_embedded_json_all_days_schema() -> None:
    """Validate Days 1–4 JSON data structures and key quantitative metrics."""
    html = (ROOT / "out" / "report.html").read_text(encoding="utf-8")
    _, data = _extract_report_json(html)

    # Day 1
    assert data["day1"]["kddc"]["n_turbines_total"] >= 800
    assert len(data["day1"]["kddc"]["usgs_roi_table"]) == 5

    # Day 2
    assert len(data["day2"]["radial"]["range_km"]) > 400
    assert len(data["day2"]["pareto"]) >= 7
    assert data["day2"]["naive_rhohv"]["tds_carve"] == 100.0

    # Day 3
    assert len(data["day3"]["volumes"]) == 11
    assert data["day3"]["att_patch"]["leakage_max_abs_in_blindzone"] == 0.0

    # Day 4A — Attenuation Showdown across KFWS, KDDC, KLSX, KLBB
    d4 = data["day4"]
    sweeps = {r["site"]: r for r in d4["attenuation_sweeps"]}
    assert set(sweeps.keys()) == {"KFWS", "KDDC", "KLSX", "KLBB"}
    assert sweeps["KFWS"]["ai_all_rec_pct"] == 91.8
    assert sweeps["KFWS"]["ai_ext_rec_pct"] == 75.3
    assert sweeps["KFWS"]["ai_surv_rmse_db"] == 1.18
    assert sweeps["KFWS"]["zphi_surv_rmse_db"] == 1.44
    for s in sweeps.values():
        assert s["clear_fa40_pct"] == 0.0
        assert s["pia_monotonic"] is True

    # Day 4B — KDDC Clutter Pareto Breakthrough
    clt = d4["clutter"]
    assert clt["ai50"]["wf_recall_pct"] == 98.5
    assert clt["ai50"]["tds_carve_pct"] == 0.3
    assert clt["ai50"]["wf5_embedded_pct"] == 100.0
    assert clt["ai65"]["wf_recall_pct"] == 97.1
    assert clt["ai65"]["tds_carve_pct"] == 0.1
    assert clt["cmd45"]["tds_carve_pct"] == 29.9
    assert len(clt["fuzzy_pareto"]) >= 7
    assert len(clt["ai_pareto"]) >= 8

    # Day 4C — Real Furuno X-Band & Ku-Band Stress Test
    rx = d4["real_xband"]
    f3 = rx["furuno_v3"]
    assert f3["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_zeroshot"]["pearson_r"] == 0.91
    assert f3["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_zeroshot"]["rmse_db"] == 2.7
    assert f3["surviving_severe_z35_consistency"]["ai_vs_zphi_rmse_db"] == 0.27
    assert f3["far_side_behind_kdp3_recovery"]["mean_ai_gain_db"] == 12.53
    assert f3["physics_checks"]["clear_air_false_alarm_z40_pct"] == 0.0
    assert rx["furuno_v10"]["physics_checks"]["clear_air_false_alarm_z40_pct"] == 0.0
    assert rx["kuband_kfws"]["raw_kuband_degradation"]["severe_core_counts"]["extinguished_pct"] == 66.3
    assert rx["kuband_kddc"]["raw_kuband_degradation"]["severe_core_counts"]["extinguished_pct"] == 41.1
    assert len(rx["band_comparison"]) == 4

    # Day 4D — Edge Compute & Latency Benchmarks
    edge_names = [r["name"] for r in d4["edge_benchmarks"]["rows"]]
    assert "Classical ZPHI (1D Ray DSP)" in edge_names
    assert "Classical Fuzzy-Logic CMD" in edge_names
    assert "PolarAttenuationUNet (v1)" in edge_names
    assert "PolarClutterUNet (v1)" in edge_names
    clt_edge = next(r for r in d4["edge_benchmarks"]["rows"] if r["name"] == "PolarClutterUNet (v1)")
    assert clt_edge["onnx_cpu_fp32_ms"] == 572.2
    assert clt_edge["onnx_cpu_int8_ms"] == 623.0
    assert clt_edge["onnx_int8_mb"] == 4.32
    att_edge = next(r for r in d4["edge_benchmarks"]["rows"] if r["name"] == "PolarAttenuationUNet (v1)")
    assert att_edge["onnx_cpu_fp32_ms"] == 1412.0
    assert att_edge["onnx_fp32_mb"] == 16.92
    assert att_edge["onnx_cpu_int8_ms"] == 1121.9
    assert att_edge["onnx_int8_mb"] == 5.61

    # Day 5 — Unified 2-Stage Pipeline & Blind KDYX Generalization
    d5 = data["day5"]
    assert d5["ready"] is True
    assert d5["throughput"]["gpu_fp16_ms"] == 111.25
    assert d5["throughput"]["onnx_int8_mb"] == 9.93
    assert len(d5["kddc_cascade"]["rows"]) == 5
    assert d5["kdyx_blind"]["turbines_within_100km"] == 2064
    assert d5["kdyx_blind"]["storm_z45_low_rho_gates"] == 0
    assert len(d5["kdyx_blind"]["rows"]) == 4


def test_day4_v2_autodetection_hook(tmp_path: Path) -> None:
    """Verify graceful omission when out/day4_v2/ is absent AND automatic v1-vs-v2
    ingestion (table, ONNX INT8 latency, WebP figure) when attenuation_v2_metrics.json lands."""
    # Case 1: Missing v2 directory / JSON
    missing = report_mod.detect_day4_v2_artifacts(tmp_path / "nonexistent_v2")
    assert missing["ready"] is False

    # Case 2: Populated mock v2 directory with Dual-Band X+Ku metrics + ONNX INT8 + PNG
    v2_dir = tmp_path / "day4_v2"
    v2_dir.mkdir()
    mock_png = v2_dir / "kfws_kuband_v2_showdown.png"
    Image.new("RGB", (640, 420), color=(255, 255, 255)).save(mock_png, format="PNG")

    mock_v2 = {
        "train_summary": {"best_epoch": 64, "train_elapsed_sec": 740.0, "peak_train_vram_mb": 3400.0},
        "eval_sweeps": {
            "test": {
                "kfws_bowecho_2024_xband": {
                    "site": "KFWS",
                    "band": "x_band",
                    "polar_attenuation_unet_v2": {
                        "surviving_severe_z40": {"rmse_db": 1.12},
                        "severe_blindzone_recovery": {
                            "extinguished_pct": 27.1,
                            "extinguished_recovered_ge_40dbz_pct": 81.4,
                            "all_severe_recovered_ge_40dbz_pct": 94.2,
                            "extinguished_within_5db_pct": 52.0,
                        },
                        "physics_checks": {
                            "mds_inequality_compliant_pct": 99.8,
                            "clear_air_false_alarm_z40_pct": 0.0,
                        },
                    },
                },
                "kfws_bowecho_2024_kuband": {
                    "site": "KFWS",
                    "band": "ku_band",
                    "polar_attenuation_unet_v2": {
                        "surviving_severe_z40": {"rmse_db": 1.38},
                        "severe_blindzone_recovery": {
                            "extinguished_pct": 66.3,
                            "extinguished_recovered_ge_40dbz_pct": 61.5,
                            "all_severe_recovered_ge_40dbz_pct": 74.1,
                            "extinguished_within_5db_pct": 38.2,
                        },
                        "physics_checks": {
                            "mds_inequality_compliant_pct": 99.5,
                            "clear_air_false_alarm_z40_pct": 0.0,
                        },
                    },
                },
            }
        },
        "latency_benchmark": {
            "sweep_shape": [1, 10, 720, 512],
            "complexity": {
                "params_millions": 3.92,
                "gmacs_per_sweep": 108.4,
                "weights_fp32_mb": 15.68,
                "weights_fp16_mb": 7.84,
                "weights_int8_mb": 3.92,
            },
            "timings_ms": {
                "cuda_fp32_ms": 69.0,
                "cuda_fp32_vram_mb": 745.0,
                "cuda_fp16_ms": 58.1,
                "cuda_fp16_vram_mb": 635.0,
                "cuda_bf16_ms": 57.4,
                "cpu_fp32_ms": 1950.0,
                "onnx_cpu_fp32_ms": 610.0,
                "onnx_cpu_int8_ms": 645.0,
            },
            "onnx_fp32_mb": 15.9,
            "onnx_int8_mb": 4.45,
        },
        "outputs": [str(mock_png)],
    }
    (v2_dir / "attenuation_v2_metrics.json").write_text(json.dumps(mock_v2), encoding="utf-8")

    payload, _ = report_mod.build_day4_payload(
        day4_dir=ROOT / "out" / "day4",
        real_xband_dir=ROOT / "out" / "day4_real_xband",
        day4_v2_dir=v2_dir,
        classical_cpu_ms={"zphi_720x512_ms": 100.0, "fuzzy_cmd_720x512_ms": 80.0},
    )
    v2 = payload["v2"]
    assert v2["ready"] is True
    assert len(v2["sweep_rows"]) == 2
    ku_row = next(r for r in v2["sweep_rows"] if r["band"] == "ku")
    assert ku_row["v2_ext_rec_pct"] == 61.5
    assert ku_row["v1_ext_rec_pct"] == 0.0
    assert len(v2["figures"]) == 1
    assert v2["figures"][0]["data_uri"].startswith("data:image/webp;base64,")

    # Edge table & band comparison chart should auto-include v2!
    edge_names = [r["name"] for r in payload["edge_benchmarks"]["rows"]]
    assert "PolarAttenuationUNetV2 (X+Ku)" in edge_names
    kfws_ku_bar = next(r for r in payload["real_xband"]["band_comparison"] if r["site"] == "KFWS" and r["band"] == "Ku-Band")
    assert kfws_ku_bar["ai_v2_all_rec_pct"] == 74.1
