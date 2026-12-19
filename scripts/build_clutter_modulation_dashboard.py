#!/usr/bin/env python3
"""Build a self-contained Carbon Graphite Plotly.js research dashboard from metrics.json.

Reads the frozen clutter-modulation and KDDC validation metrics manifest produced by
``scripts/run_clutter_modulation_study.py`` and emits a single-file interactive HTML
report with zero external data dependencies (all data bound directly to metrics.json).

Offline only: never touches network, FPGA hardware, JTAG, UART, or Vivado.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

# Carbon Graphite default palette (matches /gemini/report-theme/carbon_graphite.py)
CARBON_GRAPHITE: dict[str, Any] = {
    "bg": "#0D0E10",
    "surface": "#15171A",
    "surface_alt": "#1C1F24",
    "border": "#272B31",
    "border_strong": "#363C45",
    "plot_bg": "#111316",
    "grid": "#20242A",
    "ink": "#ECEEF2",
    "ink_secondary": "#BEC4CE",
    "ink_muted": "#8F97A3",
    "ok": "#2EC492",
    "warn": "#E8B339",
    "err": "#F06A50",
    "accent": "#4DA3FF",
    "series": [
        "#4DA3FF",  # Cobalt Sky
        "#F06A50",  # Signal Terracotta
        "#2EC492",  # Jade
        "#E8B339",  # Ochre Gold
        "#B084F5",  # Iris
        "#969EA9",  # Cool Gray
    ],
}

# Exact 16-stop MATLAB Parula colorscale from /gemini/report-theme/carbon_graphite.py
PARULA_COLORSCALE: list[list[Any]] = [
    [0.0000, "#352A87"],
    [0.0667, "#2E3DA4"],
    [0.1333, "#1D56C1"],
    [0.2000, "#0F6CD6"],
    [0.2667, "#0B7FD2"],
    [0.3333, "#1090C3"],
    [0.4000, "#1AA0B2"],
    [0.4667, "#29AD9F"],
    [0.5333, "#46B78B"],
    [0.6000, "#6EBE74"],
    [0.6667, "#96C25E"],
    [0.7333, "#BFC34B"],
    [0.8000, "#E0C03D"],
    [0.8667, "#F6C437"],
    [0.9333, "#FCD733"],
    [1.0000, "#F9FB0E"],
]

METHOD_LABELS: dict[str, str] = {
    "mti_2pulse": "MTI 2-Pulse",
    "mti_3pulse": "MTI 3-Pulse",
    "elliptic_iir": "Elliptic IIR",
    "legendre_reg": "Legendre Regression",
    "gmap_spectral": "GMAP Spectral",
}

PLOTLY_CDN_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so emitted JSON is strictly valid."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _flatten_finite(matrix: Any) -> list[float]:
    out: list[float] = []
    if not isinstance(matrix, list):
        return out
    for row in matrix:
        if isinstance(row, list):
            for v in row:
                f = _safe_float(v)
                if f is not None:
                    out.append(f)
    return out


def _normalize_rdm_orientation(entry: dict[str, Any]) -> None:
    """Ensure every RDM entry has ascending range_km and noise-floor-anchored bounds."""
    r_axis = entry.get("range_km")
    if isinstance(r_axis, list) and len(r_axis) >= 2:
        r0 = _safe_float(r_axis[0])
        r1 = _safe_float(r_axis[-1])
        if r0 is not None and r1 is not None and r0 > r1:
            entry["range_km"] = list(reversed(r_axis))
            for key in ("unfiltered_db", "rdm_db"):
                mat = entry.get(key)
                if isinstance(mat, list):
                    entry[key] = list(reversed(mat))
            filt_map = entry.get("filtered_db")
            if isinstance(filt_map, dict):
                for mk, mat in filt_map.items():
                    if isinstance(mat, list):
                        filt_map[mk] = list(reversed(mat))

    # Pre-compute robust noise-floor dynamic range bounds if missing
    all_vals: list[float] = []
    for key in ("unfiltered_db", "rdm_db"):
        all_vals.extend(_flatten_finite(entry.get(key)))
    nf = _safe_float(entry.get("noise_floor_db"))
    if nf is None and all_vals:
        nf = _percentile(all_vals, 20.0)
        entry["noise_floor_db"] = round(nf, 2) if nf is not None else None
    p998 = _percentile(all_vals, 99.8) if all_vals else None
    if nf is not None:
        entry["display_zmin"] = round(nf - 3.5, 2)
    if p998 is not None:
        zmin = _safe_float(entry.get("display_zmin"))
        if zmin is not None and p998 <= zmin + 1.0:
            p998 = zmin + 1.0
        entry["display_zmax"] = round(p998, 2)

    spec = entry.get("spectrogram")
    if isinstance(spec, dict):
        s_vals = _flatten_finite(spec.get("stft_db"))
        if s_vals:
            s_nf = _safe_float(spec.get("noise_floor_db"))
            if s_nf is None:
                s_nf = _percentile(s_vals, 20.0)
                spec["noise_floor_db"] = round(s_nf, 2) if s_nf is not None else None
            s_hi = _percentile(s_vals, 99.8)
            if s_nf is not None:
                spec["display_zmin"] = round(s_nf - 3.5, 2)
            if s_hi is not None:
                zmin = _safe_float(spec.get("display_zmin"))
                if zmin is not None and s_hi <= zmin + 1.0:
                    s_hi = zmin + 1.0
                spec["display_zmax"] = round(s_hi, 2)


def _compute_kpi_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    """Derive executive KPI values strictly from metrics.json."""
    audit = metrics.get("falsification_audit") or {}
    checks = audit.get("checks") or []
    overall_pass = bool(audit.get("overall_physics_pass", False))
    n_passed = int(audit.get("n_passed", sum(1 for c in checks if c.get("status") == "PASS")))
    n_failed = int(audit.get("n_failed", sum(1 for c in checks if c.get("status") == "FAIL")))
    n_diag = int(audit.get("n_diagnostic", sum(1 for c in checks if c.get("status") == "DIAGNOSTIC_DIVERGENCE")))
    n_total = len(checks) if checks else (n_passed + n_failed + n_diag)

    # GMAP vs MTI-3 zero-velocity weather power bias advantage (dB)
    vel_sweep = (metrics.get("sweeps") or {}).get("weather_vel_sweep") or []
    zero_pt = next(
        (p for p in vel_sweep if _safe_float(p.get("weather_vel_ms")) is not None and abs(float(p["weather_vel_ms"])) < 1e-6),
        vel_sweep[0] if vel_sweep else None,
    )
    gmap_zero_adv_db: float | None = None
    gmap_zero_bias_db: float | None = None
    mti3_zero_bias_db: float | None = None
    if zero_pt and isinstance(zero_pt.get("methods"), dict):
        g_m = zero_pt["methods"].get("gmap_spectral") or {}
        m_m = zero_pt["methods"].get("mti_3pulse") or {}
        gmap_zero_bias_db = _safe_float(g_m.get("weather_power_bias_db"))
        mti3_zero_bias_db = _safe_float(m_m.get("weather_power_bias_db"))
        if gmap_zero_bias_db is not None and mti3_zero_bias_db is not None:
            gmap_zero_adv_db = gmap_zero_bias_db - mti3_zero_bias_db

    # Broadside turbine CA collapse (yaw 0 deg vs 90 deg)
    yaw_sweep = (metrics.get("sweeps") or {}).get("turbine_yaw_sweep") or []
    sorted_yaw = sorted(
        [p for p in yaw_sweep if _safe_float(p.get("yaw_deg")) is not None],
        key=lambda p: float(p["yaw_deg"]),
    )
    ca_collapse_gmap_db: float | None = None
    ca_yaw0_db: float | None = None
    ca_yaw90_db: float | None = None
    if len(sorted_yaw) >= 2:
        p0, p90 = sorted_yaw[0], sorted_yaw[-1]
        m0 = (p0.get("methods") or {}).get("gmap_spectral") or (p0.get("methods") or {}).get("mti_3pulse") or {}
        m90 = (p90.get("methods") or {}).get("gmap_spectral") or (p90.get("methods") or {}).get("mti_3pulse") or {}
        ca_yaw0_db = _safe_float(m0.get("clutter_attenuation_db"))
        ca_yaw90_db = _safe_float(m90.get("clutter_attenuation_db"))
        if ca_yaw0_db is not None and ca_yaw90_db is not None:
            ca_collapse_gmap_db = ca_yaw90_db - ca_yaw0_db

    # KDDC WF vs Supercell SW separation
    kddc_comp = audit.get("kddc_comparison") or {}
    real_m = kddc_comp.get("real_moments") or {}
    sim_m = kddc_comp.get("sim_moments") or {}
    real_wf_sw = _safe_float(((real_m.get("All_WF_Combined") or {}).get("spectrum_width_ms") or {}).get("median"))
    real_sc_sw = _safe_float(((real_m.get("Central_Tornadic_Supercell") or {}).get("spectrum_width_ms") or {}).get("median"))
    sim_wf_sw = _safe_float(((sim_m.get("All_WF_Combined") or {}).get("spectrum_width_ms") or {}).get("median"))
    sim_sc_sw = _safe_float(((sim_m.get("Central_Tornadic_Supercell") or {}).get("spectrum_width_ms") or {}).get("median"))
    real_sw_gap = (real_wf_sw - real_sc_sw) if (real_wf_sw is not None and real_sc_sw is not None) else None
    sim_sw_gap = (sim_wf_sw - sim_sc_sw) if (sim_wf_sw is not None and sim_sc_sw is not None) else None

    # GMAP latency & FLOPs
    bench_methods = (metrics.get("serial_benchmarks") or {}).get("methods") or {}
    gmap_b = bench_methods.get("gmap_spectral") or {}
    gmap_us = _safe_float(gmap_b.get("us_per_gate"))
    gmap_flops = _safe_float(gmap_b.get("flops_per_gate"))
    gmap_mem_kb = _safe_float(gmap_b.get("peak_mem_kb"))

    return {
        "overall_pass": overall_pass,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_diag": n_diag,
        "n_total": n_total,
        "gmap_zero_adv_db": gmap_zero_adv_db,
        "gmap_zero_bias_db": gmap_zero_bias_db,
        "mti3_zero_bias_db": mti3_zero_bias_db,
        "ca_collapse_gmap_db": ca_collapse_gmap_db,
        "ca_yaw0_db": ca_yaw0_db,
        "ca_yaw90_db": ca_yaw90_db,
        "real_sw_gap": real_sw_gap,
        "sim_sw_gap": sim_sw_gap,
        "real_wf_sw": real_wf_sw,
        "real_sc_sw": real_sc_sw,
        "gmap_us": gmap_us,
        "gmap_flops": gmap_flops,
        "gmap_mem_kb": gmap_mem_kb,
    }


def _fmt(val: float | None, decimals: int = 1, unit: str = "", signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    fmt_str = f"{{:{'+' if signed else ''}.{decimals}f}}"
    s = fmt_str.format(val)
    return f"{s} {unit}".strip() if unit else s


def _fmt_flops(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    if val >= 1e6:
        return f"{val / 1e6:.2f} MFLOP"
    if val >= 1e3:
        return f"{val / 1e3:.1f} kFLOP"
    return f"{val:.0f} FLOP"


def _embed_json_safe(data: Any) -> str:
    raw = json.dumps(sanitize_json(data), separators=(",", ":"), allow_nan=False)
    # Prevent premature </script> termination inside HTML
    return raw.replace("</", "<\\/")


def build_dashboard_html(metrics: dict[str, Any]) -> str:
    """Render the complete self-contained HTML dashboard string from metrics dict."""
    prepared = sanitize_json(metrics)
    rdms = prepared.get("spot_check_rdms") or {}
    for key in ("nominal_ground_weather", "turbine_blade_flash", "zero_vel_embedded_weather", "kddc_wf1_synthetic_rdm"):
        if isinstance(rdms.get(key), dict):
            _normalize_rdm_orientation(rdms[key])

    kpi = _compute_kpi_summary(prepared)
    receipt = prepared.get("receipt") or {}
    datasets = receipt.get("datasets") or {}
    kddc_ds = datasets.get("kddc_raw") or {}
    radar_cfg = prepared.get("radar_config") or {}
    audit = prepared.get("falsification_audit") or {}
    failure_modes = audit.get("honest_failure_modes") or []

    gate_label = "PASS" if kpi["overall_pass"] else "FAIL"
    gate_cls = "kpi-ok" if kpi["overall_pass"] else "kpi-err"
    gate_sub = f"{kpi['n_passed']}/{kpi['n_total']} pass · {kpi['n_diag']} diagnostic · {kpi['n_failed']} fail"

    zero_adv_str = _fmt(kpi["gmap_zero_adv_db"], 1, "dB", signed=True)
    zero_adv_sub = f"GMAP {_fmt(kpi['gmap_zero_bias_db'], 1, 'dB')} vs MTI-3 {_fmt(kpi['mti3_zero_bias_db'], 1, 'dB')}"

    ca_col_str = _fmt(kpi["ca_collapse_gmap_db"], 1, "dB", signed=True)
    ca_col_sub = f"Yaw 0° {_fmt(kpi['ca_yaw0_db'], 1, 'dB')} → 90° {_fmt(kpi['ca_yaw90_db'], 1, 'dB')}"

    sw_sep_str = _fmt(kpi["real_sw_gap"], 2, "m/s", signed=True)
    sw_sep_sub = f"KDDC WF {_fmt(kpi['real_wf_sw'], 2)} vs Supercell {_fmt(kpi['real_sc_sw'], 2)} · Sim {_fmt(kpi['sim_sw_gap'], 2, signed=True)}"

    gmap_lat_str = _fmt(kpi["gmap_us"], 1, "µs/gate")
    gmap_lat_sub = f"{_fmt_flops(kpi['gmap_flops'])}/gate · {_fmt(kpi['gmap_mem_kb'], 1, 'KB')} peak"

    kddc_site = html.escape(str(kddc_ds.get("site", "KDDC")))
    kddc_ts = html.escape(str(kddc_ds.get("timestamp", "2016-05-24T23:28:40Z")))
    git_sha = html.escape(str(receipt.get("git_sha", "unknown"))[:12])
    git_branch = html.escape(str(receipt.get("branch", "unknown")))
    hw_mode = html.escape(str((receipt.get("hardware") or {}).get("mode", "offline_serial_no_fpga")))

    metrics_json_js = _embed_json_safe(prepared)
    parula_js = _embed_json_safe(PARULA_COLORSCALE)
    method_labels_js = _embed_json_safe(METHOD_LABELS)

    # Pre-render static failure mode cards for immediate readability + full JSON binding
    failure_cards_html_parts: list[str] = []
    for fm in failure_modes:
        fm_id = html.escape(str(fm.get("id", "failure_mode")))
        fm_region = html.escape(str(fm.get("region", "")))
        fm_field = html.escape(str(fm.get("field", "")))
        fm_cause = html.escape(str(fm.get("physical_root_cause", "")))
        gap = fm.get("measured_gap") or {}
        gap_rows = []
        if isinstance(gap, dict):
            for gk, gv in gap.items():
                if isinstance(gv, float):
                    gv_str = f"{gv:.3f}" if abs(gv) < 10 else f"{gv:.2f}"
                else:
                    gv_str = html.escape(str(gv))
                gap_rows.append(
                    f"<tr><td class='mono'>{html.escape(str(gk))}</td><td class='num mono'>{gv_str}</td></tr>"
                )
        gap_table = (
            "<table class='mini-table'><thead><tr><th>Metric</th><th class='num'>Measured Value</th></tr></thead>"
            f"<tbody>{''.join(gap_rows)}</tbody></table>"
            if gap_rows
            else ""
        )
        failure_cards_html_parts.append(
            f"""
            <article class="failure-card">
              <div class="failure-head">
                <span class="badge badge-warn">DIAGNOSTIC GAP</span>
                <span class="failure-title mono">{fm_id}</span>
                <span class="failure-meta">{fm_region} · {fm_field}</span>
              </div>
              {gap_table}
              <div class="failure-cause">{fm_cause}</div>
            </article>
            """
        )
    failure_cards_html = "\n".join(failure_cards_html_parts) or (
        "<div class='empty-state'>No sim-to-real failure modes recorded in this metrics manifest.</div>"
    )

    page = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Clutter Modulation &amp; KDDC Validation Dashboard</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%2315171A'/%3E%3Ccircle cx='16' cy='16' r='10' fill='none' stroke='%234DA3FF' stroke-width='2.5'/%3E%3Ccircle cx='16' cy='16' r='4' fill='%232EC492'/%3E%3Cline x1='16' y1='16' x2='24' y2='9' stroke='%23ECEEF2' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <script src="{PLOTLY_CDN_URL}"></script>
  <style>
    :root {{
      --bg: #0D0E10;
      --surface: #15171A;
      --surface-alt: #1C1F24;
      --plot-bg: #111316;
      --border: #272B31;
      --border-strong: #363C45;
      --grid: #20242A;
      --ink: #ECEEF2;
      --ink-secondary: #BEC4CE;
      --ink-muted: #8F97A3;
      --s0: #4DA3FF;
      --s1: #F06A50;
      --s2: #2EC492;
      --s3: #E8B339;
      --s4: #B084F5;
      --s5: #969EA9;
      --ok-bg: rgba(46, 196, 146, 0.14);
      --ok-fg: #2EC492;
      --warn-bg: rgba(232, 179, 57, 0.14);
      --warn-fg: #E8B339;
      --err-bg: rgba(240, 106, 80, 0.16);
      --err-fg: #F06A50;
      --sim-bg: rgba(77, 163, 255, 0.14);
      --sim-fg: #4DA3FF;
      --emp-bg: rgba(176, 132, 245, 0.14);
      --emp-fg: #B084F5;
      --shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }}

    html[data-theme="light"] {{
      --bg: #F4F5F7;
      --surface: #FFFFFF;
      --surface-alt: #F0F2F5;
      --plot-bg: #FAFBFD;
      --border: #D9DDE3;
      --border-strong: #BFC6D0;
      --grid: #E6E9EE;
      --ink: #16191D;
      --ink-secondary: #3C434D;
      --ink-muted: #66707D;
      --ok-bg: rgba(21, 128, 94, 0.12);
      --ok-fg: #117A58;
      --warn-bg: rgba(180, 120, 10, 0.12);
      --warn-fg: #9A6400;
      --err-bg: rgba(196, 65, 42, 0.12);
      --err-fg: #B83A24;
      --sim-bg: rgba(27, 102, 194, 0.12);
      --sim-fg: #1659AC;
      --emp-bg: rgba(114, 72, 196, 0.12);
      --emp-fg: #663BB8;
      --shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
    }}

    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: "Inter", system-ui, -apple-system, sans-serif;
      font-size: 14px;
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}
    .mono {{ font-family: "JetBrains Mono", ui-monospace, monospace; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}

    /* Top Bar */
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(13, 14, 16, 0.9);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
    }}
    html[data-theme="light"] .topbar {{
      background: rgba(244, 245, 247, 0.92);
    }}
    .topbar-inner {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 12px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .brand-dot {{
      width: 10px;
      height: 10px;
      flex-shrink: 0;
      border-radius: 50%;
      background: linear-gradient(135deg, var(--s0), var(--s2));
      box-shadow: 0 0 10px rgba(77, 163, 255, 0.55);
    }}
    .brand-title {{
      font-weight: 700;
      font-size: 15px;
      letter-spacing: -0.01em;
    }}
    .brand-sub {{
      color: var(--ink-muted);
      font-size: 12px;
    }}
    .nav-links {{
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .nav-links a {{
      color: var(--ink-secondary);
      text-decoration: none;
      font-size: 12px;
      font-weight: 500;
      padding: 6px 10px;
      border-radius: 6px;
      border: 1px solid transparent;
      transition: background 0.15s, border-color 0.15s, color 0.15s;
    }}
    .nav-links a:hover {{
      color: var(--ink);
      background: var(--surface-alt);
      border-color: var(--border);
    }}
    .btn {{
      background: var(--surface);
      color: var(--ink);
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 500;
      font-family: inherit;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }}
    .btn:hover {{ background: var(--surface-alt); border-color: var(--s0); }}
    .btn.active {{
      background: var(--sim-bg);
      color: var(--sim-fg);
      border-color: var(--sim-fg);
    }}

    /* Layout Container */
    .container {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 24px 24px 56px;
    }}
    .hero {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 24px 28px;
      margin-bottom: 20px;
      box-shadow: var(--shadow);
    }}
    .hero-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }}
    .hero h1 {{
      margin: 0;
      font-size: 26px;
      letter-spacing: -0.02em;
      line-height: 1.2;
    }}
    .hero p {{
      margin: 8px 0 0;
      color: var(--ink-secondary);
      max-width: 82ch;
    }}
    .badge-row {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      align-items: center;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      padding: 3px 8px;
      border-radius: 999px;
      border: 1px solid transparent;
      white-space: nowrap;
    }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); border-color: rgba(46,196,146,0.3); }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); border-color: rgba(232,179,57,0.3); }}
    .badge-err {{ background: var(--err-bg); color: var(--err-fg); border-color: rgba(240,106,80,0.3); }}
    .badge-sim {{ background: var(--sim-bg); color: var(--sim-fg); border-color: rgba(77,163,255,0.3); }}
    .badge-emp {{ background: var(--emp-bg); color: var(--emp-fg); border-color: rgba(176,132,245,0.3); }}

    /* KPI Strip */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-top: 20px;
    }}
    @media (max-width: 1120px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 600px) {{
      .kpi-grid {{ grid-template-columns: 1fr; }}
    }}
    .kpi-card {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .kpi-label {{
      color: var(--ink-muted);
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi-val {{
      font-size: 22px;
      font-weight: 700;
      margin: 6px 0 4px;
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.02em;
    }}
    .kpi-ok .kpi-val {{ color: var(--ok-fg); }}
    .kpi-err .kpi-val {{ color: var(--err-fg); }}
    .kpi-sub {{
      color: var(--ink-secondary);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }}

    /* Sections */
    .section {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px 24px;
      margin-bottom: 20px;
    }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 14px;
      flex-wrap: wrap;
      margin-bottom: 12px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }}
    .section-head h2 {{
      margin: 0;
      font-size: 19px;
      letter-spacing: -0.015em;
    }}
    .section p.lead {{
      margin: 0 0 14px;
      color: var(--ink-secondary);
      max-width: 84ch;
    }}

    /* Controls */
    .control-bar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 14px;
    }}
    .control-group {{
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .control-label {{
      color: var(--ink-muted);
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-right: 4px;
    }}
    select.ctrl-select {{
      background: var(--surface);
      color: var(--ink);
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 12px;
      font-family: inherit;
    }}
    label.toggle-chk {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 12px;
      color: var(--ink-secondary);
      cursor: pointer;
      padding: 3px 6px;
    }}

    /* Plot Cards */
    .plot-grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    .plot-grid-3 {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }}
    @media (max-width: 1080px) {{
      .plot-grid-2, .plot-grid-3 {{ grid-template-columns: 1fr; }}
    }}
    .plot-frame {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      padding: 6px;
    }}
    .plot-box {{
      width: 100%;
      height: 390px;
    }}
    .plot-box-tall {{
      width: 100%;
      height: 460px;
    }}
    .plot-box-short {{
      width: 100%;
      height: 320px;
    }}
    .heatmap-frame {{
      border: 1px solid #272B31;
    }}
    html[data-theme="light"] .heatmap-frame {{
      border: 1px solid var(--border-strong);
    }}

    /* Tables */
    .table-wrap {{
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      margin-top: 14px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }}
    th, td {{
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    thead th {{
      background: var(--surface-alt);
      color: var(--ink-muted);
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      white-space: nowrap;
    }}
    tbody tr:hover {{
      background: rgba(77, 163, 255, 0.05);
    }}
    tbody tr:last-child td {{ border-bottom: none; }}

    .mini-table {{
      margin: 10px 0;
      font-size: 12px;
      border: 1px solid var(--border);
      border-radius: 6px;
      overflow: hidden;
    }}
    .mini-table th, .mini-table td {{ padding: 5px 8px; }}

    /* Failure Mode Cards */
    .failure-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      margin-top: 14px;
    }}
    @media (max-width: 960px) {{
      .failure-grid {{ grid-template-columns: 1fr; }}
    }}
    .failure-card {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-left: 3px solid var(--warn-fg);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .failure-head {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 6px;
    }}
    .failure-title {{
      font-weight: 600;
      font-size: 12.5px;
      color: var(--ink);
    }}
    .failure-meta {{
      color: var(--ink-muted);
      font-size: 11.5px;
      margin-left: auto;
    }}
    .failure-cause {{
      color: var(--ink-secondary);
      font-size: 12.5px;
      line-height: 1.5;
      margin-top: 8px;
    }}

    /* Footer Receipt */
    .receipt-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    @media (max-width: 900px) {{
      .receipt-grid {{ grid-template-columns: 1fr; }}
    }}
    .receipt-box {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      font-size: 12px;
    }}
    .receipt-box h4 {{
      margin: 0 0 6px;
      color: var(--ink-muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .receipt-line {{
      margin: 3px 0;
      word-break: break-word;
      color: var(--ink-secondary);
    }}
    .empty-state {{
      padding: 18px;
      color: var(--ink-muted);
      background: var(--surface-alt);
      border: 1px dashed var(--border-strong);
      border-radius: 8px;
      font-size: 13px;
    }}
    .spacer-top {{ margin-top: 16px; }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span class="brand-dot"></span>
        <div>
          <div class="brand-title">Clutter Modulation &amp; KDDC Validation</div>
          <div class="brand-sub mono">{kddc_site} · {kddc_ts} · {git_branch}@{git_sha} · {hw_mode}</div>
        </div>
      </div>
      <nav class="nav-links">
        <a href="#sec-rdm">RDM Spot Checks</a>
        <a href="#sec-ppi">KDDC PPI Map</a>
        <a href="#sec-moments">Moments</a>
        <a href="#sec-sweeps">Sweeps &amp; Pareto</a>
        <a href="#sec-audit">Falsification</a>
        <a href="#sec-receipt">Receipt</a>
        <a href="./showcase.html">Showcase &rarr;</a>
        <a href="./index.html">Report &rarr;</a>
        <button id="themeToggle" class="btn" type="button">Light Theme</button>
      </nav>
    </div>
  </header>

  <main class="container">
    <!-- Executive Header -->
    <section class="hero">
      <div class="hero-top">
        <div>
          <h1>Coherent Clutter Modulation &amp; Classical Filter Study</h1>
        </div>
        <div class="badge-row">
          <span class="badge badge-emp">Empirical/Measured: KDDC + USGS</span>
          <span class="badge badge-sim">Physics Simulation</span>
          <span class="badge {'badge-ok' if kpi['overall_pass'] else 'badge-err'}">Physics Gate: {gate_label}</span>
        </div>
      </div>
      <p>
        This dashboard validates coherent S-band ground and wind-turbine clutter physics against real Dodge City radar data.
        It compares binomial cancellers, elliptic infinite-impulse-response filters, Legendre regression, and spectral Gaussian adaptive processing.
        Every headline figure, distribution table, and interactive chart reads directly from the frozen study metrics file.
      </p>
      <div class="kpi-grid">
        <div class="kpi-card {gate_cls}">
          <div class="kpi-label">Falsification Physics Gate</div>
          <div class="kpi-val">{gate_label}</div>
          <div class="kpi-sub"><span data-metric="falsification_audit.n_passed">{kpi['n_passed']}</span>/{kpi['n_total']} pass · <span data-metric="falsification_audit.n_diagnostic">{kpi['n_diag']}</span> diagnostic · <span data-metric="falsification_audit.n_failed">{kpi['n_failed']}</span> fail</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">GMAP vs MTI-3 Zero-Vel Adv.</div>
          <div class="kpi-val" data-metric="headline_kpis.gmap_zero_vel_advantage_db">{html.escape(zero_adv_str)}</div>
          <div class="kpi-sub">GMAP <span data-metric="headline_kpis.gmap_zero_vel_bias_db">{html.escape(_fmt(kpi['gmap_zero_bias_db'], 1, 'dB'))}</span> vs MTI-3 <span data-metric="headline_kpis.mti3_zero_vel_bias_db">{html.escape(_fmt(kpi['mti3_zero_bias_db'], 1, 'dB'))}</span></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">GMAP Turbine CA Collapse</div>
          <div class="kpi-val" data-metric="headline_kpis.gmap_turbine_ca_collapse_db">{html.escape(ca_col_str)}</div>
          <div class="kpi-sub">Yaw 0° <span data-metric="headline_kpis.gmap_turbine_ca_yaw0_db">{html.escape(_fmt(kpi['ca_yaw0_db'], 1, 'dB'))}</span> → 90° <span data-metric="headline_kpis.gmap_turbine_ca_yaw90_db">{html.escape(_fmt(kpi['ca_yaw90_db'], 1, 'dB'))}</span></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">KDDC WF vs Supercell SW Gap</div>
          <div class="kpi-val" data-metric="headline_kpis.kddc_wf_supercell_sw_gap_ms">{html.escape(sw_sep_str)}</div>
          <div class="kpi-sub">KDDC WF <span data-metric="falsification_audit.kddc_comparison.real_moments.All_WF_Combined.spectrum_width_ms.median">{html.escape(_fmt(kpi['real_wf_sw'], 2))}</span> vs Supercell <span data-metric="falsification_audit.kddc_comparison.real_moments.Central_Tornadic_Supercell.spectrum_width_ms.median">{html.escape(_fmt(kpi['real_sc_sw'], 2))}</span> · Sim {html.escape(_fmt(kpi['sim_sw_gap'], 2, signed=True))}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">GMAP Serial Latency &amp; Cost</div>
          <div class="kpi-val" data-metric="serial_benchmarks.methods.gmap_spectral.us_per_gate">{html.escape(gmap_lat_str)}</div>
          <div class="kpi-sub">{html.escape(_fmt_flops(kpi['gmap_flops']))} · <span data-metric="serial_benchmarks.methods.gmap_spectral.peak_mem_kb">{html.escape(_fmt(kpi['gmap_mem_kb'], 1, 'KB'))}</span> peak</div>
        </div>
      </div>
    </section>

    <!-- Section 1: Interactive RDM Spot Checks -->
    <section id="sec-rdm" class="section">
      <div class="section-head">
        <h2>Section 1 — Interactive Range-Doppler Spot Checks</h2>
        <div class="badge-row">
          <span class="badge badge-sim">Physics Simulation</span>
        </div>
      </div>
      <p class="lead">
        Inspect synthetic baseband signatures across stationary ground clutter, rotating turbine blades, and embedded zero-velocity weather.
        Range increases upward on every Range-Doppler map, and the Parula color scale anchors below the noise floor.
      </p>
      <div class="control-bar">
        <div class="control-group" id="rdmTabs">
          <span class="control-label">Scenario</span>
          <button class="btn active" data-rdm-tab="nominal_ground_weather" type="button">Nominal Ground + Weather</button>
          <button class="btn" data-rdm-tab="turbine_blade_flash" type="button">Turbine Blade-Flash &amp; STFT</button>
          <button class="btn" data-rdm-tab="zero_vel_embedded_weather" type="button">Zero-Vel Embedded Weather</button>
          <button class="btn" data-rdm-tab="kddc_wf1_synthetic_rdm" type="button">KDDC WF1 Synthetic</button>
          <button class="btn" data-rdm-tab="window_leakage" type="button">Window Leakage PSD</button>
        </div>
        <div class="control-group" id="rdmFilterWrap">
          <span class="control-label">Filter</span>
          <select id="rdmFilterSelect" class="ctrl-select"></select>
        </div>
      </div>
      <div id="rdmViewport"></div>
      <div id="rdmMetricsWrap"></div>
    </section>

    <!-- Section 2: Real Empirical KDDC vs Synthetic PPI Map -->
    <section id="sec-ppi" class="section">
      <div class="section-head">
        <h2>Section 2 — Empirical KDDC vs. Synthetic Clutter-Modulated PPI</h2>
        <div class="badge-row">
          <span class="badge badge-emp">Empirical/Measured</span>
          <span class="badge badge-sim">Physics Simulation</span>
        </div>
      </div>
      <p class="lead">
        Compare real Dodge City Level-II observations against the coherent turbine-modulated synthetic scan over verified turbine coordinates.
        Switch between reflectivity, Doppler velocity, and spectrum width, or toggle between geographic basemaps and local Cartesian coordinates.
      </p>
      <p class="lead" style="font-size:12.5px;color:var(--ink-muted);">
        Synthetic wind-farm gates use a sixty-four-pulse dwell and a Probert-Jones four-thirds-Earth beam-height radar cross-section model.
        Supercell gates serve strictly as an empirical-seeded reference rather than an independent forward prediction.
      </p>
      <div class="control-bar">
        <div class="control-group" id="ppiFieldButtons">
          <span class="control-label">Field</span>
          <button class="btn active" data-ppi-field="z_dbz" type="button">Reflectivity Z (dBZ)</button>
          <button class="btn" data-ppi-field="vel_ms" type="button">Doppler Velocity (m/s)</button>
          <button class="btn" data-ppi-field="sw_ms" type="button">Spectrum Width σ_v (m/s)</button>
        </div>
        <div class="control-group" id="ppiMapButtons">
          <span class="control-label">Basemap</span>
          <button class="btn active" data-map-style="dark" type="button">Dark Map</button>
          <button class="btn" data-map-style="light" type="button">Light Map</button>
          <button class="btn" data-map-style="osm" type="button">OSM</button>
          <button class="btn" data-map-style="satellite" type="button">Satellite</button>
          <button class="btn" data-map-style="enu" type="button">Local ENU (km)</button>
        </div>
        <div class="control-group">
          <label class="toggle-chk"><input type="checkbox" id="chkTurbines" checked /> USGS Turbines</label>
          <label class="toggle-chk"><input type="checkbox" id="chkRois" checked /> ROI Outlines</label>
          <button id="btnResetZoom" class="btn" type="button">Reset Zoom</button>
        </div>
      </div>
      <div class="plot-grid-2">
        <div class="plot-frame heatmap-frame">
          <div id="ppiEmpiricalPlot" class="plot-box-tall"></div>
        </div>
        <div class="plot-frame heatmap-frame">
          <div id="ppiSyntheticPlot" class="plot-box-tall"></div>
        </div>
      </div>
      <div class="spacer-top">
        <div class="plot-grid-2">
          <div class="plot-frame">
            <div id="postGmapBarZ" class="plot-box-short"></div>
          </div>
          <div class="plot-frame">
            <div id="postGmapBarSW" class="plot-box-short"></div>
          </div>
        </div>
        <div id="postGmapTableWrap" class="table-wrap"></div>
        <h3 style="margin: 22px 0 6px; font-size: 16px;">Four-Thirds-Earth, USGS 3DEP Terrain &amp; Spatial Background Ablation</h3>
        <p class="lead" style="margin-bottom: 8px;">
          This four-stage ablation tracks reflectivity and spectrum-width alignment from the legacy surrogate through terrain-weighted beam geometry and zero-leakage spatial boundary weather interpolation.
        </p>
        <div id="rcsAblationWrap" class="table-wrap"></div>
      </div>
    </section>

    <!-- Section 3: Statistical Moment Diagnostics -->
    <section id="sec-moments" class="section">
      <div class="section-head">
        <h2>Section 3 — Synthetic vs. KDDC Statistical Moment Diagnostics</h2>
        <div class="badge-row">
          <span class="badge badge-emp">Empirical/Measured</span>
          <span class="badge badge-sim">Physics Simulation</span>
        </div>
      </div>
      <p class="lead">
        Select any wind-farm region or the central supercell to compare overlaid empirical and synthetic moment distributions.
        The table beneath reports medians, Wasserstein distances, and two-sample Kolmogorov-Smirnov statistics across every monitored region.
      </p>
      <div class="control-bar">
        <div class="control-group">
          <span class="control-label">Region of Interest</span>
          <select id="roiSelect" class="ctrl-select"></select>
        </div>
      </div>
      <div class="plot-grid-3">
        <div class="plot-frame"><div id="histZ" class="plot-box-short"></div></div>
        <div class="plot-frame"><div id="histV" class="plot-box-short"></div></div>
        <div class="plot-frame"><div id="histSW" class="plot-box-short"></div></div>
      </div>
      <div id="momentsTableWrap" class="table-wrap"></div>
    </section>

    <!-- Section 4: Parametric Sweeps & Serial Compute Pareto -->
    <section id="sec-sweeps" class="section">
      <div class="section-head">
        <h2>Section 4 — Classical Filter Sweeps &amp; Serial Compute Pareto</h2>
        <div class="badge-row">
          <span class="badge badge-sim">Physics Simulation</span>
          <span class="badge badge-ok">Serial CPU Benchmark</span>
        </div>
      </div>
      <p class="lead">
        Four parametric sweeps quantify clutter rejection, spectral-width sensitivity, low-velocity weather bias, and rotating-blade yaw collapse.
        The compute Pareto panel plots serial runtime per range gate alongside clutter attenuation and estimated operation counts.
      </p>
      <div class="control-bar">
        <div class="control-group">
          <span class="control-label">CSR Metric</span>
          <button class="btn active" data-csr-metric="clutter_attenuation_db" type="button">Clutter Attenuation (dB)</button>
          <button class="btn" data-csr-metric="improvement_factor_db" type="button">Improvement Factor (dB)</button>
        </div>
      </div>
      <div class="plot-grid-2">
        <div class="plot-frame"><div id="sweepCsrPlot" class="plot-box"></div></div>
        <div class="plot-frame"><div id="sweepSigmaPlot" class="plot-box"></div></div>
        <div class="plot-frame"><div id="sweepVelPlot" class="plot-box"></div></div>
        <div class="plot-frame"><div id="sweepYawPlot" class="plot-box"></div></div>
      </div>
      <div class="spacer-top plot-grid-2">
        <div class="plot-frame"><div id="paretoPlot" class="plot-box-short"></div></div>
        <div class="table-wrap" style="margin-top:0;" id="benchTableWrap"></div>
      </div>
      <div class="spacer-top">
        <div class="section-head" style="margin-bottom: 6px;">
          <h3 style="margin: 0; font-size: 16px;">ZUBoard 1CG Stage 2 Q1.15 Coherent I/Q Replay</h3>
          <div id="zuboardBadgeRow" class="badge-row"></div>
        </div>
        <p class="lead" style="margin-bottom: 8px;">
          A read-only network probe checks whether the hardware bench is idle and running the radar bitstream before streaming packed fixed-point samples.
        </p>
        <div id="zuboardReplayWrap" class="table-wrap"></div>
      </div>
    </section>

    <!-- Section 5: Independent Falsification Scorecard & Honest Failure Modes -->
    <section id="sec-audit" class="section">
      <div class="section-head">
        <h2>Section 5 — Independent Falsification Scorecard &amp; Failure Modes</h2>
        <div class="badge-row">
          <span class="badge {'badge-ok' if kpi['overall_pass'] else 'badge-err'}">Physics Gate: {gate_label}</span>
          <span class="badge badge-warn">{kpi['n_diag']} Diagnostic Divergences</span>
        </div>
      </div>
      <p class="lead">
        An independent first-principles oracle checks physical laws separately from the simulation code.
        Hard physics invariants must pass, while real-world distribution gaps appear openly as diagnostic divergences below.
      </p>
      <div class="control-bar">
        <div class="control-group" id="auditFilterBtns">
          <span class="control-label">Status Filter</span>
          <button class="btn active" data-audit-filter="ALL" type="button">All Checks ({kpi['n_total']})</button>
          <button class="btn" data-audit-filter="PASS" type="button">PASS ({kpi['n_passed']})</button>
          <button class="btn" data-audit-filter="DIAGNOSTIC_DIVERGENCE" type="button">DIAGNOSTIC ({kpi['n_diag']})</button>
          <button class="btn" data-audit-filter="FAIL" type="button">FAIL ({kpi['n_failed']})</button>
        </div>
      </div>
      <div id="auditTableWrap" class="table-wrap"></div>

      <h3 style="margin: 22px 0 6px; font-size: 16px;">Honest Sim-to-Real Failure Modes</h3>
      <p class="lead" style="margin-bottom: 8px;">
        These cards report every measured discrepancy between the coherent forward simulator and the Dodge City radar archive.
      </p>
      <div class="failure-grid">
        {failure_cards_html}
      </div>
    </section>

    <!-- Footer: Reproducibility Receipt -->
    <footer id="sec-receipt" class="section">
      <div class="section-head">
        <h2>Reproducibility Receipt</h2>
        <div class="badge-row">
          <span class="badge badge-ok">Offline Serial Run</span>
        </div>
      </div>
      <p class="lead">
        All results in this file trace back to the single run metadata block embedded below.
      </p>
      <div id="receiptGrid" class="receipt-grid"></div>
    </footer>
  </main>

  <script>
  (() => {{
    const METRICS = {metrics_json_js};
    const PARULA = {parula_js};
    const METHOD_LABELS = {method_labels_js};
    const SERIES = ["#4DA3FF", "#F06A50", "#2EC492", "#E8B339", "#B084F5", "#969EA9"];
    const METHOD_ORDER = ["mti_2pulse", "mti_3pulse", "elliptic_iir", "legendre_reg", "gmap_spectral"];
    const PLOT_CFG = {{ responsive: true, displaylogo: false, scrollZoom: true }};

    // Diverging colorblind-safe Cobalt -> Neutral -> Terracotta for signed Doppler velocity
    const VEL_DIVERGING = [
      [0.0, "#2166AC"],
      [0.25, "#4DA3FF"],
      [0.5, "#1E2228"],
      [0.75, "#F06A50"],
      [1.0, "#B2182B"]
    ];
    const VEL_DIVERGING_LIGHT = [
      [0.0, "#1D4E89"],
      [0.25, "#4DA3FF"],
      [0.5, "#EBEEF2"],
      [0.75, "#F06A50"],
      [1.0, "#A61C2C"]
    ];

    const state = {{
      theme: "dark",
      rdmTab: "nominal_ground_weather",
      rdmFilter: "gmap_spectral",
      ppiField: "z_dbz",
      mapStyle: "dark",
      showTurbines: true,
      showRois: true,
      csrMetric: "clutter_attenuation_db",
      auditFilter: "ALL",
      roi: "All_WF_Combined",
      mapBounds: null,
      enuBounds: null,
      mapRevision: "kddc-v1"
    }};

    function isFiniteNum(v) {{
      return typeof v === "number" && Number.isFinite(v);
    }}

    function fmt(v, dec = 2, suffix = "") {{
      if (!isFiniteNum(v)) return "—";
      return v.toFixed(dec) + (suffix ? " " + suffix : "");
    }}

    function fmtSigned(v, dec = 2, suffix = "") {{
      if (!isFiniteNum(v)) return "—";
      const sign = v > 0 ? "+" : "";
      return sign + v.toFixed(dec) + (suffix ? " " + suffix : "");
    }}

    function esc(s) {{
      return String(s === null ? "" : s)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }}

    function themeTokens() {{
      if (state.theme === "light") {{
        return {{
          paper: "#FFFFFF",
          plot: "#FAFBFD",
          grid: "#E6E9EE",
          line: "#BFC6D0",
          ink: "#16191D",
          muted: "#66707D",
          velScale: VEL_DIVERGING_LIGHT
        }};
      }}
      return {{
        paper: "#15171A",
        plot: "#111316",
        grid: "#20242A",
        line: "#363C45",
        ink: "#ECEEF2",
        muted: "#8F97A3",
        velScale: VEL_DIVERGING
      }};
    }}

    function baseLayout(overrides = {{}}) {{
      const t = themeTokens();
      return Object.assign({{
        paper_bgcolor: t.paper,
        plot_bgcolor: t.plot,
        font: {{ color: t.ink, family: "Inter, system-ui, sans-serif", size: 12 }},
        colorway: SERIES,
        margin: {{ l: 58, r: 22, t: 40, b: 48 }},
        xaxis: {{
          gridcolor: t.grid,
          zerolinecolor: t.line,
          linecolor: t.line,
          tickfont: {{ color: t.muted }}
        }},
        yaxis: {{
          gridcolor: t.grid,
          zerolinecolor: t.line,
          linecolor: t.line,
          tickfont: {{ color: t.muted }}
        }},
        hoverlabel: {{
          bgcolor: t.paper,
          bordercolor: t.line,
          font: {{ color: t.ink, size: 11 }}
        }},
        legend: {{
          bgcolor: "rgba(0,0,0,0)",
          font: {{ color: t.ink, size: 11 }}
        }}
      }}, overrides);
    }}

    function quantile(arr, q) {{
      const vals = arr.filter(isFiniteNum).sort((a, b) => a - b);
      if (vals.length === 0) return null;
      const pos = q * (vals.length - 1);
      const lo = Math.floor(pos);
      const hi = Math.ceil(pos);
      if (lo === hi) return vals[lo];
      return vals[lo] * (1 - (pos - lo)) + vals[hi] * (pos - lo);
    }}

    function flatten2d(mat) {{
      const out = [];
      if (!Array.isArray(mat)) return out;
      for (const row of mat) {{
        if (Array.isArray(row)) {{
          for (const v of row) {{
            if (isFiniteNum(v)) out.push(v);
          }}
        }}
      }}
      return out;
    }}

    function dopplerKhz(velMs) {{
      const lam = isFiniteNum(METRICS.radar_config && METRICS.radar_config.wavelength_m)
        ? METRICS.radar_config.wavelength_m
        : 0.107;
      return (-2.0 * velMs / lam) / 1000.0;
    }}

    function activePlotlyIds() {{
      return Array.from(document.querySelectorAll(".js-plotly-plot")).map((el) => el.id).filter(Boolean);
    }}

    // ------------------------------------------------------------------
    // Section 1: Interactive RDM Spot Checks
    // ------------------------------------------------------------------
    function populateRdmFilterOptions() {{
      const rdms = METRICS.spot_check_rdms || {{}};
      const sel = document.getElementById("rdmFilterSelect");
      const wrap = document.getElementById("rdmFilterWrap");
      const entry = rdms[state.rdmTab];
      if (!entry || !entry.filtered_db || state.rdmTab === "kddc_wf1_synthetic_rdm" || state.rdmTab === "window_leakage") {{
        wrap.style.display = "none";
        return;
      }}
      wrap.style.display = "flex";
      const keys = Object.keys(entry.filtered_db);
      if (!keys.includes(state.rdmFilter)) {{
        state.rdmFilter = keys.includes("gmap_spectral") ? "gmap_spectral" : keys[0];
      }}
      sel.innerHTML = keys
        .map((k) => `<option value="${{esc(k)}}"${{k === state.rdmFilter ? " selected" : ""}}>${{esc(METHOD_LABELS[k] || k)}}</option>`)
        .join("");
    }}

    function makeRdmHeatmapTrace(zMat, xAxis, yAxis, zmin, zmax, cbTitle, dopplerKhzAxis) {{
      const lam = isFiniteNum(METRICS.radar_config && METRICS.radar_config.wavelength_m)
        ? METRICS.radar_config.wavelength_m
        : 0.107;
      const custom = (Array.isArray(dopplerKhzAxis) && dopplerKhzAxis.length === xAxis.length)
        ? dopplerKhzAxis
        : xAxis.map((v) => (-2.0 * v / lam / 1000.0));
      const hoverCustom = zMat.map(() => custom);
      return {{
        type: "heatmap",
        z: zMat,
        x: xAxis,
        y: yAxis,
        customdata: hoverCustom,
        colorscale: PARULA,
        zmin: zmin,
        zmax: zmax,
        colorbar: {{
          title: {{ text: cbTitle, side: "right", font: {{ color: themeTokens().muted, size: 11 }} }},
          tickfont: {{ color: themeTokens().muted, size: 10 }},
          thickness: 14,
          len: 0.92
        }},
        hovertemplate: "Vel: %{{x:.2f}} m/s (%{{customdata:.2f}} kHz)<br>Range: %{{y:.2f}} km<br>Power: %{{z:.2f}} dB<extra></extra>"
      }};
    }}

    function renderRdmMetricsTable(metricsObj) {{
      const wrap = document.getElementById("rdmMetricsWrap");
      if (!metricsObj || typeof metricsObj !== "object" || Object.keys(metricsObj).length === 0) {{
        wrap.innerHTML = "";
        return;
      }}
      const keys = Object.keys(metricsObj);
      const isNested = keys.some((k) => metricsObj[k] && typeof metricsObj[k] === "object");
      if (!isNested) {{
        const rows = keys.map((k) => `<tr><td class="mono">${{esc(k)}}</td><td class="num mono">${{esc(isFiniteNum(metricsObj[k]) ? metricsObj[k].toFixed(2) : metricsObj[k])}}</td></tr>`).join("");
        wrap.innerHTML = `<div class="table-wrap"><table><thead><tr><th>Metric</th><th class="num">Value</th></tr></thead><tbody>${{rows}}</tbody></table></div>`;
        return;
      }}
      const cols = new Set();
      for (const mk of keys) {{
        const obj = metricsObj[mk] || {{}};
        Object.keys(obj).forEach((ck) => {{
          if (isFiniteNum(obj[ck]) || typeof obj[ck] === "string") cols.add(ck);
        }});
      }}
      const colList = Array.from(cols).slice(0, 8);
      const head = `<th>Method</th>` + colList.map((c) => `<th class="num">${{esc(c)}}</th>`).join("");
      const body = keys.map((mk) => {{
        const obj = metricsObj[mk] || {{}};
        const cells = colList.map((c) => `<td class="num mono">${{esc(isFiniteNum(obj[c]) ? obj[c].toFixed(2) : (obj[c] === null ? "—" : obj[c]))}}</td>`).join("");
        return `<tr><td><strong>${{esc(METHOD_LABELS[mk] || mk)}}</strong></td>${{cells}}</tr>`;
      }}).join("");
      wrap.innerHTML = `<div class="table-wrap"><table><thead><tr>${{head}}</tr></thead><tbody>${{body}}</tbody></table></div>`;
    }}

    function renderRdmSection() {{
      populateRdmFilterOptions();
      const viewport = document.getElementById("rdmViewport");
      const rdms = METRICS.spot_check_rdms || {{}};
      const t = themeTokens();

      if (state.rdmTab === "window_leakage") {{
        const ws = (METRICS.sweeps && METRICS.sweeps.window_leakage_sweep) || [];
        viewport.innerHTML = `<div class="plot-frame"><div id="windowLeakPlot" class="plot-box"></div></div>`;
        const traces = ws.map((w, idx) => ({{
          type: "scatter",
          mode: "lines",
          name: `${{w.window}} (rel floor ${{fmt(w.rel_floor_db, 1, "dB")}})`,
          x: w.vel_axis_ms || [],
          y: w.psd_db || [],
          line: {{ color: SERIES[idx % SERIES.length], width: 2 }},
          hovertemplate: "Window: " + w.window + "<br>Vel: %{{x:.2f}} m/s<br>PSD: %{{y:.2f}} dB<extra></extra>"
        }}));
        Plotly.react("windowLeakPlot", traces, baseLayout({{
          title: {{ text: "Zero-Doppler Window Leakage PSD (50 dB CSR Stationary Clutter)", font: {{ size: 14 }} }},
          xaxis: Object.assign(baseLayout().xaxis, {{ title: "Doppler Velocity (m/s)" }}),
          yaxis: Object.assign(baseLayout().yaxis, {{ title: "Power Spectral Density (dB)" }}),
          legend: {{ orientation: "h", y: -0.22, x: 0, font: {{ color: t.ink, size: 11 }} }},
          margin: {{ l: 62, r: 24, t: 44, b: 84 }}
        }}), PLOT_CFG);
        const rows = ws.map((w) => `
          <tr>
            <td class="mono"><strong>${{esc(w.window)}}</strong></td>
            <td class="num mono">${{fmt(w.csr_db, 1, "dB")}}</td>
            <td class="num mono">${{fmt(w.peak_db, 2, "dB")}}</td>
            <td class="num mono">${{fmt(w.far_floor_db, 2, "dB")}}</td>
            <td class="num mono">${{fmt(w.rel_floor_db, 2, "dB")}}</td>
          </tr>
        `).join("");
        document.getElementById("rdmMetricsWrap").innerHTML = `
          <div class="table-wrap"><table>
            <thead><tr><th>Window</th><th class="num">CSR</th><th class="num">Peak PSD</th><th class="num">Far Floor</th><th class="num">Relative Floor</th></tr></thead>
            <tbody>${{rows}}</tbody>
          </table></div>`;
        return;
      }}

      const entry = rdms[state.rdmTab];
      if (!entry) {{
        viewport.innerHTML = `<div class="empty-state">Selected RDM scenario is not present in metrics.json.</div>`;
        document.getElementById("rdmMetricsWrap").innerHTML = "";
        return;
      }}

      const rAxis = entry.range_km || [];
      const vAxis = entry.vel_axis_ms || [];
      const unf = entry.unfiltered_db || entry.rdm_db || [];
      const zVals = flatten2d(unf);
      const nf = isFiniteNum(entry.noise_floor_db) ? entry.noise_floor_db : (quantile(zVals, 0.2) || 0);
      const zmin = isFiniteNum(entry.display_zmin) ? entry.display_zmin : (nf - 3.5);
      const zmax = isFiniteNum(entry.display_zmax) ? entry.display_zmax : (quantile(zVals, 0.998) || (zmin + 40));

      const rdmLayout = (title) => baseLayout({{
        title: {{ text: title, font: {{ size: 13 }} }},
        xaxis: Object.assign(baseLayout().xaxis, {{ title: "Doppler Velocity (m/s)" }}),
        yaxis: Object.assign(baseLayout().yaxis, {{ title: "Range (km)", autorange: true }}),
        margin: {{ l: 60, r: 64, t: 42, b: 48 }}
      }});

      if (state.rdmTab === "kddc_wf1_synthetic_rdm") {{
        viewport.innerHTML = `<div class="plot-frame heatmap-frame"><div id="rdmSingle" class="plot-box-tall"></div></div>`;
        Plotly.react("rdmSingle", [makeRdmHeatmapTrace(unf, vAxis, rAxis, zmin, zmax, "Power (dB)", entry.doppler_khz)],
          rdmLayout(`${{entry.title || "KDDC WF1 Synthetic RDM"}} (floor ${{fmt(nf, 1, "dB")}})`), PLOT_CFG);
        renderRdmMetricsTable(entry.metrics);
        return;
      }}

      const filtMat = (entry.filtered_db && entry.filtered_db[state.rdmFilter]) || unf;
      const filtLabel = METHOD_LABELS[state.rdmFilter] || state.rdmFilter;
      const hasSpec = entry.spectrogram && Array.isArray(entry.spectrogram.stft_db);

      if (hasSpec) {{
        viewport.innerHTML = `
          <div class="plot-grid-3">
            <div class="plot-frame heatmap-frame"><div id="rdmBefore" class="plot-box"></div></div>
            <div class="plot-frame heatmap-frame"><div id="rdmAfter" class="plot-box"></div></div>
            <div class="plot-frame heatmap-frame"><div id="rdmStft" class="plot-box"></div></div>
          </div>`;
        Plotly.react("rdmBefore", [makeRdmHeatmapTrace(unf, vAxis, rAxis, zmin, zmax, "Power (dB)", entry.doppler_khz)],
          rdmLayout(`Unfiltered — ${{entry.title || state.rdmTab}}`), PLOT_CFG);
        Plotly.react("rdmAfter", [makeRdmHeatmapTrace(filtMat, vAxis, rAxis, zmin, zmax, "Power (dB)", entry.doppler_khz)],
          rdmLayout(`After ${{filtLabel}}`), PLOT_CFG);
        const sp = entry.spectrogram;
        const sVals = flatten2d(sp.stft_db);
        const sNf = isFiniteNum(sp.noise_floor_db) ? sp.noise_floor_db : (quantile(sVals, 0.2) || 0);
        const sMin = isFiniteNum(sp.display_zmin) ? sp.display_zmin : (sNf - 3.5);
        const sMax = isFiniteNum(sp.display_zmax) ? sp.display_zmax : (quantile(sVals, 0.998) || (sMin + 35));
        const flashTag = isFiniteNum(sp.flash_freq_hz) ? ` (flash ${{sp.flash_freq_hz.toFixed(2)}} Hz)` : "";
        Plotly.react("rdmStft", [{{
          type: "heatmap",
          z: sp.stft_db,
          x: sp.time_s || [],
          y: sp.vel_axis_ms || [],
          colorscale: PARULA,
          zmin: sMin,
          zmax: sMax,
          colorbar: {{
            title: {{ text: "STFT (dB)", side: "right", font: {{ color: t.muted, size: 11 }} }},
            tickfont: {{ color: t.muted, size: 10 }},
            thickness: 14,
            len: 0.92
          }},
          hovertemplate: "Time: %{{x:.3f}} s<br>Vel: %{{y:.2f}} m/s<br>Power: %{{z:.2f}} dB<extra></extra>"
        }}], baseLayout({{
          title: {{ text: `Slow-Time STFT Blade-Flash${{flashTag}}`, font: {{ size: 13 }} }},
          xaxis: Object.assign(baseLayout().xaxis, {{ title: "Time (s)" }}),
          yaxis: Object.assign(baseLayout().yaxis, {{ title: "Doppler Velocity (m/s)", autorange: true }}),
          margin: {{ l: 60, r: 64, t: 42, b: 48 }}
        }}), PLOT_CFG);
      }} else {{
        viewport.innerHTML = `
          <div class="plot-grid-2">
            <div class="plot-frame heatmap-frame"><div id="rdmBefore" class="plot-box"></div></div>
            <div class="plot-frame heatmap-frame"><div id="rdmAfter" class="plot-box"></div></div>
          </div>`;
        Plotly.react("rdmBefore", [makeRdmHeatmapTrace(unf, vAxis, rAxis, zmin, zmax, "Power (dB)", entry.doppler_khz)],
          rdmLayout(`Unfiltered — ${{entry.title || state.rdmTab}}`), PLOT_CFG);
        Plotly.react("rdmAfter", [makeRdmHeatmapTrace(filtMat, vAxis, rAxis, zmin, zmax, "Power (dB)", entry.doppler_khz)],
          rdmLayout(`After ${{filtLabel}}`), PLOT_CFG);
      }}
      renderRdmMetricsTable(entry.metrics);
    }}

    // ------------------------------------------------------------------
    // Section 2: Interactive KDDC PPI Geospatial Map (scattermap + ENU)
    // ------------------------------------------------------------------
    function computePpiBounds() {{
      const kddc = METRICS.kddc_ppi_comparison || {{}};
      const rois = kddc.rois || {{}};
      const turbs = kddc.turbines_roi || [];
      let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;
      let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
      let found = false;

      const addLatLon = (la, lo) => {{
        if (isFiniteNum(la) && isFiniteNum(lo)) {{
          minLat = Math.min(minLat, la);
          maxLat = Math.max(maxLat, la);
          minLon = Math.min(minLon, lo);
          maxLon = Math.max(maxLon, lo);
          found = true;
        }}
      }};
      const addXY = (x, y) => {{
        if (isFiniteNum(x) && isFiniteNum(y)) {{
          minX = Math.min(minX, x);
          maxX = Math.max(maxX, x);
          minY = Math.min(minY, y);
          maxY = Math.max(maxY, y);
        }}
      }};

      Object.values(rois).forEach((r) => {{
        if (Array.isArray(r.lat_bounds)) r.lat_bounds.forEach((la) => addLatLon(la, (r.lon_bounds || [])[0]));
        if (isFiniteNum(r.lat_min)) {{ addLatLon(r.lat_min, r.lon_min); addLatLon(r.lat_max, r.lon_max); }}
        if (isFiniteNum(r.x_min_km)) {{ addXY(r.x_min_km, r.y_min_km); addXY(r.x_max_km, r.y_max_km); }}
        if (Array.isArray(r.x_km_bounds)) {{ addXY(r.x_km_bounds[0], (r.y_km_bounds || [0,0])[0]); addXY(r.x_km_bounds[1], (r.y_km_bounds || [0,0])[1]); }}
      }});
      turbs.forEach((tb) => {{
        addLatLon(tb.lat, tb.lon);
        addXY(tb.x_km, tb.y_km);
      }});

      if (!found) {{
        const rLat = isFiniteNum(kddc.radar_lat) ? kddc.radar_lat : 37.7608;
        const rLon = isFiniteNum(kddc.radar_lon) ? kddc.radar_lon : -99.9689;
        minLat = rLat - 0.35; maxLat = rLat + 0.35;
        minLon = rLon - 0.55; maxLon = rLon + 0.55;
        minX = -48; maxX = 52; minY = -36; maxY = 26;
      }}
      const cLat = 0.5 * (minLat + maxLat);
      const cLon = 0.5 * (minLon + maxLon);
      const span = Math.max(maxLat - minLat, (maxLon - minLon) * 0.78, 0.2);
      const zoom = Math.max(6.5, Math.min(11.0, Math.log2(360 / (span * 2.2))));
      state.mapBounds = {{ center: {{ lat: cLat, lon: cLon }}, zoom: zoom }};
      state.enuBounds = {{
        x: [minX - 6, maxX + 6],
        y: [minY - 6, maxY + 6]
      }};
    }}

    function resolveMapStyleSpec(styleKey) {{
      if (styleKey === "light") return {{ style: "carto-positron", layers: [] }};
      if (styleKey === "osm") return {{ style: "open-street-map", layers: [] }};
      if (styleKey === "satellite") {{
        return {{
          style: "white-bg",
          layers: [{{
            below: "traces",
            sourcetype: "raster",
            source: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}"]
          }}]
        }};
      }}
      return {{ style: "carto-darkmatter", layers: [] }};
    }}

    function extractRoiRect(r) {{
      let lat0, lat1, lon0, lon1, x0, x1, y0, y1;
      if (isFiniteNum(r.lat_min)) {{ lat0 = r.lat_min; lat1 = r.lat_max; lon0 = r.lon_min; lon1 = r.lon_max; }}
      else if (Array.isArray(r.lat_bounds)) {{ lat0 = r.lat_bounds[0]; lat1 = r.lat_bounds[1]; lon0 = (r.lon_bounds || [])[0]; lon1 = (r.lon_bounds || [])[1]; }}
      if (isFiniteNum(r.x_min_km)) {{ x0 = r.x_min_km; x1 = r.x_max_km; y0 = r.y_min_km; y1 = r.y_max_km; }}
      else if (Array.isArray(r.x_km_bounds)) {{ x0 = r.x_km_bounds[0]; x1 = r.x_km_bounds[1]; y0 = (r.y_km_bounds || [])[0]; y1 = (r.y_km_bounds || [])[1]; }}
      return {{ lat0, lat1, lon0, lon1, x0, x1, y0, y1 }};
    }}

    function ppiColorConfig(field, empPts, synPts) {{
      const t = themeTokens();
      const vals = [];
      for (const p of empPts) if (isFiniteNum(p[field])) vals.push(p[field]);
      for (const p of synPts) if (isFiniteNum(p[field])) vals.push(p[field]);
      if (field === "vel_ms") {{
        const absMax = quantile(vals.map((v) => Math.abs(v)), 0.99) || 25;
        const lim = Math.max(10, Math.min(40, absMax));
        return {{ scale: t.velScale, cmin: -lim, cmax: lim, title: "Velocity (m/s)" }};
      }}
      if (field === "sw_ms") {{
        const q10 = quantile(vals, 0.1) || 0;
        const q99 = quantile(vals, 0.99) || 8;
        return {{ scale: PARULA, cmin: Math.max(0, q10 - 0.3), cmax: Math.max(q10 + 1.5, q99), title: "σ_v (m/s)" }};
      }}
      const q10 = quantile(vals, 0.1) || 5;
      const q995 = quantile(vals, 0.995) || 60;
      return {{ scale: PARULA, cmin: q10 - 3.5, cmax: Math.max(q10 + 5, q995), title: "Reflectivity (dBZ)" }};
    }}

    function renderPpiPanel(divId, points, titleText, ccfg, isEnu) {{
      const kddc = METRICS.kddc_ppi_comparison || {{}};
      const t = themeTokens();
      const valid = points.filter((p) => isFiniteNum(p[state.ppiField]) && isFiniteNum(isEnu ? p.x_km : p.lat) && isFiniteNum(isEnu ? p.y_km : p.lon));
      const traces = [];

      if (isEnu) {{
        traces.push({{
          type: "scattergl",
          mode: "markers",
          name: "Gates",
          x: valid.map((p) => p.x_km),
          y: valid.map((p) => p.y_km),
          text: valid.map((p) => {{
            const diffZ = isFiniteNum(p.z_diff_db) ? `<br>ΔZ (sim−emp): ${{fmt(p.z_diff_db, 1)}} dB` : "";
            const diffSW = isFiniteNum(p.sw_diff_ms) ? `<br>Δσ_v (sim−emp): ${{fmt(p.sw_diff_ms, 2)}} m/s` : "";
            return `ROI: ${{p.roi_tag || "bg"}}<br>Z: ${{fmt(p.z_dbz, 1)}} dBZ<br>V: ${{fmt(p.vel_ms, 1)}} m/s<br>σ_v: ${{fmt(p.sw_ms, 2)}} m/s${{diffZ}}${{diffSW}}`;
          }}),
          marker: {{
            size: 4.5,
            opacity: 0.88,
            color: valid.map((p) => p[state.ppiField]),
            colorscale: ccfg.scale,
            cmin: ccfg.cmin,
            cmax: ccfg.cmax,
            colorbar: {{
              title: {{ text: ccfg.title, side: "right", font: {{ color: t.muted, size: 11 }} }},
              tickfont: {{ color: t.muted, size: 10 }},
              thickness: 13,
              len: 0.88
            }}
          }},
          hovertemplate: "x: %{{x:.1f}} km, y: %{{y:.1f}} km<br>%{{text}}<extra></extra>"
        }});
        if (state.showRois) {{
          Object.entries(kddc.rois || {{}}).forEach(([rname, r]) => {{
            const b = extractRoiRect(r);
            if (!isFiniteNum(b.x0)) return;
            const isSC = rname.toLowerCase().includes("supercell");
            traces.push({{
              type: "scatter",
              mode: "lines",
              name: rname,
              showlegend: false,
              x: [b.x0, b.x1, b.x1, b.x0, b.x0],
              y: [b.y0, b.y0, b.y1, b.y1, b.y0],
              line: {{ color: isSC ? "#F06A50" : "#ECEEF2", width: isSC ? 1.8 : 1.3, dash: isSC ? "dash" : "solid" }},
              hovertemplate: esc(rname) + "<extra></extra>"
            }});
          }});
        }}
        if (state.showTurbines && Array.isArray(kddc.turbines_roi) && kddc.turbines_roi.length > 0) {{
          traces.push({{
            type: "scatter",
            mode: "markers",
            name: "USGS Turbines",
            x: kddc.turbines_roi.map((tb) => tb.x_km),
            y: kddc.turbines_roi.map((tb) => tb.y_km),
            text: kddc.turbines_roi.map((tb) => `${{tb.project || "Turbine"}} [${{tb.roi || ""}}] (RD ${{fmt(tb.rotor_diam_m, 0)}} m)`),
            marker: {{ symbol: "x", size: 5.5, color: "#FFFFFF", line: {{ width: 1, color: "#0D0E10" }} }},
            hovertemplate: "%{{text}}<extra></extra>"
          }});
        }}
        Plotly.react(divId, traces, baseLayout({{
          title: {{ text: titleText, font: {{ size: 13 }} }},
          uirevision: state.mapRevision,
          xaxis: Object.assign(baseLayout().xaxis, {{ title: "East of Radar (km)", range: state.enuBounds.x }}),
          yaxis: Object.assign(baseLayout().yaxis, {{ title: "North of Radar (km)", range: state.enuBounds.y, scaleanchor: "x" }}),
          margin: {{ l: 58, r: 68, t: 40, b: 48 }},
          showlegend: false
        }}), PLOT_CFG);
        return;
      }}

      const isLightMap = state.mapStyle === "light" || state.mapStyle === "osm";
      const roiStroke = isLightMap ? "#16191D" : "#ECEEF2";
      const turbMarkerColor = isLightMap ? "#16191D" : "#FFFFFF";
      traces.push({{
        type: "scattermap",
        mode: "markers",
        name: "Radar Gates",
        lat: valid.map((p) => p.lat),
        lon: valid.map((p) => p.lon),
        text: valid.map((p) => {{
          const diffZ = isFiniteNum(p.z_diff_db) ? `<br>ΔZ (sim−emp): ${{fmt(p.z_diff_db, 1)}} dB` : "";
          const diffSW = isFiniteNum(p.sw_diff_ms) ? `<br>Δσ_v (sim−emp): ${{fmt(p.sw_diff_ms, 2)}} m/s` : "";
          return `ROI: ${{p.roi_tag || "bg"}}<br>Z: ${{fmt(p.z_dbz, 1)}} dBZ<br>V: ${{fmt(p.vel_ms, 1)}} m/s<br>σ_v: ${{fmt(p.sw_ms, 2)}} m/s${{diffZ}}${{diffSW}}`;
        }}),
        marker: {{
          size: 5.5,
          opacity: 0.85,
          color: valid.map((p) => p[state.ppiField]),
          colorscale: ccfg.scale,
          cmin: ccfg.cmin,
          cmax: ccfg.cmax,
          colorbar: {{
            title: {{ text: ccfg.title, side: "right", font: {{ color: t.muted, size: 11 }} }},
            tickfont: {{ color: t.muted, size: 10 }},
            thickness: 13,
            len: 0.86
          }}
        }},
        hovertemplate: "Lat %{{lat:.3f}}, Lon %{{lon:.3f}}<br>%{{text}}<extra></extra>"
      }});

      if (state.showRois) {{
        Object.entries(kddc.rois || {{}}).forEach(([rname, r]) => {{
          const b = extractRoiRect(r);
          if (!isFiniteNum(b.lat0)) return;
          const isSC = rname.toLowerCase().includes("supercell");
          traces.push({{
            type: "scattermap",
            mode: "lines",
            name: rname,
            showlegend: false,
            lat: [b.lat0, b.lat0, b.lat1, b.lat1, b.lat0],
            lon: [b.lon0, b.lon1, b.lon1, b.lon0, b.lon0],
            line: {{ color: isSC ? "#F06A50" : roiStroke, width: 1.6 }},
            hovertemplate: esc(rname) + "<extra></extra>"
          }});
        }});
      }}

      if (state.showTurbines && Array.isArray(kddc.turbines_roi) && kddc.turbines_roi.length > 0) {{
        traces.push({{
          type: "scattermap",
          mode: "markers",
          name: "USGS Turbines",
          lat: kddc.turbines_roi.map((tb) => tb.lat),
          lon: kddc.turbines_roi.map((tb) => tb.lon),
          text: kddc.turbines_roi.map((tb) => `${{tb.project || "Turbine"}} (RD ${{fmt(tb.rotor_diam_m, 0)}} m)`),
          marker: {{ size: 4.5, color: turbMarkerColor, opacity: 0.88 }},
          hovertemplate: "%{{text}}<extra></extra>"
        }});
      }}

      const ms = resolveMapStyleSpec(state.mapStyle);
      Plotly.react(divId, traces, baseLayout({{
        title: {{ text: titleText, font: {{ size: 13 }} }},
        margin: {{ l: 8, r: 8, t: 38, b: 8 }},
        showlegend: false,
        map: {{
          style: ms.style,
          layers: ms.layers,
          center: state.mapBounds.center,
          zoom: state.mapBounds.zoom,
          uirevision: state.mapRevision
        }}
      }}), PLOT_CFG);
    }}

    function renderPostGmapHypothesis() {{
      const kddc = METRICS.kddc_ppi_comparison || {{}};
      const summary = kddc.synthetic_post_gmap_summary || {{}};
      const roiMed = summary.roi_medians || {{}};
      const names = Object.keys(roiMed);
      const wrap = document.getElementById("postGmapTableWrap");
      if (names.length === 0) {{
        wrap.innerHTML = `<div class="empty-state">No post-GMAP hypothesis medians found in metrics.json.</div>`;
        return;
      }}
      const shortNames = names.map((n) => n.split("_").slice(0, 2).join(" "));
      Plotly.react("postGmapBarZ", [
        {{ type: "bar", name: "Empirical KDDC", x: shortNames, y: names.map((n) => roiMed[n].emp_z_med), marker: {{ color: SERIES[4] }} }},
        {{ type: "bar", name: "Sim Raw", x: shortNames, y: names.map((n) => roiMed[n].sim_raw_z_med), marker: {{ color: SERIES[1] }} }},
        {{ type: "bar", name: "Sim Post-GMAP", x: shortNames, y: names.map((n) => roiMed[n].sim_gmap_z_med), marker: {{ color: SERIES[2] }} }}
      ], baseLayout({{
        title: {{ text: "Upstream GMAP Hypothesis — Median Reflectivity Z (dBZ)", font: {{ size: 13 }} }},
        barmode: "group",
        yaxis: Object.assign(baseLayout().yaxis, {{ title: "Median Z (dBZ)" }}),
        legend: {{ orientation: "h", y: -0.25, x: 0, font: {{ color: themeTokens().ink, size: 11 }} }},
        margin: {{ l: 56, r: 16, t: 40, b: 78 }}
      }}), PLOT_CFG);

      Plotly.react("postGmapBarSW", [
        {{ type: "bar", name: "Empirical KDDC", x: shortNames, y: names.map((n) => roiMed[n].emp_sw_med), marker: {{ color: SERIES[4] }} }},
        {{ type: "bar", name: "Sim Raw", x: shortNames, y: names.map((n) => roiMed[n].sim_raw_sw_med), marker: {{ color: SERIES[1] }} }},
        {{ type: "bar", name: "Sim Post-GMAP", x: shortNames, y: names.map((n) => roiMed[n].sim_gmap_sw_med), marker: {{ color: SERIES[2] }} }}
      ], baseLayout({{
        title: {{ text: "Upstream GMAP Hypothesis — Median Spectrum Width σ_v (m/s)", font: {{ size: 13 }} }},
        barmode: "group",
        yaxis: Object.assign(baseLayout().yaxis, {{ title: "Median σ_v (m/s)" }}),
        legend: {{ orientation: "h", y: -0.25, x: 0, font: {{ color: themeTokens().ink, size: 11 }} }},
        margin: {{ l: 56, r: 16, t: 40, b: 78 }}
      }}), PLOT_CFG);

      const rows = names.map((n) => {{
        const r = roiMed[n];
        return `
          <tr>
            <td class="mono"><strong>${{esc(n)}}</strong></td>
            <td class="num mono">${{fmt(r.emp_z_med, 2)}}</td>
            <td class="num mono">${{fmt(r.sim_raw_z_med, 2)}}</td>
            <td class="num mono">${{fmt(r.sim_gmap_z_med, 2)}}</td>
            <td class="num mono">${{fmt(r.gmap_z_attenuation_db, 2)}}</td>
            <td class="num mono">${{fmt(r.z_gap_raw_db, 2)}} → ${{fmt(r.z_gap_gmap_db, 2)}}</td>
            <td class="num mono">${{fmt(r.emp_sw_med, 2)}}</td>
            <td class="num mono">${{fmt(r.sim_raw_sw_med, 2)}}</td>
            <td class="num mono">${{fmt(r.sim_gmap_sw_med, 2)}}</td>
            <td class="num mono">${{fmt(r.sw_gap_raw_ms, 2)}} → ${{fmt(r.sw_gap_gmap_ms, 2)}}</td>
          </tr>`;
      }}).join("");
      const noteHtml = summary.note
        ? `<div style="padding:10px 12px;font-size:12px;color:var(--ink-secondary);border-top:1px solid var(--border);background:var(--surface-alt);">${{esc(summary.note)}}</div>`
        : "";
      wrap.innerHTML = `
        <table>
          <thead><tr>
            <th>Wind-Farm ROI</th>
            <th class="num">Emp Z</th>
            <th class="num">Raw Z</th>
            <th class="num">GMAP Z</th>
            <th class="num">GMAP ΔZ</th>
            <th class="num">Z Gap Raw→GMAP</th>
            <th class="num">Emp σ_v</th>
            <th class="num">Raw σ_v</th>
            <th class="num">GMAP σ_v</th>
            <th class="num">σ_v Gap Raw→GMAP</th>
          </tr></thead>
          <tbody>${{rows}}</tbody>
        </table>${{noteHtml}}`;
    }}

    function renderPpiSection() {{
      if (!state.mapBounds) computePpiBounds();
      const kddc = METRICS.kddc_ppi_comparison || {{}};
      const empPts = kddc.empirical_points || [];
      const synPts = kddc.synthetic_points || [];
      const isEnu = state.mapStyle === "enu";
      const ccfg = ppiColorConfig(state.ppiField, empPts, synPts);
      renderPpiPanel("ppiEmpiricalPlot", empPts, "Empirical KDDC Level-II (Measured)", ccfg, isEnu);
      renderPpiPanel("ppiSyntheticPlot", synPts, "Synthetic Clutter-Modulated KDDC (Physics Sim)", ccfg, isEnu);
      renderPostGmapHypothesis();
    }}

    // ------------------------------------------------------------------
    // Section 3: Statistical Moment Diagnostics
    // ------------------------------------------------------------------
    function populateRoiSelector() {{
      const hists = (METRICS.kddc_ppi_comparison && METRICS.kddc_ppi_comparison.roi_histograms) || {{}};
      const sel = document.getElementById("roiSelect");
      const keys = Object.keys(hists);
      if (keys.length === 0) return;
      if (!keys.includes(state.roi)) {{
        state.roi = keys.includes("All_WF_Combined") ? "All_WF_Combined" : keys[0];
      }}
      sel.innerHTML = keys.map((k) => {{
        const tag = k.toLowerCase().includes("supercell") ? " (Empirical-Seeded Reference)" : "";
        return `<option value="${{esc(k)}}"${{k === state.roi ? " selected" : ""}}>${{esc(k)}}${{tag}}</option>`;
      }}).join("");
    }}

    function binCenters(edges) {{
      if (!Array.isArray(edges)) return [];
      const out = [];
      for (let i = 0; i < edges.length - 1; i++) {{
        out.push(0.5 * (edges[i] + edges[i + 1]));
      }}
      return out;
    }}

    function renderHist(divId, title, xLabel, edges, empCounts, simCounts, units, nEmp, nSim) {{
      const x = (Array.isArray(edges) && Array.isArray(empCounts) && edges.length === empCounts.length + 1)
        ? binCenters(edges)
        : (edges || []);
      const yTitle = units === "percent" ? "Gate Share (%)" : "Gate Count / Share";
      const nTag = (isFiniteNum(nEmp) && isFiniteNum(nSim)) ? ` (n=${{nEmp}} / ${{nSim}})` : "";
      Plotly.react(divId, [
        {{ type: "bar", name: "Empirical KDDC", x: x, y: empCounts || [], marker: {{ color: SERIES[4], opacity: 0.65 }} }},
        {{ type: "bar", name: "Synthetic Sim", x: x, y: simCounts || [], marker: {{ color: SERIES[0], opacity: 0.65 }} }}
      ], baseLayout({{
        title: {{ text: `${{title}}${{nTag}}`, font: {{ size: 12.5 }} }},
        barmode: "overlay",
        xaxis: Object.assign(baseLayout().xaxis, {{ title: xLabel }}),
        yaxis: Object.assign(baseLayout().yaxis, {{ title: yTitle }}),
        legend: {{ orientation: "h", y: -0.26, x: 0, font: {{ color: themeTokens().ink, size: 11 }} }},
        margin: {{ l: 54, r: 16, t: 40, b: 80 }}
      }}), PLOT_CFG);
    }}

    function renderMomentsSection() {{
      populateRoiSelector();
      const hists = (METRICS.kddc_ppi_comparison && METRICS.kddc_ppi_comparison.roi_histograms) || {{}};
      const h = hists[state.roi] || {{}};
      renderHist("histZ", `${{state.roi}} — Z`, "Z (dBZ)", h.z_bins, h.z_emp, h.z_sim, h.units, h.n_z_emp, h.n_z_sim);
      renderHist("histV", `${{state.roi}} — V`, "Velocity (m/s)", h.v_bins, h.v_emp, h.v_sim, h.units, h.n_v_emp, h.n_v_sim);
      renderHist("histSW", `${{state.roi}} — σ_v`, "σ_v (m/s)", h.sw_bins, h.sw_emp, h.sw_sim, h.units, h.n_sw_emp, h.n_sw_sim);

      const comp = (METRICS.falsification_audit && METRICS.falsification_audit.kddc_comparison && METRICS.falsification_audit.kddc_comparison.distribution_comparisons) || {{}};
      const rows = [];
      Object.entries(comp).forEach(([rname, fields]) => {{
        const roiProv = (fields && fields.provenance) || (rname.toLowerCase().includes("supercell") ? "Empirical-Seeded Reference" : "Physics Simulation");
        const provBadge = roiProv.toLowerCase().includes("empirical")
          ? `<span class="badge badge-emp">${{esc(roiProv)}}</span>`
          : `<span class="badge badge-sim">${{esc(roiProv)}}</span>`;
        Object.entries(fields || {{}}).forEach(([fname, d]) => {{
          if (!d || typeof d !== "object") return;
          rows.push(`
            <tr>
              <td class="mono">${{esc(rname)}}</td>
              <td>${{provBadge}}</td>
              <td class="mono">${{esc(fname)}}</td>
              <td class="num mono">${{fmt(d.real_median, 2)}}</td>
              <td class="num mono">${{fmt(d.sim_median, 2)}}</td>
              <td class="num mono">${{fmt(d.median_diff_sim_minus_real, 2)}}</td>
              <td class="num mono">${{fmt(d.wasserstein, 2)}}</td>
              <td class="num mono">${{fmt(d.ks_stat, 3)}}</td>
              <td class="num mono">${{esc(d.n_real)}} / ${{esc(d.n_sim)}}</td>
            </tr>`);
        }});
      }});
      document.getElementById("momentsTableWrap").innerHTML = rows.length
        ? `<table><thead><tr>
            <th>ROI</th><th>Provenance</th><th>Moment Field</th><th class="num">Real Median</th><th class="num">Sim Median</th>
            <th class="num">Sim - Real</th><th class="num">Wasserstein</th><th class="num">KS Stat</th><th class="num">N Real / Sim</th>
          </tr></thead><tbody>${{rows.join("")}}</tbody></table>`
        : `<div class="empty-state">No ROI distribution comparisons recorded in metrics.json.</div>`;
    }}

    // ------------------------------------------------------------------
    // Section 4: Parametric Sweeps & Serial Compute Pareto
    // ------------------------------------------------------------------
    function sweepTraces(list, xKey, yKey) {{
      return METHOD_ORDER.map((m, idx) => {{
        const xs = [];
        const ys = [];
        for (const row of list) {{
          const mData = row.methods && row.methods[m];
          if (mData && isFiniteNum(row[xKey]) && isFiniteNum(mData[yKey])) {{
            xs.push(row[xKey]);
            ys.push(mData[yKey]);
          }}
        }}
        return {{
          type: "scatter",
          mode: "lines+markers",
          name: METHOD_LABELS[m] || m,
          x: xs,
          y: ys,
          line: {{ color: SERIES[idx % SERIES.length], width: 2.2 }},
          marker: {{ size: 6 }}
        }};
      }});
    }}

    function renderSweepsSection() {{
      const sw = METRICS.sweeps || {{}};
      const t = themeTokens();
      const legCfg = {{ orientation: "h", y: -0.25, x: 0, font: {{ color: t.ink, size: 11 }} }};

      const csrYTitle = state.csrMetric === "improvement_factor_db" ? "Improvement Factor (dB)" : "Clutter Attenuation (dB)";
      Plotly.react("sweepCsrPlot", sweepTraces(sw.csr_sweep || [], "csr_db", state.csrMetric), baseLayout({{
        title: {{ text: `${{csrYTitle}} vs. CSR`, font: {{ size: 13 }} }},
        xaxis: Object.assign(baseLayout().xaxis, {{ title: "Clutter-to-Signal Ratio (dB)" }}),
        yaxis: Object.assign(baseLayout().yaxis, {{ title: csrYTitle }}),
        legend: legCfg,
        margin: {{ l: 58, r: 18, t: 40, b: 84 }}
      }}), PLOT_CFG);

      Plotly.react("sweepSigmaPlot", sweepTraces(sw.sigma_v_sweep || [], "sigma_v_tot_ms", "clutter_attenuation_db"), baseLayout({{
        title: {{ text: "Clutter Attenuation vs. Total Spectral Width σ_v", font: {{ size: 13 }} }},
        xaxis: Object.assign(baseLayout().xaxis, {{ title: "Total Clutter σ_v (m/s)" }}),
        yaxis: Object.assign(baseLayout().yaxis, {{ title: "Clutter Attenuation (dB)" }}),
        legend: legCfg,
        margin: {{ l: 58, r: 18, t: 40, b: 84 }}
      }}), PLOT_CFG);

      Plotly.react("sweepVelPlot", sweepTraces(sw.weather_vel_sweep || [], "weather_vel_ms", "weather_power_bias_db"), baseLayout({{
        title: {{ text: "Weather Power Bias vs. Radial Velocity", font: {{ size: 13 }} }},
        xaxis: Object.assign(baseLayout().xaxis, {{ title: "Weather Velocity v_wx (m/s)" }}),
        yaxis: Object.assign(baseLayout().yaxis, {{ title: "Weather Power Bias (dB)" }}),
        legend: legCfg,
        margin: {{ l: 58, r: 18, t: 40, b: 84 }}
      }}), PLOT_CFG);

      Plotly.react("sweepYawPlot", sweepTraces(sw.turbine_yaw_sweep || [], "yaw_deg", "clutter_attenuation_db"), baseLayout({{
        title: {{ text: "Turbine Yaw CA Collapse (Rotating Blades)", font: {{ size: 13 }} }},
        xaxis: Object.assign(baseLayout().xaxis, {{ title: "Nacelle Yaw Angle (° from Axial)" }}),
        yaxis: Object.assign(baseLayout().yaxis, {{ title: "Clutter Attenuation (dB)" }}),
        legend: legCfg,
        margin: {{ l: 58, r: 18, t: 40, b: 84 }}
      }}), PLOT_CFG);

      // Compute Pareto: Runtime (us/gate) vs CA at CSR=30 dB
      const bench = (METRICS.serial_benchmarks && METRICS.serial_benchmarks.methods) || {{}};
      const csr30 = (sw.csr_sweep || []).find((r) => isFiniteNum(r.csr_db) && Math.abs(r.csr_db - 30) < 0.5)
        || (sw.csr_sweep || [])[Math.floor(((sw.csr_sweep || []).length) / 2)] || {{}};
      const bKeys = METHOD_ORDER.filter((m) => bench[m]);
      const px = [], py = [], psize = [], ptext = [], pcol = [], plabels = [];
      bKeys.forEach((m, idx) => {{
        const b = bench[m];
        const ca = csr30.methods && csr30.methods[m] ? csr30.methods[m].clutter_attenuation_db : null;
        if (isFiniteNum(b.us_per_gate) && isFiniteNum(ca)) {{
          px.push(b.us_per_gate);
          py.push(ca);
          const fl = isFiniteNum(b.flops_per_gate) ? Math.log10(Math.max(10, b.flops_per_gate)) * 6 : 16;
          psize.push(Math.max(14, Math.min(46, fl)));
          plabels.push(METHOD_LABELS[m] || m);
          ptext.push(`${{METHOD_LABELS[m] || m}}<br>Latency: ${{fmt(b.us_per_gate, 1)}} µs/gate<br>CA@30dB: ${{fmt(ca, 1)}} dB<br>FLOPs/gate: ${{isFiniteNum(b.flops_per_gate) ? Math.round(b.flops_per_gate) : "—"}}`);
          pcol.push(SERIES[idx % SERIES.length]);
        }}
      }});
      Plotly.react("paretoPlot", [{{
        type: "scatter",
        mode: "markers+text",
        text: plabels,
        textposition: "top center",
        hovertext: ptext,
        hoverinfo: "text",
        x: px,
        y: py,
        marker: {{ size: psize, color: pcol, opacity: 0.85, line: {{ color: t.ink, width: 1 }} }}
      }}], baseLayout({{
        title: {{ text: "Serial Runtime vs. CA (Bubble ~ log FLOPs/gate)", font: {{ size: 13 }} }},
        xaxis: Object.assign(baseLayout().xaxis, {{ title: "Serial Latency (µs / gate)", type: "log" }}),
        yaxis: Object.assign(baseLayout().yaxis, {{ title: "CA @ 30 dB CSR (dB)" }}),
        margin: {{ l: 58, r: 24, t: 42, b: 48 }}
      }}), PLOT_CFG);

      const bRows = bKeys.map((m) => {{
        const b = bench[m];
        return `
          <tr>
            <td><strong>${{esc(METHOD_LABELS[m] || m)}}</strong></td>
            <td class="num mono">${{fmt(b.median_ms, 2)}}</td>
            <td class="num mono">${{fmt(b.us_per_gate, 1)}}</td>
            <td class="num mono">${{fmt(b.peak_mem_kb, 1)}}</td>
            <td class="num mono">${{isFiniteNum(b.flops_per_gate) ? Math.round(b.flops_per_gate).toLocaleString() : "—"}}</td>
            <td class="mono">${{esc(b.big_o || "—")}}</td>
          </tr>`;
      }}).join("");
      document.getElementById("benchTableWrap").innerHTML = bRows
        ? `<table><thead><tr>
            <th>Method</th><th class="num">Med (ms)</th><th class="num">µs/gate</th>
            <th class="num">Peak KB</th><th class="num">FLOPs/gate</th><th>Complexity</th>
          </tr></thead><tbody>${{bRows}}</tbody></table>`
        : `<div class="empty-state">No serial benchmarks recorded.</div>`;
    }}

    // ------------------------------------------------------------------
    // Section 5: Independent Falsification Scorecard
    // ------------------------------------------------------------------
    function renderCompactObj(val, depth = 0) {{
      if (val === null) return "—";
      if (isFiniteNum(val)) return Math.abs(val) < 10 ? val.toFixed(3) : val.toFixed(2);
      if (Array.isArray(val)) {{
        return val.map((item) => renderCompactObj(item, depth + 1)).join(", ");
      }}
      if (typeof val === "object") {{
        const entries = Object.entries(val);
        if (entries.length === 0) return "—";
        const sep = depth === 0 ? "<br>" : ", ";
        return entries.map(([k, v]) => {{
          if (v !== null && typeof v === "object" && !Array.isArray(v)) {{
            return `<strong>${{esc(k)}}</strong>: ${{renderCompactObj(v, depth + 1)}}`;
          }}
          return `${{esc(k)}}=${{renderCompactObj(v, depth + 1)}}`;
        }}).join(sep);
      }}
      return esc(String(val));
    }}

    function renderAuditTable() {{
      const checks = (METRICS.falsification_audit && METRICS.falsification_audit.checks) || [];
      const filtered = state.auditFilter === "ALL"
        ? checks
        : checks.filter((c) => c.status === state.auditFilter);
      const rows = filtered.map((c) => {{
        const st = c.status || "PASS";
        const cls = st === "PASS" ? "badge-ok" : (st === "FAIL" ? "badge-err" : "badge-warn");
        return `
          <tr>
            <td><span class="badge ${{cls}}">${{esc(st)}}</span></td>
            <td class="mono"><strong>${{esc(c.id)}}</strong></td>
            <td class="mono">${{esc(c.category)}}</td>
            <td class="mono">${{renderCompactObj(c.measured)}}</td>
            <td class="mono">${{renderCompactObj(c.expected_or_bound)}}</td>
            <td style="max-width:340px;">${{esc(c.detail)}}</td>
          </tr>`;
      }}).join("");
      document.getElementById("auditTableWrap").innerHTML = rows
        ? `<table><thead><tr>
            <th>Status</th><th>Check ID</th><th>Category</th><th>Measured</th><th>Bound / Expected</th><th>Detail</th>
          </tr></thead><tbody>${{rows}}</tbody></table>`
        : `<div class="empty-state">No checks match the selected status filter.</div>`;
    }}

    // ------------------------------------------------------------------
    // Footer: Reproducibility Receipt
    // ------------------------------------------------------------------
    function renderReceipt() {{
      const rec = METRICS.receipt || {{}};
      const seeds = rec.seeds || {{}};
      const vers = rec.versions || {{}};
      const hw = rec.hardware || {{}};
      const ds = rec.datasets || {{}};
      const rc = METRICS.radar_config || {{}};

      const dsLines = Object.entries(ds).map(([k, v]) =>
        `<div class="receipt-line"><span class="mono"><strong>${{esc(k)}}</strong></span>: ${{esc(v.path || "")}} (${{esc(v.provenance || "")}})</div>`
      ).join("");
      const seedLines = Object.entries(seeds).map(([k, v]) => `<span class="mono">${{esc(k)}}=${{esc(v)}}</span>`).join(" · ");
      const verLines = Object.entries(vers).map(([k, v]) => `<span class="mono">${{esc(k)}} ${{esc(v)}}</span>`).join(" · ");

      document.getElementById("receiptGrid").innerHTML = `
        <div class="receipt-box">
          <h4>Run &amp; Git Provenance</h4>
          <div class="receipt-line"><span class="mono">script</span>: ${{esc(rec.script || "—")}}</div>
          <div class="receipt-line"><span class="mono">command</span>: ${{esc(rec.command || "—")}}</div>
          <div class="receipt-line"><span class="mono">branch</span>: ${{esc(rec.branch || "—")}}</div>
          <div class="receipt-line"><span class="mono">git_sha</span>: ${{esc(rec.git_sha || "—")}} · <span class="mono">git_dirty</span>: ${{esc(typeof rec.git_dirty === "boolean" ? String(rec.git_dirty) : "—")}}</div>
          <div class="receipt-line"><span class="mono">fast_mode</span>: ${{esc(typeof rec.fast_mode === "boolean" ? String(rec.fast_mode) : "—")}}</div>
          <div class="receipt-line"><span class="mono">timestamp_utc</span>: ${{esc(rec.timestamp_utc || "—")}}</div>
        </div>
        <div class="receipt-box">
          <h4>Seeds, Versions &amp; Hardware</h4>
          <div class="receipt-line"><strong>Seeds:</strong> ${{seedLines || "—"}}</div>
          <div class="receipt-line"><strong>Libraries:</strong> ${{verLines || "—"}}</div>
          <div class="receipt-line"><strong>CPU:</strong> ${{esc(hw.cpu || "—")}}</div>
          <div class="receipt-line"><strong>OMP / Mode:</strong> ${{esc(hw.omp_num_threads || "—")}} · ${{esc(hw.mode || "offline_serial_no_fpga")}}</div>
        </div>
        <div class="receipt-box">
          <h4>Datasets &amp; Radar Config</h4>
          ${{dsLines || "<div class='receipt-line'>—</div>"}}
          <div class="receipt-line" style="margin-top:6px;">
            <span class="mono">λ=${{fmt(rc.wavelength_m, 3)}} m</span> ·
            <span class="mono">PRF=${{fmt(rc.prf_hz, 1)}} Hz</span> ·
            <span class="mono">v_a=${{fmt(rc.v_nyquist_ms, 2)}} m/s</span> ·
            <span class="mono">σ_scan=${{fmt(rc.sigma_v_scan_ms, 3)}} m/s</span>
          </div>
        </div>
      `;
    }}

    function renderRcsAblationTable() {{
      const wrap = document.getElementById("rcsAblationWrap");
      if (!wrap) return;
      const abl = (METRICS.kddc_ppi_comparison || {{}}).rcs_calibration_ablation;
      if (!abl || !abl.rois) {{
        wrap.innerHTML = `<div class="empty-state">4/3-Earth calibration ablation not present in metrics manifest.</div>`;
        return;
      }}
      const rows = Object.entries(abl.rois).map(([roi, r]) => `
        <tr>
          <td class="mono">${{esc(roi)}}</td>
          <td class="num">${{fmtSigned(r.terrain_delta_m, 1)}}</td>
          <td class="num">${{fmt(r.legacy_z_w1_db, 2)}}</td>
          <td class="num">${{fmt(r.flat_z_w1_db, 2)}}</td>
          <td class="num">${{fmt(r.terrain_const_z_w1_db, 2)}}</td>
          <td class="num"><strong>${{fmt(r.calibrated_z_w1_db, 2)}}</strong></td>
          <td class="num">${{fmtSigned(r.z_w1_spatial_vs_const_db, 2)}}</td>
          <td class="num">${{fmt(r.legacy_sw_w1_ms, 2)}}</td>
          <td class="num">${{fmt(r.terrain_const_sw_w1_ms, 2)}}</td>
          <td class="num"><strong>${{fmt(r.calibrated_sw_w1_ms, 2)}}</strong></td>
        </tr>
      `).join("");
      wrap.innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Region</th>
              <th class="num">Δ Terrain (m)</th>
              <th class="num">Legacy Z W1</th>
              <th class="num">Flat 4/3 Z W1</th>
              <th class="num">3DEP Const Z W1</th>
              <th class="num">3DEP Spatial Z W1</th>
              <th class="num">Δ Spatial vs Const</th>
              <th class="num">Legacy SW W1</th>
              <th class="num">3DEP Const SW W1</th>
              <th class="num">3DEP Spatial SW W1</th>
            </tr>
          </thead>
          <tbody>${{rows}}</tbody>
        </table>
        <div style="padding:10px 12px;font-size:12px;color:var(--ink-muted);border-top:1px solid var(--border);">${{esc(abl.note || "")}}</div>
      `;
    }}

    function renderZuboardReplayTable() {{
      const wrap = document.getElementById("zuboardReplayWrap");
      const badgeRow = document.getElementById("zuboardBadgeRow");
      if (!wrap) return;
      const zb = METRICS.zuboard_iq_replay;
      if (!zb || !Array.isArray(zb.scenarios)) {{
        wrap.innerHTML = `<div class="empty-state">ZUBoard 1CG Q1.15 replay telemetry not present in metrics manifest.</div>`;
        return;
      }}
      const probe = zb.bench_probe || {{}};
      if (badgeRow) {{
        const isLive = zb.execution_mode === "live_zuboard_stage2_serial";
        badgeRow.innerHTML = `
          <span class="badge ${{isLive ? "badge-ok" : "badge-sim"}}">${{esc(zb.provenance || zb.execution_mode)}}</span>
          <span class="badge ${{probe.safe_for_stage2_replay ? "badge-ok" : "badge-warn"}}">Bench: ${{esc(probe.stage_detected || "unknown")}} (${{esc(probe.version_hex || "—")}})</span>
        `;
      }}
      const rows = zb.scenarios.map((sc) => {{
        const m2 = (sc.filter_parity || {{}}).mti_2pulse || {{}};
        const gm = (sc.filter_parity || {{}}).gmap_spectral || {{}};
        return `
          <tr>
            <td><strong>${{esc(sc.title || sc.id)}}</strong></td>
            <td class="num">${{fmt(sc.q15_sqnr_db, 2)}}</td>
            <td class="num">${{sc.q15_clip_count ?? 0}}</td>
            <td class="num">${{fmt(sc.rdm_rmse_db, 4)}}</td>
            <td class="num">${{fmt(m2.ca_f64_db, 2)}} / ${{fmt(m2.ca_q15_db, 2)}}</td>
            <td class="num">${{fmt(gm.ca_f64_db, 2)}} / ${{fmt(gm.ca_q15_db, 2)}}</td>
            <td class="num">${{fmt(sc.pp_vel_rmse_ms, 4)}}</td>
          </tr>
        `;
      }}).join("");
      wrap.innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Replay Scenario (64 × 64 Q1.15 Packed AXI-DMA)</th>
              <th class="num">SQNR (dB)</th>
              <th class="num">Clips</th>
              <th class="num">RDM RMSE (dB)</th>
              <th class="num">MTI-2 CA f64 / Q15</th>
              <th class="num">GMAP CA f64 / Q15</th>
              <th class="num">Vel RMSE (m/s)</th>
            </tr>
          </thead>
          <tbody>${{rows}}</tbody>
        </table>
        <div style="padding:10px 12px;font-size:12px;color:var(--ink-muted);border-top:1px solid var(--border);">
          <strong>Bench Safety Probe (${{esc(probe.host || "192.168.1.10")}}:${{esc(String(probe.port || 5000))}}):</strong> ${{esc(probe.message || "")}}
        </div>
      `;
    }}

    // ------------------------------------------------------------------
    // Event Wiring & Synced Dark / Light Theme Toggle
    // ------------------------------------------------------------------
    function applyTheme(nextTheme) {{
      state.theme = nextTheme;
      document.documentElement.setAttribute("data-theme", nextTheme);
      document.getElementById("themeToggle").textContent = nextTheme === "dark" ? "Light Theme" : "Dark Theme";
      if (state.mapStyle === "dark" && nextTheme === "light") state.mapStyle = "light";
      else if (state.mapStyle === "light" && nextTheme === "dark") state.mapStyle = "dark";
      document.querySelectorAll("#ppiMapButtons .btn").forEach((b) => {{
        b.classList.toggle("active", b.dataset.mapStyle === state.mapStyle);
      }});
      renderRdmSection();
      renderPpiSection();
      renderMomentsSection();
      renderSweepsSection();
    }}

    function wireEvents() {{
      document.getElementById("themeToggle").addEventListener("click", () => {{
        applyTheme(state.theme === "dark" ? "light" : "dark");
      }});

      document.querySelectorAll("#rdmTabs .btn").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          document.querySelectorAll("#rdmTabs .btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.rdmTab = btn.dataset.rdmTab;
          renderRdmSection();
        }});
      }});
      document.getElementById("rdmFilterSelect").addEventListener("change", (e) => {{
        state.rdmFilter = e.target.value;
        renderRdmSection();
      }});

      document.querySelectorAll("#ppiFieldButtons .btn").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          document.querySelectorAll("#ppiFieldButtons .btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.ppiField = btn.dataset.ppiField;
          renderPpiSection();
        }});
      }});
      document.querySelectorAll("#ppiMapButtons .btn").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          document.querySelectorAll("#ppiMapButtons .btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.mapStyle = btn.dataset.mapStyle;
          renderPpiSection();
        }});
      }});
      document.getElementById("chkTurbines").addEventListener("change", (e) => {{
        state.showTurbines = e.target.checked;
        renderPpiSection();
      }});
      document.getElementById("chkRois").addEventListener("change", (e) => {{
        state.showRois = e.target.checked;
        renderPpiSection();
      }});
      document.getElementById("btnResetZoom").addEventListener("click", () => {{
        computePpiBounds();
        state.mapRevision = "kddc-" + String(Date.now());
        renderPpiSection();
      }});

      document.getElementById("roiSelect").addEventListener("change", (e) => {{
        state.roi = e.target.value;
        renderMomentsSection();
      }});

      document.querySelectorAll("[data-csr-metric]").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          document.querySelectorAll("[data-csr-metric]").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.csrMetric = btn.dataset.csrMetric;
          renderSweepsSection();
        }});
      }});

      document.querySelectorAll("#auditFilterBtns .btn").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          document.querySelectorAll("#auditFilterBtns .btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.auditFilter = btn.dataset.auditFilter;
          renderAuditTable();
        }});
      }});
    }}

    function init() {{
      wireEvents();
      renderRdmSection();
      renderPpiSection();
      renderRcsAblationTable();
      renderMomentsSection();
      renderSweepsSection();
      renderZuboardReplayTable();
      renderAuditTable();
      renderReceipt();
    }}

    if (document.readyState === "loading") {{
      document.addEventListener("DOMContentLoaded", init);
    }} else {{
      init();
    }}
  }})();
  </script>
</body>
</html>
"""
    return page


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build single-file Carbon Graphite Plotly.js HTML dashboard from metrics.json."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("out/clutter_modulation/metrics.json"),
        help="Path to frozen study metrics.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/clutter_modulation/clutter_modulation_dashboard.html"),
        help="Path to output HTML dashboard",
    )
    parser.add_argument(
        "--docs-mirror",
        type=Path,
        default=None,
        help="Optional GitHub Pages mirror path (e.g. docs/clutter_modulation.html)",
    )
    args = parser.parse_args()

    if not args.metrics.exists():
        raise FileNotFoundError(f"Metrics file not found: {args.metrics}")

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    html_text = build_dashboard_html(metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html_text, encoding="utf-8")
    print(f"Wrote interactive dashboard: {args.output} ({len(html_text):,} bytes)")
    if args.docs_mirror is not None:
        args.docs_mirror.parent.mkdir(parents=True, exist_ok=True)
        args.docs_mirror.write_text(html_text, encoding="utf-8")
        print(f"Mirrored GitHub Pages dashboard: {args.docs_mirror} ({len(html_text):,} bytes)")


if __name__ == "__main__":
    main()
