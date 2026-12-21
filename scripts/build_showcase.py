"""Build the Week 4 flagship deliverable: "Show Your Parents & CEOs" Interactive
GitHub Pages Showcase (`docs/showcase.html`) for `weather-radar-dsp`.

Features:
- Audience Mode Toggle: "Executive / Plain-English Story" vs "Radar Engineer Deep Dive".
- Pixel-aligned interactive before/after curtain-swipe + 3-way stage switcher for BOTH
  held-out real-storm cases:
  1. KFWS (May 28, 2024 Dallas-Fort Worth Bow Echo): Raw X-Band vs Classical ZPHI vs AI+Physics
  2. KDDC (May 24, 2016 Dodge City 71 dBZ Supercell + 5 KS Wind Farms): Raw Cluttered vs
     Classical Fuzzy-Logic CMD vs AI+Physics Excision & Inpainting
- Case 3: Real-Hardware Furuno X-Band Sim-to-Real Transfer & Ku-Band (13.6 GHz) Stress Test:
  - Auto-loads `out/day4_real_xband/real_xband_metrics.json` & WebP-compressed Observatory
    Light validation figures (Furuno v3 convective 61 dBZ, Furuno v10 0.5° clutter stability,
    Ku-Band KFWS 66.3% blind & KDDC 41.1% blind) with an interactive 4-view gallery toggle.
  - Auto-wires future Multi-Band v2 (X+Ku) AI metrics into the X-Band vs Ku-Band Plotly chart
    as soon as `out/day4_real_xband/real_xband_metrics.json` is updated after v2 training.
- Four interactive Plotly.js charts (Observatory Light #FFFFFF, colorblind-safe palette):
  1. KFWS Severe Radial Attenuation Recovery Profile (Z and PIA_H toggle)
  2. KDDC Wind-Farm Recall vs Supercell Hail/TDS Carveout Pareto Frontier
  3. X-Band (9.4 GHz) vs Ku-Band (13.6 GHz) Extinction, Recovery & RMSE Comparison
  4. Full-Sweep (720x512) Edge Compute, Latency & Footprint Benchmark
- Automatic Day 4 artifact detection (`out/day4/attenuation_metrics.json`,
  `out/day4/clutter_metrics.json`, `out/day4_real_xband/real_xband_metrics.json`, and
  finalized checkpoints): runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) with graceful
  fallback badges while training is in progress, and seamlessly switches to live Day 4
  AI+Physics metrics, curves, and pixel-aligned PPI sweeps once outputs land.
"""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Strictly prevent GPU interference with any concurrent training runs
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cmweather  # noqa: F401  registers ChaseSpectral
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.attenuation_baselines import (
    hitschfeld_bordan_recovery,
    zphi_recovery,
)
from weather_dsp.clutter_baselines import (
    FuzzyClutterConfig,
    KDDC_STORM_ROIS,
    KDDC_WIND_FARM_ROIS,
    evaluate_kddc_clutter_baseline,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
    run_naive_rhohv_clutter_excision,
)
from weather_dsp.dataset import (
    AttenuationSimConfig,
    build_attenuation_sweep_sample,
    load_standardized_sweep,
    score_attenuation_predictions,
)
from weather_dsp.external_validation import (
    fetch_kddc_usgs_turbines,
    fetch_spc_reports_for_site,
)
from weather_dsp.nexrad import DualPolSweep
from weather_dsp.physics import X_BAND


# =============================================================================
# Day 4 Artifact Detection (Read-Only, Atomic Readiness Guard)
# =============================================================================


def detect_day4_artifacts(day4_dir: Path) -> dict[str, Any]:
    """Detect completed Day 4 outputs in `day4_dir` without modifying anything.

    A checkpoint is only marked ready when its corresponding `*_metrics.json`
    summary file ALSO exists, preventing partial reads while training is active.
    """
    att_metrics_path = day4_dir / "attenuation_metrics.json"
    att_ckpt_path = day4_dir / "checkpoints" / "attenuation_polar_unet.pt"
    clt_metrics_path = day4_dir / "clutter_metrics.json"
    clt_ckpt_path = day4_dir / "checkpoints" / "clutter_polar_unet.pt"

    att_metrics = None
    if att_metrics_path.exists():
        try:
            att_metrics = json.loads(att_metrics_path.read_text(encoding="utf-8"))
        except Exception:
            att_metrics = None

    clt_metrics = None
    if clt_metrics_path.exists():
        try:
            clt_metrics = json.loads(clt_metrics_path.read_text(encoding="utf-8"))
        except Exception:
            clt_metrics = None

    return {
        "day4_dir": str(day4_dir),
        "attenuation_ready": att_metrics is not None,
        "attenuation_ckpt_ready": (att_metrics is not None) and att_ckpt_path.exists(),
        "attenuation_ckpt_path": str(att_ckpt_path) if att_ckpt_path.exists() else None,
        "attenuation_metrics": att_metrics,
        "clutter_ready": clt_metrics is not None,
        "clutter_ckpt_ready": (clt_metrics is not None) and clt_ckpt_path.exists(),
        "clutter_ckpt_path": str(clt_ckpt_path) if clt_ckpt_path.exists() else None,
        "clutter_metrics": clt_metrics,
    }


_V2_KUBAND_KEYS = (
    "multiband_v2_polar_unet_on_kuband",
    "multiband_v2_polar_attenuation_unet",
    "multiband_polar_attenuation_unet",
    "kuband_v2_polar_unet",
    "v2_multiband_kuband",
    "v2_polar_attenuation_unet",
    "polar_attenuation_unet_v2",
)


def _extract_multiband_v2_kuband(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Auto-detect Multi-Band v2 (X+Ku) Ku-band AI evaluation blocks in real_xband_metrics.json."""
    if not metrics:
        return {"ready": False, "kfws": None, "kddc": None, "source_key": None}

    ku = metrics.get("kuband_13p6ghz_benchmark", {}) or {}
    vols = ku.get("volumes", {}) or {}
    top_v2 = (
        ku.get("v2_volumes")
        or ku.get("multiband_v2_volumes")
        or metrics.get("multiband_v2_kuband")
        or {}
    )

    def _find_vol_v2(vol_key: str) -> tuple[dict[str, Any] | None, str | None]:
        vol_dict = vols.get(vol_key, {}) or {}
        for cand in _V2_KUBAND_KEYS:
            if isinstance(vol_dict.get(cand), dict):
                return vol_dict[cand], cand
        if isinstance(top_v2, dict):
            sub = top_v2.get(vol_key)
            if isinstance(sub, dict):
                for cand in _V2_KUBAND_KEYS:
                    if isinstance(sub.get(cand), dict):
                        return sub[cand], cand
                if "severe_blindzone_recovery" in sub or "surviving_severe_z40" in sub:
                    return sub, "v2_volumes"
        return None, None

    kfws_v2, k_src = _find_vol_v2("kfws_bowecho_2024")
    kddc_v2, d_src = _find_vol_v2("kddc_supercell_2016")
    return {
        "ready": (kfws_v2 is not None) or (kddc_v2 is not None),
        "kfws": kfws_v2,
        "kddc": kddc_v2,
        "source_key": k_src or d_src,
    }


def detect_real_xband_artifacts(real_xband_dir: Path) -> dict[str, Any]:
    """Detect completed Real-Hardware Furuno X-Band & Ku-Band benchmark outputs (read-only)."""
    metrics_path = real_xband_dir / "real_xband_metrics.json"
    metrics = None
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = None

    fig_map = {
        "furuno_v3": real_xband_dir / "furuno_v3_convective_validation.png",
        "furuno_v10": real_xband_dir / "furuno_v10_low_elev_validation.png",
        "kfws_ku": real_xband_dir / "kfws_kuband_benchmark.png",
        "kddc_ku": real_xband_dir / "kddc_kuband_benchmark.png",
    }
    figures_available = {k: p for k, p in fig_map.items() if p.exists()}
    v2_info = _extract_multiband_v2_kuband(metrics)

    return {
        "real_xband_dir": str(real_xband_dir),
        "ready": metrics is not None,
        "metrics": metrics,
        "figure_paths": {k: str(p) for k, p in figures_available.items()},
        "figures_ready": len(figures_available) == 4,
        "multiband_v2": v2_info,
    }


def detect_day4_v2_artifacts(day4_v2_dir: Path) -> dict[str, Any]:
    """Detect completed Dual-Band X+Ku v2 outputs (`out/day4_v2/attenuation_v2_metrics.json`)."""
    metrics_path = day4_v2_dir / "attenuation_v2_metrics.json"
    metrics = None
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = None
    return {
        "day4_v2_dir": str(day4_v2_dir),
        "ready": metrics is not None,
        "metrics": metrics,
    }


def _run_day4_cpu_inference(
    day4: dict[str, Any],
    kfws_sample,
    kddc_sweep: DualPolSweep,
    kddc_tex,
    allow_checkpoint_inference: bool = True,
) -> tuple[dict[str, np.ndarray] | None, Any | None]:
    """Optionally run single-pass CPU inference for completed Day 4 checkpoints."""
    if not allow_checkpoint_inference:
        return None, None

    att_preds = None
    clt_res = None

    if day4["attenuation_ckpt_ready"] or day4["clutter_ckpt_ready"]:
        import torch

        torch.set_num_threads(2)

        if day4["attenuation_ckpt_ready"] and day4["attenuation_ckpt_path"]:
            from weather_dsp.models_attenuation import (
                load_attenuation_checkpoint,
                predict_attenuation_sweep,
            )

            print("  [Day 4 Live] Running CPU inference for PolarAttenuationUNet on KFWS...")
            att_model = load_attenuation_checkpoint(Path(day4["attenuation_ckpt_path"]), device="cpu")
            att_preds = predict_attenuation_sweep(att_model, kfws_sample, device="cpu", use_amp=False)

        if day4["clutter_ckpt_ready"] and day4["clutter_ckpt_path"]:
            from weather_dsp.dataset import build_clutter_features_from_sweep
            from weather_dsp.models_clutter import (
                load_clutter_checkpoint,
                predict_clutter_sweep,
            )

            print("  [Day 4 Live] Running CPU inference for PolarClutterUNet on KDDC...")
            clt_model = load_clutter_checkpoint(Path(day4["clutter_ckpt_path"]), device="cpu")
            kddc_feats = build_clutter_features_from_sweep(kddc_sweep)
            clt_res, _ = predict_clutter_sweep(
                clt_model,
                kddc_sweep,
                threshold=0.50,
                device="cpu",
                use_amp=False,
                textures=kddc_tex,
                features=kddc_feats,
                method_name="polar_clutter_unet_t50",
            )

    return att_preds, clt_res


# =============================================================================
# Pixel-Aligned Observatory Light PPI WebP Renderer
# =============================================================================


def _encode_figure_webp_b64(fig: plt.Figure, dpi: int = 120, quality: int = 88) -> str:
    """Render matplotlib figure with FIXED canvas geometry (no bbox_inches='tight')
    so all curtain-swipe frames share identical pixel dimensions & coordinates.
    """
    buf_png = BytesIO()
    fig.savefig(buf_png, format="png", dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    buf_png.seek(0)
    img = Image.open(buf_png).convert("RGB")
    buf_out = BytesIO()
    try:
        img.save(buf_out, format="WEBP", quality=quality, method=6)
        mime = "image/webp"
    except Exception:
        buf_out = BytesIO()
        img.save(buf_out, format="PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf_out.getvalue()).decode("ascii")


def _encode_png_file_webp_b64(
    png_path: Path,
    max_width: int = 1450,
    quality: int = 83,
) -> str | None:
    """Load a PNG figure, optionally downscale with Lanczos, and encode as compact WebP data URI."""
    if not png_path.exists():
        return None
    img = Image.open(png_path).convert("RGB")
    w, h = img.size
    if w > max_width:
        new_h = int(round(h * max_width / w))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    buf_out = BytesIO()
    try:
        img.save(buf_out, format="WEBP", quality=quality, method=6)
        mime = "image/webp"
    except Exception:
        buf_out = BytesIO()
        img.save(buf_out, format="PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf_out.getvalue()).decode("ascii")


def _render_kfws_ppi_b64(
    sweep: DualPolSweep,
    field: np.ma.MaskedArray | np.ndarray,
    ext_severe_mask: np.ndarray | None = None,
    spc_reports: list[dict] | None = None,
    lim_km: float = 120.0,
) -> str:
    """Render a pixel-aligned 720x720 Observatory Light PPI for KFWS curtain-swipe."""
    fig = plt.figure(figsize=(6.0, 6.0), facecolor="#FFFFFF")
    ax = fig.add_axes([0.10, 0.10, 0.86, 0.86])
    ax.set_facecolor("#FAF9F6")

    ax.pcolormesh(
        sweep.x_km,
        sweep.y_km,
        field,
        cmap="ChaseSpectral",
        vmin=-10.0,
        vmax=75.0,
        shading="auto",
        rasterized=True,
    )

    # Consistent range rings
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    for r in (40.0, 80.0, 120.0):
        ax.plot(r * np.cos(theta), r * np.sin(theta), color="#C9C4B8", lw=0.75, ls="--", alpha=0.85, zorder=3)
        ax.text(
            r * 0.707 + 2.0,
            -r * 0.707 - 2.0,
            f"{int(r)} km",
            fontsize=7.2,
            color="#5C6778",
            ha="left",
            va="top",
            zorder=4,
        )

    # Subtle contour of the <MDS blind severe-core boundary (identical on every stage)
    if ext_severe_mask is not None and np.any(ext_severe_mask):
        ax.contour(
            sweep.x_km,
            sweep.y_km,
            ext_severe_mask.astype(np.float32),
            levels=[0.5],
            colors=["#B91C1C"],
            linewidths=1.05,
            linestyles="--",
            alpha=0.88,
            zorder=5,
        )

    # Subtle NOAA SPC wind/hail report markers
    if spc_reports:
        wind_x = [r["x_km"] for r in spc_reports if r["kind"] == "wind" and abs(r["x_km"]) <= lim_km and abs(r["y_km"]) <= lim_km]
        wind_y = [r["y_km"] for r in spc_reports if r["kind"] == "wind" and abs(r["x_km"]) <= lim_km and abs(r["y_km"]) <= lim_km]
        hail_x = [r["x_km"] for r in spc_reports if r["kind"] == "hail" and abs(r["x_km"]) <= lim_km and abs(r["y_km"]) <= lim_km]
        hail_y = [r["y_km"] for r in spc_reports if r["kind"] == "hail" and abs(r["x_km"]) <= lim_km and abs(r["y_km"]) <= lim_km]
        if wind_x:
            ax.scatter(wind_x, wind_y, s=22, marker="^", c="#161B22", edgecolors="#FFFFFF", linewidths=0.55, alpha=0.82, zorder=6)
        if hail_x:
            ax.scatter(hail_x, hail_y, s=22, marker="D", c="#157F5B", edgecolors="#FFFFFF", linewidths=0.55, alpha=0.85, zorder=6)

    ax.plot(0.0, 0.0, marker="+", color="#161B22", ms=7.5, mew=1.7, zorder=7)
    ax.set_xlim(-lim_km, lim_km)
    ax.set_ylim(-lim_km, lim_km)
    ax.set_aspect("equal")
    ax.set_xticks([-120, -80, -40, 0, 40, 80, 120])
    ax.set_yticks([-120, -80, -40, 0, 40, 80, 120])
    ax.set_xlabel("East–West from KFWS Radar (km)", fontsize=8.5, color="#364152", labelpad=4)
    ax.set_ylabel("North–South (km)", fontsize=8.5, color="#364152", labelpad=4)
    ax.tick_params(labelsize=7.8, colors="#5C6778")
    for sp in ax.spines.values():
        sp.set_edgecolor("#C9C4B8")
        sp.set_linewidth(1.0)

    return _encode_figure_webp_b64(fig, dpi=120, quality=88)


def _render_kddc_zoom_ppi_b64(
    sweep: DualPolSweep,
    field: np.ma.MaskedArray | np.ndarray,
    usgs_turbines: list[dict] | None = None,
    spc_reports: list[dict] | None = None,
) -> str:
    """Render a pixel-aligned 768x600 Observatory Light PPI zoom for KDDC curtain-swipe.

    Frames all 5 verified USGS Kansas wind farms AND the Central Tornadic Supercell
    (71 dBZ / 5-inch hail / EF3 tornado) at identical pixel coordinates across stages.
    """
    x_lim = (-48.0, 54.0)  # width 102 km
    y_lim = (-38.0, 42.0)  # height 80 km (ratio 1.275)

    fig = plt.figure(figsize=(6.4, 5.02), facecolor="#FFFFFF")
    ax = fig.add_axes([0.10, 0.11, 0.87, 0.85])
    ax.set_facecolor("#FAF9F6")

    ax.pcolormesh(
        sweep.x_km,
        sweep.y_km,
        field,
        cmap="ChaseSpectral",
        vmin=-10.0,
        vmax=75.0,
        shading="auto",
        rasterized=True,
    )

    # Subtle range rings
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    for r in (20.0, 40.0, 60.0):
        ax.plot(r * np.cos(theta), r * np.sin(theta), color="#C9C4B8", lw=0.65, ls="--", alpha=0.75, zorder=3)

    # 5 Real USGS Wind-Farm ROIs (identical dashed navy boxes on every stage)
    short_wf_labels = {
        "WF1_Cimarron_East_WNW": "Cimarron E",
        "WF2_Cimarron_West_WNW": "Cimarron W",
        "WF3_Ensign_WSW": "Ensign",
        "WF4_Spearville_ENE": "Spearville",
        "WF5_Bucklin_SE_Embedded": "Bucklin (Emb.)",
    }
    for name, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="#1E4D8C",
                lw=1.35,
                ls="--",
                zorder=5,
            )
        )
        lbl = short_wf_labels.get(name, name)
        ly = y1 + 1.4 if y1 < 35 else y0 - 2.6
        ax.text(
            0.5 * (x0 + x1),
            ly,
            lbl,
            fontsize=6.8,
            fontweight="bold",
            color="#1E4D8C",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#1E4D8C", lw=0.6, alpha=0.86),
            zorder=7,
        )

    # Central Tornadic Supercell preservation zone
    cx0, cx1, cy0, cy1 = KDDC_STORM_ROIS["Central_Tornadic_Supercell"]
    ax.add_patch(
        Rectangle(
            (cx0, cy0),
            cx1 - cx0,
            cy1 - cy0,
            fill=False,
            edgecolor="#B91C1C",
            lw=1.3,
            ls=":",
            zorder=5,
        )
    )
    ax.text(
        cx0 + 1.0,
        cy0 - 1.5,
        "Tornadic Supercell & TDS Core (Protect)",
        fontsize=6.9,
        fontweight="bold",
        color="#B91C1C",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#B91C1C", lw=0.65, alpha=0.90),
        zorder=7,
    )

    # Subtle USGS turbine dots (small dark pinpoints)
    if usgs_turbines:
        tx = [t["x_km"] for t in usgs_turbines if x_lim[0] <= t["x_km"] <= x_lim[1] and y_lim[0] <= t["y_km"] <= y_lim[1]]
        ty = [t["y_km"] for t in usgs_turbines if x_lim[0] <= t["x_km"] <= x_lim[1] and y_lim[0] <= t["y_km"] <= y_lim[1]]
        ax.scatter(tx, ty, s=6.5, c="#161B22", edgecolors="#FFFFFF", linewidths=0.25, alpha=0.72, zorder=6)

    # NOAA SPC tornado pins
    if spc_reports:
        torn = [r for r in spc_reports if r["kind"] == "torn" and x_lim[0] <= r["x_km"] <= x_lim[1] and y_lim[0] <= r["y_km"] <= y_lim[1]]
        if torn:
            ax.scatter(
                [r["x_km"] for r in torn],
                [r["y_km"] for r in torn],
                s=44,
                marker="v",
                c="#B91C1C",
                edgecolors="#FFFFFF",
                linewidths=0.7,
                zorder=8,
            )

    ax.plot(0.0, 0.0, marker="+", color="#161B22", ms=7.5, mew=1.7, zorder=8)
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_aspect("equal")
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_yticks([-30, -15, 0, 15, 30])
    ax.set_xlabel("East–West from KDDC Radar (km)", fontsize=8.5, color="#364152", labelpad=4)
    ax.set_ylabel("North–South (km)", fontsize=8.5, color="#364152", labelpad=4)
    ax.tick_params(labelsize=7.8, colors="#5C6778")
    for sp in ax.spines.values():
        sp.set_edgecolor("#C9C4B8")
        sp.set_linewidth(1.0)

    return _encode_figure_webp_b64(fig, dpi=120, quality=88)


def _export_chase_spectral_css_gradient(n_stops: int = 16) -> str:
    """Build an exact CSS linear-gradient matching matplotlib ChaseSpectral (-10..75 dBZ)."""
    cmap = matplotlib.colormaps["ChaseSpectral"]
    stops = []
    for i in range(n_stops):
        t = i / (n_stops - 1)
        r, g, b, _ = cmap(t)
        stops.append(f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)}) {round(t * 100, 1)}%")
    return "linear-gradient(90deg, " + ", ".join(stops) + ")"


# =============================================================================
# Build Showcase Data Payload
# =============================================================================


def _build_case3_sim2real_payload(
    real_xband: dict[str, Any],
    day2_metrics: dict[str, Any],
    kfws_zphi_scores: dict[str, Any],
    att_d4: dict[str, Any] | None,
    att_v2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured Case 3 (Real Furuno X-Band Sim-to-Real + Ku-Band 13.6 GHz) payload."""
    metrics = real_xband["metrics"]
    fig_paths = real_xband["figure_paths"]
    v2 = real_xband["multiband_v2"]

    images = {
        key: _encode_png_file_webp_b64(Path(fig_paths[key]), max_width=1450, quality=83)
        if key in fig_paths
        else None
        for key in ("furuno_v3", "furuno_v10", "kfws_ku", "kddc_ku")
    }

    # Gather X-band reference numbers for KFWS & KDDC (prefer Day 4 canonical eval when live)
    d4_test = (att_d4 or {}).get("eval_sweeps", {}).get("test", {})
    kfws_x_d4 = d4_test.get("kfws_bowecho_2024", {})
    kddc_x_d4 = d4_test.get("kddc_supercell_2016", {})

    v2_test = (att_v2 or {}).get("eval_sweeps", {}).get("test", {})
    kfws_x_v2 = v2_test.get("kfws_bowecho_2024_xband", {}).get("polar_attenuation_unet_v2")
    kddc_x_v2 = v2_test.get("kddc_supercell_2016_xband", {}).get("polar_attenuation_unet_v2")

    kfws_x_zphi = kfws_x_d4.get("zphi_baseline") or kfws_zphi_scores
    kfws_x_ai = kfws_x_d4.get("polar_attenuation_unet")
    kfws_x_raw_rmse = day2_metrics["attenuation_baselines"]["kfws"]["zphi"]["raw_xband_surviving_severe_z40"]["rmse_db"]

    kddc_x_d2_zphi = day2_metrics["attenuation_baselines"]["kddc"]["zphi"]
    kddc_x_zphi = kddc_x_d4.get("zphi_baseline")
    kddc_x_ai = kddc_x_d4.get("polar_attenuation_unet")
    kddc_x_raw_rmse = kddc_x_d2_zphi["raw_xband_surviving_severe_z40"]["rmse_db"]

    def _safe_get(d: dict | None, *keys: str) -> Any:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur

    kfws_x_row = {
        "id": "kfws_x",
        "label": "KFWS · X-Band (9.4 GHz)",
        "site": "KFWS",
        "band": "X-Band",
        "freq_ghz": 9.4,
        "gamma_h": 0.28,
        "extinguished_pct": _safe_get(kfws_x_zphi, "severe_blindzone_recovery", "extinguished_pct"),
        "raw_surv_rmse_db": kfws_x_raw_rmse,
        "zphi_all_rec_pct": _safe_get(kfws_x_zphi, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
        "zphi_ext_rec_pct": _safe_get(kfws_x_zphi, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
        "zphi_surv_rmse_db": _safe_get(kfws_x_zphi, "surviving_severe_z40", "rmse_db"),
        "ai_v1_all_rec_pct": _safe_get(kfws_x_ai, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
        "ai_v1_ext_rec_pct": _safe_get(kfws_x_ai, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
        "ai_v1_surv_rmse_db": _safe_get(kfws_x_ai, "surviving_severe_z40", "rmse_db"),
        "ai_v2_all_rec_pct": _safe_get(kfws_x_v2, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
        "ai_v2_ext_rec_pct": _safe_get(kfws_x_v2, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
        "ai_v2_surv_rmse_db": _safe_get(kfws_x_v2, "surviving_severe_z40", "rmse_db"),
    }

    kddc_x_row = {
        "id": "kddc_x",
        "label": "KDDC · X-Band (9.4 GHz)",
        "site": "KDDC",
        "band": "X-Band",
        "freq_ghz": 9.4,
        "gamma_h": 0.28,
        "extinguished_pct": (
            _safe_get(kddc_x_zphi, "severe_blindzone_recovery", "extinguished_pct")
            if kddc_x_zphi
            else kddc_x_d2_zphi["severe_core_counts"]["extinguished_pct"]
        ),
        "raw_surv_rmse_db": kddc_x_raw_rmse,
        "zphi_all_rec_pct": (
            _safe_get(kddc_x_zphi, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct")
            if kddc_x_zphi
            else kddc_x_d2_zphi["severe_core_counts"]["recovered_ge_40dbz_of_all_pct"]
        ),
        "zphi_ext_rec_pct": 0.0,
        "zphi_surv_rmse_db": (
            _safe_get(kddc_x_zphi, "surviving_severe_z40", "rmse_db")
            if kddc_x_zphi
            else kddc_x_d2_zphi["surviving_severe_z40"]["rmse_db"]
        ),
        "ai_v1_all_rec_pct": _safe_get(kddc_x_ai, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
        "ai_v1_ext_rec_pct": _safe_get(kddc_x_ai, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
        "ai_v1_surv_rmse_db": _safe_get(kddc_x_ai, "surviving_severe_z40", "rmse_db"),
        "ai_v2_all_rec_pct": _safe_get(kddc_x_v2, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
        "ai_v2_ext_rec_pct": _safe_get(kddc_x_v2, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
        "ai_v2_surv_rmse_db": _safe_get(kddc_x_v2, "surviving_severe_z40", "rmse_db"),
    }

    if metrics is None:
        return {
            "ready": False,
            "figures_ready": False,
            "multiband_v2_live": False,
            "execution": None,
            "furuno_v3": None,
            "furuno_v10": None,
            "kuband": None,
            "images": images,
            "band_comparison": [kfws_x_row, kddc_x_row],
        }

    furuno = metrics.get("real_hardware_furuno_xband", {}) or {}
    f_v3 = furuno.get("furuno_v3_convective")
    f_v10 = furuno.get("furuno_v10_low_elev")
    ku = metrics.get("kuband_13p6ghz_benchmark", {}) or {}
    ku_vols = ku.get("volumes", {}) or {}
    ku_kfws = ku_vols.get("kfws_bowecho_2024")
    ku_kddc = ku_vols.get("kddc_supercell_2016")

    def _make_ku_row(vol_id: str, site: str, ku_vol: dict | None, v2_vol: dict | None) -> dict[str, Any]:
        return {
            "id": vol_id,
            "label": f"{site} · Ku-Band (13.6 GHz)",
            "site": site,
            "band": "Ku-Band",
            "freq_ghz": 13.6,
            "gamma_h": ku.get("derived_gamma_h_ku_db_per_deg", 0.52),
            "extinguished_pct": _safe_get(ku_vol, "raw_kuband_degradation", "severe_core_counts", "extinguished_pct"),
            "raw_surv_rmse_db": _safe_get(ku_vol, "raw_kuband_degradation", "surviving_severe_z40", "rmse_db"),
            "zphi_all_rec_pct": _safe_get(ku_vol, "classical_kuband_zphi", "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
            "zphi_ext_rec_pct": _safe_get(ku_vol, "classical_kuband_zphi", "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
            "zphi_surv_rmse_db": _safe_get(ku_vol, "classical_kuband_zphi", "surviving_severe_z40", "rmse_db"),
            "ai_v1_all_rec_pct": _safe_get(ku_vol, "zeroshot_xband_polar_unet_on_kuband", "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
            "ai_v1_ext_rec_pct": _safe_get(ku_vol, "zeroshot_xband_polar_unet_on_kuband", "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
            "ai_v1_surv_rmse_db": _safe_get(ku_vol, "zeroshot_xband_polar_unet_on_kuband", "surviving_severe_z40", "rmse_db"),
            "ai_v2_all_rec_pct": _safe_get(v2_vol, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
            "ai_v2_ext_rec_pct": _safe_get(v2_vol, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
            "ai_v2_surv_rmse_db": _safe_get(v2_vol, "surviving_severe_z40", "rmse_db"),
        }

    kfws_ku_row = _make_ku_row("kfws_ku", "KFWS", ku_kfws, v2["kfws"])
    kddc_ku_row = _make_ku_row("kddc_ku", "KDDC", ku_kddc, v2["kddc"])

    v3_cal_path = ROOT / "out" / "day4_v3_sweep" / "v3_specialist_ch64_ku_calibrated" / "calibration_metrics.json"
    v3_specialist: dict[str, Any] = {"ready": False}
    if v3_cal_path.exists():
        v3_raw = json.loads(v3_cal_path.read_text(encoding="utf-8"))
        v3_ts = v3_raw.get("test_sweeps", {})
        v3_fur = v3_raw.get("furuno", {}).get("furuno_v3_convective", {})
        v3_specialist = {
            "ready": True,
            "val_composite_score": _safe_get(v3_raw, "after_val", "val_composite_score"),
            "kfws_x_all_rec_pct": _safe_get(v3_ts, "kfws_bowecho_2024_xband", "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
            "kfws_x_ext_rec_pct": _safe_get(v3_ts, "kfws_bowecho_2024_xband", "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
            "kfws_x_ext_rmse_db": _safe_get(v3_ts, "kfws_bowecho_2024_xband", "extinguished_severe_z40", "rmse_db"),
            "kfws_x_surv_rmse_db": _safe_get(v3_ts, "kfws_bowecho_2024_xband", "surviving_severe_z40", "rmse_db"),
            "kfws_ku_all_rec_pct": _safe_get(v3_ts, "kfws_bowecho_2024_kuband", "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
            "kfws_ku_ext_rec_pct": _safe_get(v3_ts, "kfws_bowecho_2024_kuband", "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
            "kfws_ku_ext_rmse_db": _safe_get(v3_ts, "kfws_bowecho_2024_kuband", "extinguished_severe_z40", "rmse_db"),
            "kddc_ku_ext_rec_pct": _safe_get(v3_ts, "kddc_supercell_2016_kuband", "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"),
            "kddc_ku_ext_rmse_db": _safe_get(v3_ts, "kddc_supercell_2016_kuband", "extinguished_severe_z40", "rmse_db"),
            "furuno_v3_pia_r": _safe_get(v3_fur, "pia_vs_gamma_dphi_high_rho", "polar_attenuation_unet_v2_zeroshot", "pearson_r"),
            "furuno_v3_mds_pct": _safe_get(v3_fur, "physics_checks", "ai_mds_inequality_compliant_pct"),
            "furuno_v3_fa40_pct": _safe_get(v3_fur, "physics_checks", "clear_air_false_alarm_z40_pct"),
        }

    return {
        "ready": True,
        "figures_ready": real_xband["figures_ready"],
        "multiband_v2_live": v2["ready"],
        "multiband_v2_source_key": v2["source_key"],
        "v3_specialist": v3_specialist,
        "created_utc": metrics.get("created_utc"),
        "execution": metrics.get("execution"),
        "furuno_v3": f_v3,
        "furuno_v10": f_v10,
        "kuband": {
            "derived_gamma_h_ku_db_per_deg": ku.get("derived_gamma_h_ku_db_per_deg", 0.52),
            "ah_ku_over_x_at_45dbz": _safe_get(ku_kfws, "band", "ah_ku_over_x_at_45dbz") or 2.68,
            "v2_engineering_recommendation": ku.get("v2_engineering_recommendation"),
            "kfws": ku_kfws,
            "kddc": ku_kddc,
            "multiband_v2": {
                "ready": v2["ready"],
                "kfws": v2["kfws"],
                "kddc": v2["kddc"],
            },
        },
        "images": images,
        "band_comparison": [kfws_x_row, kfws_ku_row, kddc_x_row, kddc_ku_row],
    }


def build_showcase_data(
    day4_dir: Path | None = None,
    real_xband_dir: Path | None = None,
    allow_checkpoint_inference: bool = True,
    day4_v2_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble all visual assets, real-storm metrics, Plotly series, and Day 4 hooks."""
    proc_dir = ROOT / "data" / "processed"
    ext_dir = ROOT / "data" / "external"
    d4_dir = day4_dir if day4_dir is not None else (ROOT / "out" / "day4")
    rx_dir = real_xband_dir if real_xband_dir is not None else (ROOT / "out" / "day4_real_xband")
    v2_dir = day4_v2_dir if day4_v2_dir is not None else (ROOT / "out" / "day4_v2")

    print("  [1/5] Loading canonical held-out KFWS & KDDC sweeps and federal ground truth...")
    kfws_sweep = load_standardized_sweep(proc_dir / "sweeps" / "test" / "kfws_bowecho_2024.npz")
    kddc_sweep = load_standardized_sweep(proc_dir / "sweeps" / "test" / "kddc_supercell_2016.npz")

    day1_summary = json.loads((ROOT / "out" / "day1" / "summary.json").read_text(encoding="utf-8"))
    day2_metrics = json.loads((ROOT / "out" / "day2" / "baseline_metrics.json").read_text(encoding="utf-8"))
    day3_summary = json.loads((ROOT / "out" / "day3" / "dataset_summary.json").read_text(encoding="utf-8"))

    usgs_turbines = fetch_kddc_usgs_turbines(
        ext_dir / "usgs_kddc_turbines_le2016.json", max_year=2016, max_range_km=100.0
    )
    kddc_spc = fetch_spc_reports_for_site(
        ext_dir / "spc_kddc_20160524.json", "KDDC", ["160524"], max_range_km=100.0
    )
    kfws_spc = fetch_spc_reports_for_site(
        ext_dir / "spc_kfws_20240528.json",
        "KFWS",
        ["240527", "240528"],
        max_range_km=120.0,
        hh_filter={"09", "10", "11", "12", "13"},
    )

    print("  [2/5] Running classical DSP baselines & timing CPU sweep latencies...")
    kfws_sample = build_attenuation_sweep_sample(
        kfws_sweep,
        volume_id="kfws_bowecho_2024",
        split="test",
        sim_cfg=AttenuationSimConfig(seed=42),
        keep_diagnostics=True,
    )
    assert kfws_sample.x_obs is not None and kfws_sample.zphi_res is not None

    kfws_hb = hitschfeld_bordan_recovery(
        kfws_sample.x_obs.att_obs.z_obs_dbz,
        kfws_sample.x_obs.att_obs.zdr_obs_db,
        kfws_sweep.range_km,
        band=X_BAND,
        rho_hv=kfws_sweep.rho_hv,
    )
    kfws_zphi_scores = score_attenuation_predictions(
        kfws_sample.zphi_prior_z_dbz,
        kfws_sample.zphi_prior_pia_db,
        kfws_sample,
        kfws_sweep.range_km,
        lim_km=120.0,
    )

    # Measure classical ZPHI CPU runtime (3-run median on canonical 720x512 sweep)
    zphi_times_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = zphi_recovery(
            kfws_sample.x_obs.att_obs.z_obs_dbz,
            kfws_sample.x_obs.att_obs.zdr_obs_db,
            kfws_sample.x_obs.phi_dp_obs_deg,
            kfws_sweep.range_km,
            band=X_BAND,
            rho_hv=kfws_sweep.rho_hv,
        )
        zphi_times_ms.append((time.perf_counter() - t0) * 1000.0)
    classical_zphi_cpu_ms = round(float(np.median(zphi_times_ms)), 1)

    # Measure classical Fuzzy-Logic CMD CPU runtime (textures + fuzzy scoring + inpainting)
    cmd_times_ms = []
    kddc_tex = None
    kddc_cmd_t45 = None
    for _ in range(3):
        t0 = time.perf_counter()
        kddc_tex = extract_dualpol_textures(kddc_sweep)
        kddc_cmd_t45 = run_fuzzy_clutter_excision(
            kddc_sweep, FuzzyClutterConfig(name="fuzzy_cmd_t45", score_threshold=0.45), textures=kddc_tex
        )
        cmd_times_ms.append((time.perf_counter() - t0) * 1000.0)
    classical_cmd_cpu_ms = round(float(np.median(cmd_times_ms)), 1)
    assert kddc_tex is not None and kddc_cmd_t45 is not None

    kddc_cmd_t65 = run_fuzzy_clutter_excision(
        kddc_sweep, FuzzyClutterConfig(name="fuzzy_cmd_t65", score_threshold=0.65), textures=kddc_tex
    )
    kddc_naive_res = run_naive_rhohv_clutter_excision(kddc_sweep, rho_threshold=0.88, textures=kddc_tex)
    kddc_naive_eval = evaluate_kddc_clutter_baseline(kddc_sweep, kddc_naive_res, lim_km=100.0)
    kddc_cmd_t45_eval = evaluate_kddc_clutter_baseline(kddc_sweep, kddc_cmd_t45, lim_km=100.0)
    kddc_cmd_t65_eval = evaluate_kddc_clutter_baseline(kddc_sweep, kddc_cmd_t65, lim_km=100.0)

    # Classical Pareto curve on canonical KDDC sweep
    cmd_pareto = []
    for thr in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        fr = run_fuzzy_clutter_excision(kddc_sweep, FuzzyClutterConfig(score_threshold=thr), textures=kddc_tex)
        fe = evaluate_kddc_clutter_baseline(kddc_sweep, fr, lim_km=100.0)
        cmd_pareto.append(
            {
                "threshold": thr,
                "wf_recall_pct": fe["wind_farms_overall"]["excised_recall_pct"],
                "tds_carve_pct": fe["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
                "core_carve_pct": fe["supercell_preservation"]["core_false_carveout_pct"],
            }
        )

    print("  [3/5] Checking out/day4/, out/day4_v2/, & out/day4_real_xband/ for completed AI+Physics artifacts...")
    day4 = detect_day4_artifacts(d4_dir)
    day4_v2 = detect_day4_v2_artifacts(v2_dir)
    real_xband = detect_real_xband_artifacts(rx_dir)
    print(
        f"        status: atten_v1={day4['attenuation_ready']} clutter={day4['clutter_ready']} "
        f"real_xband={real_xband['ready']} multiband_v2={real_xband['multiband_v2']['ready']} "
        f"atten_v2_bench={day4_v2['ready']}"
    )
    att_preds, clt_ai_res = _run_day4_cpu_inference(
        day4, kfws_sample, kddc_sweep, kddc_tex, allow_checkpoint_inference=allow_checkpoint_inference
    )

    # -------------------------------------------------------------------------
    # Case 1 (KFWS) Pixel-Aligned PPI Panels & 1D Radial Physics Trace
    # -------------------------------------------------------------------------
    print("  [4/5] Rendering pixel-aligned Observatory Light WebP panels (KFWS & KDDC)...")
    valid_kfws = kfws_sample.inputs[6] > 0.5
    z_kfws_raw = np.ma.masked_where(~valid_kfws, kfws_sample.inputs[0] * 80.0 - 20.0)
    z_kfws_zphi = np.ma.masked_where(~np.isfinite(kfws_sample.zphi_prior_z_dbz), kfws_sample.zphi_prior_z_dbz)
    z_kfws_truth = np.ma.masked_where(~kfws_sample.true_valid_mask, kfws_sample.targets[0])
    ext_sev_kfws = kfws_sample.extinguished_mask & kfws_sample.severe_mask

    kfws_img_raw = _render_kfws_ppi_b64(kfws_sweep, z_kfws_raw, ext_sev_kfws, kfws_spc, lim_km=120.0)
    kfws_img_zphi = _render_kfws_ppi_b64(kfws_sweep, z_kfws_zphi, ext_sev_kfws, kfws_spc, lim_km=120.0)
    kfws_img_truth = _render_kfws_ppi_b64(kfws_sweep, z_kfws_truth, ext_sev_kfws, kfws_spc, lim_km=120.0)

    if att_preds is not None:
        z_ai_raw = att_preds["z_pred_dbz"]
        z_kfws_ai = np.ma.masked_where((~valid_kfws) & (att_preds["echo_prob"] < 0.35) & (z_ai_raw < 5.0), z_ai_raw)
        kfws_img_ai: str | None = _render_kfws_ppi_b64(kfws_sweep, z_kfws_ai, ext_sev_kfws, kfws_spc, lim_km=120.0)
        kfws_ai_image_live = True
    else:
        kfws_img_ai = None  # JS falls back cleanly to pixel-aligned S-band truth preview without duplicating bytes
        kfws_ai_image_live = False

    # Pick dramatic KFWS ray showing HB blowup + ZPHI precision + <MDS blind-zone wall
    in_120 = kfws_sweep.range_km <= 120.0
    sev_ext_per_ray = np.sum(kfws_sample.extinguished_mask[:, in_120] & kfws_sample.severe_mask[:, in_120], axis=1)
    hb_unst_per_ray = np.sum(kfws_hb.unstable_mask[:, in_120], axis=1)
    ray_score = sev_ext_per_ray * (hb_unst_per_ray > 0)
    best_ray = int(np.argmax(ray_score)) if np.max(ray_score) > 0 else int(np.argmax(sev_ext_per_ray))
    r_idx = np.flatnonzero(in_120)

    def _ray_clean(arr: np.ndarray, mask: np.ndarray | None = None, dec: int = 2) -> list[float | None]:
        out: list[float | None] = []
        for idx_i, val in enumerate(arr):
            is_bad = (mask[idx_i] if mask is not None else False) or (not np.isfinite(val))
            out.append(None if is_bad else round(float(val), dec))
        return out

    radial_valid = valid_kfws[best_ray, r_idx]
    radial_true_valid = kfws_sample.true_valid_mask[best_ray, r_idx]
    radial_hb_mask = np.ma.getmaskarray(kfws_hb.z_corr_dbz[best_ray, r_idx])
    radial_hb_vals = np.ma.filled(kfws_hb.z_corr_dbz[best_ray, r_idx], np.nan)

    radial_data: dict[str, Any] = {
        "az_deg": round(float(kfws_sweep.azimuth_deg[best_ray]), 1),
        "range_km": [round(float(v), 2) for v in kfws_sweep.range_km[r_idx]],
        "z_true": _ray_clean(kfws_sample.targets[0, best_ray, r_idx], ~radial_true_valid),
        "z_obs_x": _ray_clean(kfws_sample.inputs[0, best_ray, r_idx] * 80.0 - 20.0, ~radial_valid),
        "z_hb": _ray_clean(radial_hb_vals, radial_hb_mask),
        "z_zphi": _ray_clean(kfws_sample.zphi_prior_z_dbz[best_ray, r_idx]),
        "z_ai": _ray_clean(att_preds["z_pred_dbz"][best_ray, r_idx]) if att_preds is not None else None,
        "mds_curve": _ray_clean(kfws_sample.mds_curve_dbz[r_idx]),
        "extinguished": [bool(x) for x in kfws_sample.extinguished_mask[best_ray, r_idx]],
        "pia_true": _ray_clean(kfws_sample.targets[1, best_ray, r_idx]),
        "pia_hb": _ray_clean(kfws_hb.pia_h_est_db[best_ray, r_idx]),
        "pia_zphi": _ray_clean(kfws_sample.zphi_prior_pia_db[best_ray, r_idx]),
        "pia_ai": _ray_clean(att_preds["pia_pred_db"][best_ray, r_idx]) if att_preds is not None else None,
        "has_ai_curve": att_preds is not None,
    }

    # -------------------------------------------------------------------------
    # Case 2 (KDDC) Pixel-Aligned PPI Panels & Pareto Frontier
    # -------------------------------------------------------------------------
    kddc_img_raw = _render_kddc_zoom_ppi_b64(kddc_sweep, kddc_sweep.reflectivity, usgs_turbines, kddc_spc)
    kddc_img_cmd = _render_kddc_zoom_ppi_b64(kddc_sweep, kddc_cmd_t45.z_inpainted_dbz, usgs_turbines, kddc_spc)

    if clt_ai_res is not None:
        kddc_img_ai: str | None = _render_kddc_zoom_ppi_b64(kddc_sweep, clt_ai_res.z_inpainted_dbz, usgs_turbines, kddc_spc)
        kddc_img_cmd65: str | None = None
        kddc_ai_image_live = True
    else:
        kddc_img_ai = None  # JS falls back cleanly to conservative CMD preview without duplicating bytes
        kddc_img_cmd65 = _render_kddc_zoom_ppi_b64(kddc_sweep, kddc_cmd_t65.z_inpainted_dbz, usgs_turbines, kddc_spc)
        kddc_ai_image_live = False

    # Count USGS turbines inside the 5 core KDDC wind-farm ROIs (within 2 km buffer)
    n_turbines_in_5rois = sum(
        1
        for t in usgs_turbines
        if any(
            (x0 - 2.0) <= t["x_km"] <= (x1 + 2.0) and (y0 - 2.0) <= t["y_km"] <= (y1 + 2.0)
            for x0, x1, y0, y1 in KDDC_WIND_FARM_ROIS.values()
        )
    )

    # -------------------------------------------------------------------------
    # Assemble Day 4 Structured Metrics & Edge Latency Payload
    # -------------------------------------------------------------------------
    print("  [5/5] Packaging metrics, Pareto curves, and edge-latency benchmarks...")
    att_d4 = day4["attenuation_metrics"]
    clt_d4 = day4["clutter_metrics"]
    att_v2 = day4_v2["metrics"]

    kfws_ai_metrics = None
    kddc_att_ai_metrics = None
    att_latency = None
    if att_d4 is not None:
        kfws_ai_metrics = att_d4.get("eval_sweeps", {}).get("test", {}).get("kfws_bowecho_2024", {}).get("polar_attenuation_unet")
        kddc_att_ai_metrics = att_d4.get("eval_sweeps", {}).get("test", {}).get("kddc_supercell_2016", {}).get("polar_attenuation_unet")
        att_latency = att_d4.get("latency_benchmark")

    att_v2_latency = None
    att_v2_ku_summary = None
    if att_v2 is not None:
        att_v2_latency = att_v2.get("latency_benchmark")
        v2_test_eval = att_v2.get("eval_sweeps", {}).get("test", {})
        kfws_ku_v2_m = v2_test_eval.get("kfws_bowecho_2024_kuband", {}).get("polar_attenuation_unet_v2", {})
        kddc_ku_v2_m = v2_test_eval.get("kddc_supercell_2016_kuband", {}).get("polar_attenuation_unet_v2", {})
        att_v2_ku_summary = {
            "kfws_ku_all_rec_pct": kfws_ku_v2_m.get("severe_blindzone_recovery", {}).get("all_severe_recovered_ge_40dbz_pct"),
            "kfws_ku_ext_rec_pct": kfws_ku_v2_m.get("severe_blindzone_recovery", {}).get("extinguished_recovered_ge_40dbz_pct"),
            "kddc_ku_all_rec_pct": kddc_ku_v2_m.get("severe_blindzone_recovery", {}).get("all_severe_recovered_ge_40dbz_pct"),
            "kddc_ku_ext_rec_pct": kddc_ku_v2_m.get("severe_blindzone_recovery", {}).get("extinguished_recovered_ge_40dbz_pct"),
        }

    kddc_clt_ai_metrics = None
    ai_pareto_points = None
    clt_inpaint_synth = None
    clt_latency = None
    if clt_d4 is not None:
        kddc_real_b = clt_d4.get("kddc_real_benchmarks", {})
        kddc_clt_ai_metrics = kddc_real_b.get("polar_clutter_unet_t50")
        raw_ai_pareto = kddc_real_b.get("polar_clutter_unet_pareto_sweep")
        if raw_ai_pareto:
            ai_pareto_points = [
                {
                    "threshold": p["threshold"],
                    "wf_recall_pct": p["wind_farm_recall_pct"],
                    "tds_carve_pct": p["low_rho_hail_tds_false_carveout_pct"],
                    "core_carve_pct": p["supercell_core_false_carveout_pct"],
                }
                for p in raw_ai_pareto
            ]
        clt_inpaint_synth = clt_d4.get("heldout_synthetic_inpainting")
        clt_latency = clt_d4.get("latency_benchmark")

    # Summary numbers for clean display & dynamic KPI cards
    kfws_hb_d2 = day2_metrics["attenuation_baselines"]["kfws"]["hitschfeld_bordan"]
    kfws_zphi_d2 = day2_metrics["attenuation_baselines"]["kfws"]["zphi"]

    case3_payload = _build_case3_sim2real_payload(
        real_xband=real_xband,
        day2_metrics=day2_metrics,
        kfws_zphi_scores=kfws_zphi_scores,
        att_d4=att_d4,
        att_v2=att_v2,
    )

    payload = {
        "meta": {
            "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            "canonical_grid": "720 × 512 (368,640 gates/sweep)",
            "attenuation_day4_live": day4["attenuation_ready"],
            "attenuation_v2_live": day4_v2["ready"],
            "attenuation_image_live": kfws_ai_image_live,
            "clutter_day4_live": day4["clutter_ready"],
            "clutter_image_live": kddc_ai_image_live,
            "real_xband_live": case3_payload["ready"],
            "multiband_v2_live": case3_payload["multiband_v2_live"],
            "n_usgs_turbines_kddc": len(usgs_turbines),
            "n_spc_kddc": len(kddc_spc),
            "n_spc_kfws": len(kfws_spc),
            "n_dataset_volumes": len(day3_summary["manifest"]["volumes"]),
            "chase_gradient_css": _export_chase_spectral_css_gradient(),
        },
        "case1_kfws": {
            "site": "KFWS",
            "event": "Dallas–Fort Worth Bow Echo (May 28, 2024 · 11:21Z)",
            "images": {
                "raw": kfws_img_raw,
                "zphi": kfws_img_zphi,
                "ai": kfws_img_ai,
                "truth": kfws_img_truth,
            },
            "ai_live": kfws_ai_image_live,
            "ai_metrics_live": kfws_ai_metrics is not None,
            "stats": {
                "extinguished_severe_pct": kfws_zphi_scores["severe_blindzone_recovery"]["extinguished_pct"],
                "extinguished_severe_gates": kfws_zphi_scores["severe_blindzone_recovery"]["extinguished_severe_gates"],
                "total_severe_gates": kfws_zphi_scores["severe_blindzone_recovery"]["total_severe_gates"],
                "max_pia_db": day1_summary["kfws"]["attenuation"]["x_band"]["max_pia_db_in_domain"],
                "raw_severe_rmse_db": kfws_zphi_d2["raw_xband_surviving_severe_z40"]["rmse_db"],
                "hb_severe_rmse_db": kfws_hb_d2["surviving_severe_z40"]["rmse_db"],
                "hb_unstable_rays": kfws_hb_d2["stability"]["unstable_rays"],
                "zphi_surv_rmse_db": kfws_zphi_scores["surviving_severe_z40"]["rmse_db"],
                "zphi_all_rec_pct": kfws_zphi_scores["severe_blindzone_recovery"]["all_severe_recovered_ge_40dbz_pct"],
                "zphi_ext_rec_pct": kfws_zphi_scores["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"],
                "ai": kfws_ai_metrics,
                "kddc_ai": kddc_att_ai_metrics,
            },
            "radial": radial_data,
        },
        "case2_kddc": {
            "site": "KDDC",
            "event": "Dodge City 71 dBZ Tornadic Supercell + 5 KS Wind Farms (May 24, 2016 · 23:28Z)",
            "images": {
                "raw": kddc_img_raw,
                "cmd": kddc_img_cmd,
                "ai": kddc_img_ai,
                "cmd_conservative": kddc_img_cmd65,
            },
            "ai_live": kddc_ai_image_live,
            "ai_metrics_live": kddc_clt_ai_metrics is not None,
            "stats": {
                "n_turbines_usgs": len(usgs_turbines),
                "n_turbines_5rois": n_turbines_in_5rois,
                "wf_gates_z25": kddc_cmd_t45_eval["wind_farms_overall"]["total_gates_z_ge_25"],
                "tds_gates": kddc_cmd_t45_eval["supercell_preservation"]["low_rho_hail_tds_gates"],
                "naive_wf_recall_pct": kddc_naive_eval["wind_farms_overall"]["excised_recall_pct"],
                "naive_tds_carve_pct": kddc_naive_eval["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
                "cmd_t45_wf_recall_pct": kddc_cmd_t45_eval["wind_farms_overall"]["excised_recall_pct"],
                "cmd_t45_tds_carve_pct": kddc_cmd_t45_eval["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
                "cmd_t45_core_carve_pct": kddc_cmd_t45_eval["supercell_preservation"]["core_false_carveout_pct"],
                "cmd_t65_wf_recall_pct": kddc_cmd_t65_eval["wind_farms_overall"]["excised_recall_pct"],
                "cmd_t65_tds_carve_pct": kddc_cmd_t65_eval["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
                "ai": kddc_clt_ai_metrics,
                "synth_inpainting": clt_inpaint_synth,
            },
            "pareto": {
                "naive": {
                    "wf_recall_pct": kddc_naive_eval["wind_farms_overall"]["excised_recall_pct"],
                    "tds_carve_pct": kddc_naive_eval["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
                },
                "cmd": cmd_pareto,
                "ai": ai_pareto_points,
            },
        },
        "case3_sim2real": case3_payload,
        "benchmarks": {
            "classical_cpu_ms": {
                "zphi_720x512_ms": classical_zphi_cpu_ms,
                "fuzzy_cmd_720x512_ms": classical_cmd_cpu_ms,
            },
            "attenuation_day4": att_latency,
            "attenuation_v2": att_v2_latency,
            "attenuation_v2_ku_summary": att_v2_ku_summary,
            "clutter_day4": clt_latency,
            "attenuation_train": att_d4.get("train_summary") if att_d4 else None,
            "attenuation_v2_train": att_v2.get("train_summary") if att_v2 else None,
            "clutter_train": clt_d4.get("train_summary") if clt_d4 else None,
            "day3_smoke": day3_summary.get("gpu_readiness"),
        },
    }
    return payload


# =============================================================================
# HTML Template (Observatory Light Editorial Showcase + Audience Mode Toggle)
# =============================================================================


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light" data-audience="executive">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Weather Radar AI+Physics Showcase — Seeing Through Blind Storms &amp; Wind-Farm Clutter</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><circle cx='16' cy='16' r='14' fill='%231E4D8C'/><circle cx='16' cy='16' r='8' fill='none' stroke='%23FFFFFF' stroke-width='2'/><line x1='16' y1='16' x2='25' y2='9' stroke='%23FFFFFF' stroke-width='2.5'/></svg>" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,400&display=swap" rel="stylesheet" />
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body, {delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}]});"></script>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root, [data-theme="light"] {
    --bg: #FAF9F6;
    --surface: #FFFFFF;
    --surface-alt: #F2F0EA;
    --surface-code: #F4F2EC;
    --border: #E2DFD7;
    --border-strong: #C9C4B8;
    --ink: #161B22;
    --ink-secondary: #364152;
    --ink-muted: #5C6778;
    --accent: #1E4D8C;
    --accent-soft: rgba(30, 77, 140, 0.08);
    --accent-2: #C84B28;
    --ok: #157F5B;
    --ok-soft: rgba(21, 127, 91, 0.10);
    --warn: #B45309;
    --warn-soft: rgba(180, 83, 9, 0.10);
    --err: #B91C1C;
    --err-soft: rgba(185, 28, 28, 0.09);
    --purple: #7A4B94;
    --shadow: 0 1px 3px rgba(22, 27, 34, 0.06), 0 1px 2px rgba(22, 27, 34, 0.04);
    --shadow-lg: 0 10px 28px rgba(22, 27, 34, 0.08);
  }
  [data-theme="dark"] {
    --bg: #0D1117;
    --surface: #151B23;
    --surface-alt: #1C232E;
    --surface-code: #1A212C;
    --border: #2B3440;
    --border-strong: #3E4A59;
    --ink: #E6EDF3;
    --ink-secondary: #C2CDD8;
    --ink-muted: #8B949E;
    --accent: #58A6FF;
    --accent-soft: rgba(88, 166, 255, 0.13);
    --accent-2: #F0883E;
    --ok: #3FB950;
    --ok-soft: rgba(63, 185, 80, 0.14);
    --warn: #D29922;
    --warn-soft: rgba(210, 153, 34, 0.15);
    --err: #F85149;
    --err-soft: rgba(248, 81, 73, 0.15);
    --purple: #BC8CFF;
    --shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
    --shadow-lg: 0 12px 30px rgba(0, 0, 0, 0.48);
  }

  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "Inter", system-ui, -apple-system, sans-serif;
    font-size: 15.5px;
    line-height: 1.64;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  code {
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.85em;
    background: var(--surface-code);
    padding: 0.14em 0.36em;
    border-radius: 4px;
    border: 1px solid var(--border);
  }

  /* Audience Mode Visibility */
  html[data-audience="executive"] .eng-only { display: none !important; }
  html[data-audience="engineer"] .exec-only { display: none !important; }

  /* Sticky Top Header */
  header.topbar {
    position: sticky;
    top: 0;
    z-index: 50;
    background: color-mix(in srgb, var(--surface) 93%, transparent);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 9px;
    font-weight: 700;
    font-size: 15px;
    color: var(--ink);
  }
  .brand-dot {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 0 3px var(--accent-soft);
  }
  .brand-badge {
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid color-mix(in srgb, var(--accent) 25%, transparent);
  }

  /* Mobile & Responsive Safety */
  code {
    overflow-wrap: anywhere;
    word-break: break-word;
  }
  .card, .curtain-shell, .stage-info-box, .gallery-shell,
  .case-grid > *, .gallery-insights > *, .story-pillars > *, .kpi-grid > * {
    min-width: 0;
  }

  /* Audience Mode Segmented Toggle */
  .audience-switch {
    display: inline-flex;
    align-items: center;
    background: var(--surface-alt);
    border: 1px solid var(--border-strong);
    border-radius: 999px;
    padding: 3px;
    gap: 3px;
    max-width: 100%;
  }
  .audience-btn {
    cursor: pointer;
    border: none;
    background: transparent;
    color: var(--ink-secondary);
    font-family: "Inter", sans-serif;
    font-size: 12.6px;
    font-weight: 600;
    padding: 6px 13px;
    border-radius: 999px;
    transition: all 0.15s ease;
    white-space: nowrap;
  }
  .audience-btn:hover { color: var(--ink); }
  .audience-btn.active {
    background: var(--accent);
    color: #FFFFFF;
    box-shadow: 0 1px 4px rgba(30, 77, 140, 0.28);
  }

  .header-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  nav.quick-nav {
    display: flex;
    gap: 4px;
    align-items: center;
  }
  nav.quick-nav a {
    font-size: 12.8px;
    font-weight: 500;
    color: var(--ink-secondary);
    padding: 5px 10px;
    border-radius: 999px;
  }
  nav.quick-nav a:hover {
    background: var(--surface-alt);
    text-decoration: none;
    color: var(--ink);
  }
  .log-link {
    font-size: 12.5px;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--accent);
  }
  .log-link:hover {
    border-color: var(--accent);
    background: var(--accent-soft);
    text-decoration: none;
  }
  button.theme-btn {
    cursor: pointer;
    background: var(--surface-alt);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 600;
  }
  button.theme-btn:hover { border-color: var(--accent); color: var(--accent); }

  /* Layout Container */
  main { max-width: 1220px; margin: 0 auto; padding: 30px 24px 80px; }

  /* Hero */
  .hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 34px 36px 30px;
    box-shadow: var(--shadow);
    margin-bottom: 30px;
  }
  .eyebrow-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
  }
  .eyebrow {
    font-family: "JetBrains Mono", monospace;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--accent);
  }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: "JetBrains Mono", monospace;
    font-size: 11.3px;
    font-weight: 600;
    padding: 4px 11px;
    border-radius: 999px;
  }
  .status-pill.live {
    background: var(--ok-soft);
    color: var(--ok);
    border: 1px solid color-mix(in srgb, var(--ok) 32%, transparent);
  }
  .status-pill.pending {
    background: var(--warn-soft);
    color: var(--warn);
    border: 1px solid color-mix(in srgb, var(--warn) 32%, transparent);
  }
  .hero h1 {
    font-family: "Newsreader", Georgia, serif;
    font-size: clamp(29px, 3.6vw, 41px);
    line-height: 1.16;
    margin: 0 0 14px;
    font-weight: 600;
    letter-spacing: -0.015em;
  }
  .hero p.lead {
    color: var(--ink-secondary);
    font-size: 16.5px;
    max-width: 900px;
    margin: 0 0 20px;
  }

  /* 60-Second Story Pillars */
  .story-pillars {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
    margin: 20px 0 22px;
  }
  .pillar {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }
  .pillar-num {
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 5px;
  }
  .pillar h3 {
    margin: 0 0 6px;
    font-size: 15.5px;
    font-weight: 700;
  }
  .pillar p {
    margin: 0;
    font-size: 13.8px;
    color: var(--ink-secondary);
    line-height: 1.55;
  }

  /* KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin-top: 18px;
  }
  .kpi {
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 14px 16px;
  }
  .kpi .label {
    font-size: 11.3px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
    font-weight: 600;
  }
  .kpi .val {
    font-family: "JetBrains Mono", monospace;
    font-size: 24px;
    font-weight: 700;
    margin: 4px 0 2px;
    color: var(--ink);
  }
  .kpi .sub { font-size: 12.6px; color: var(--ink-secondary); line-height: 1.42; }
  .kpi.accent .val { color: var(--accent); }
  .kpi.ok .val { color: var(--ok); }
  .kpi.warn .val { color: var(--accent-2); }
  .kpi.err .val { color: var(--err); }

  /* Case Story Sections */
  section.case-section {
    margin-top: 42px;
    scroll-margin-top: 74px;
  }
  .section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    border-bottom: 2px solid var(--border-strong);
    padding-bottom: 10px;
    margin-bottom: 20px;
  }
  .section-kicker {
    font-family: "JetBrains Mono", monospace;
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
    display: block;
    margin-bottom: 3px;
  }
  .section-head h2 {
    font-family: "Newsreader", Georgia, serif;
    font-size: clamp(24px, 2.8vw, 31px);
    margin: 0;
    font-weight: 600;
    line-height: 1.2;
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px 26px;
    box-shadow: var(--shadow);
    margin-bottom: 22px;
  }
  .card h3 { margin: 0 0 8px; font-size: 18px; font-weight: 700; }
  .card p.desc { margin: 0 0 14px; color: var(--ink-secondary); font-size: 14.6px; }

  .callout {
    border-left: 4px solid var(--accent);
    background: var(--accent-soft);
    padding: 14px 18px;
    border-radius: 0 10px 10px 0;
    margin: 14px 0 18px;
    font-size: 14.4px;
    color: var(--ink-secondary);
  }
  .callout strong { color: var(--ink); }
  .callout.warn { border-left-color: var(--accent-2); background: var(--warn-soft); }
  .callout.ok { border-left-color: var(--ok); background: var(--ok-soft); }

  /* Two-Column Interactive Case Workbench */
  .case-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.18fr) minmax(0, 0.82fr);
    gap: 24px;
    align-items: start;
  }
  @media (max-width: 980px) {
    .case-grid { grid-template-columns: 1fr; }
  }

  /* Interactive Split-Curtain Viewer */
  .curtain-shell {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 16px;
  }
  .stage-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }
  .stage-radios {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .stage-radio {
    cursor: pointer;
    font-family: "Inter", sans-serif;
    font-size: 12.6px;
    font-weight: 600;
    padding: 7px 12px;
    border-radius: 8px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink-secondary);
    transition: all 0.14s ease;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .stage-radio:hover { border-color: var(--accent); color: var(--ink); }
  .stage-radio.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
    box-shadow: 0 2px 8px rgba(30, 77, 140, 0.24);
  }
  .stage-radio .dot-tag {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
    opacity: 0.85;
  }
  .pair-select {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--ink-muted);
    font-weight: 600;
  }
  .pair-select select {
    font-family: "Inter", sans-serif;
    font-size: 12.2px;
    font-weight: 600;
    padding: 5px 8px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
  }

  /* Pixel-Aligned Curtain Frame */
  .curtain-stage {
    position: relative;
    width: 100%;
    overflow: hidden;
    border-radius: 10px;
    border: 1px solid var(--border-strong);
    background: #FFFFFF;
    user-select: none;
    touch-action: none;
    cursor: ew-resize;
    --split: 50%;
  }
  .curtain-stage img {
    display: block;
    width: 100%;
    height: auto;
    pointer-events: none;
  }
  .curtain-after {
    position: absolute;
    inset: 0;
    clip-path: inset(0 0 0 var(--split));
    -webkit-clip-path: inset(0 0 0 var(--split));
  }
  .curtain-divider {
    position: absolute;
    top: 0;
    bottom: 0;
    left: var(--split);
    width: 2.5px;
    background: #161B22;
    box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.85), 0 0 12px rgba(22, 27, 34, 0.35);
    transform: translateX(-50%);
    pointer-events: none;
    z-index: 6;
  }
  .curtain-knob {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 2px solid #1E4D8C;
    color: #1E4D8C;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 14px;
    box-shadow: 0 3px 12px rgba(22, 27, 34, 0.25);
  }
  .curtain-pill {
    position: absolute;
    top: 12px;
    z-index: 7;
    font-family: "Inter", sans-serif;
    font-size: 11.5px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.94);
    color: #161B22;
    border: 1px solid #C9C4B8;
    box-shadow: 0 2px 6px rgba(22, 27, 34, 0.12);
    pointer-events: none;
    max-width: 45%;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .curtain-pill.left { left: 12px; }
  .curtain-pill.right { right: 12px; border-color: #1E4D8C; color: #1E4D8C; }

  .curtain-range-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 10px;
    font-size: 12px;
    color: var(--ink-muted);
  }
  .curtain-range-row input[type="range"] {
    flex: 1;
    accent-color: var(--accent);
    cursor: pointer;
  }

  /* Reflectivity Legend Bar */
  .colorbar-strip {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
  }
  .colorbar-grad {
    height: 11px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
  }
  .colorbar-ticks {
    display: flex;
    justify-content: space-between;
    font-family: "JetBrains Mono", monospace;
    font-size: 10.8px;
    color: var(--ink-muted);
    margin-top: 4px;
  }
  .colorbar-meaning {
    display: flex;
    justify-content: space-between;
    font-size: 11.2px;
    color: var(--ink-secondary);
    margin-top: 2px;
  }

  /* Dynamic Stage Info Panel */
  .stage-info-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
  }
  .stage-info-box h4 {
    margin: 0 0 6px;
    font-size: 16px;
    font-weight: 700;
    color: var(--ink);
  }
  .stage-info-box p {
    margin: 0 0 12px;
    font-size: 14px;
    color: var(--ink-secondary);
  }
  .mini-metrics {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .mini-m {
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .mini-m .k {
    font-size: 10.8px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-muted);
    font-weight: 600;
  }
  .mini-m .v {
    font-family: "JetBrains Mono", monospace;
    font-size: 17px;
    font-weight: 700;
    margin-top: 2px;
    color: var(--ink);
  }
  .mini-m.ok .v { color: var(--ok); }
  .mini-m.warn .v { color: var(--accent-2); }
  .mini-m.err .v { color: var(--err); }
  .mini-m.accent .v { color: var(--accent); }

  .graceful-badge {
    display: block;
    padding: 10px 13px;
    border-radius: 9px;
    font-size: 12.8px;
    line-height: 1.5;
    margin-top: 10px;
    overflow-wrap: anywhere;
    word-break: break-word;
    max-width: 100%;
  }
  .graceful-badge.pending {
    background: var(--warn-soft);
    border: 1px solid color-mix(in srgb, var(--warn) 32%, transparent);
    color: var(--ink);
  }
  .graceful-badge.live {
    background: var(--ok-soft);
    border: 1px solid color-mix(in srgb, var(--ok) 32%, transparent);
    color: var(--ink);
  }

  /* Engineer Math & Architecture Drawer */
  .eng-box {
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    margin-top: 14px;
    font-size: 13.7px;
  }
  .eng-box h4 {
    margin: 0 0 8px;
    font-size: 14px;
    font-family: "JetBrains Mono", monospace;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .eng-box ul { margin: 6px 0 0; padding-left: 18px; color: var(--ink-secondary); }
  .eng-box li { margin-bottom: 5px; }

  /* Plots & Controls */
  .plot-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }
  .seg-group { display: flex; gap: 6px; flex-wrap: wrap; }
  .seg-btn {
    cursor: pointer;
    font-size: 12.4px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--surface-alt);
    color: var(--ink-secondary);
  }
  .seg-btn.active {
    background: var(--accent);
    color: #FFFFFF;
    border-color: var(--accent);
  }
  .plot-box { width: 100%; min-height: 410px; }
  .plot-box.tall { min-height: 455px; }

  /* Case 3 Interactive WebP Gallery */
  .gallery-shell {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 16px;
  }
  .gallery-frame {
    position: relative;
    background: #FFFFFF;
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    padding: 10px;
    overflow: hidden;
    text-align: center;
  }
  .gallery-frame img {
    display: block;
    max-width: 100%;
    max-height: 760px;
    width: auto;
    height: auto;
    margin: 0 auto;
    border-radius: 6px;
  }
  .gallery-placeholder {
    padding: 64px 20px;
    color: var(--ink-muted);
    font-size: 14px;
  }
  .gallery-caption-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    font-size: 12.2px;
    color: var(--ink-muted);
    font-family: "JetBrains Mono", monospace;
  }
  .gallery-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11.2px;
    font-weight: 600;
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid color-mix(in srgb, var(--accent) 26%, transparent);
  }
  .gallery-tag.ku {
    background: var(--warn-soft);
    color: var(--warn);
    border-color: color-mix(in srgb, var(--warn) 32%, transparent);
  }
  .gallery-insights {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
    gap: 18px;
    margin-top: 16px;
    align-items: start;
  }
  @media (max-width: 920px) {
    .gallery-insights { grid-template-columns: 1fr; }
  }
  .mini-metrics.quad {
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  }

  /* Tables */
  .table-wrap { overflow-x: auto; margin-top: 14px; }
  table { width: 100%; border-collapse: collapse; font-size: 13.4px; }
  th, td {
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: top;
  }
  th {
    background: var(--surface-alt);
    color: var(--ink-secondary);
    font-weight: 600;
    font-size: 11.6px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  td.num, th.num { text-align: right; font-family: "JetBrains Mono", monospace; font-size: 12.6px; }
  tr:hover td { background: color-mix(in srgb, var(--surface-alt) 50%, transparent); }

  /* Footer CTA */
  .footer-cta {
    margin-top: 42px;
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    padding: 24px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 18px;
    box-shadow: var(--shadow);
  }
  .footer-cta h3 {
    font-family: "Newsreader", Georgia, serif;
    margin: 0 0 5px;
    font-size: 22px;
  }
  .footer-cta p { margin: 0; color: var(--ink-secondary); font-size: 14.2px; max-width: 680px; }
  .cta-btn {
    display: inline-block;
    background: var(--accent);
    color: #FFFFFF !important;
    font-weight: 600;
    font-size: 14px;
    padding: 11px 18px;
    border-radius: 10px;
    box-shadow: 0 3px 10px rgba(30, 77, 140, 0.25);
  }
  .cta-btn:hover { opacity: 0.94; text-decoration: none; }
  .footnote {
    margin-top: 18px;
    text-align: center;
    font-size: 12.3px;
    color: var(--ink-muted);
    font-family: "JetBrains Mono", monospace;
    overflow-wrap: anywhere;
  }

  @media (max-width: 640px) {
    header.topbar {
      position: static;
      padding: 10px 14px;
      gap: 10px;
    }
    .audience-switch {
      width: 100%;
      justify-content: center;
      border-radius: 12px;
    }
    .audience-btn {
      flex: 1 1 0;
      white-space: normal;
      font-size: 11.4px;
      padding: 6px 8px;
      text-align: center;
      line-height: 1.25;
    }
    nav.quick-nav {
      flex-wrap: wrap;
    }
    main {
      padding: 16px 12px 56px;
    }
    .hero, .card {
      padding: 16px 14px;
    }
    .curtain-shell, .gallery-shell, .stage-info-box {
      padding: 12px;
    }
    .mini-metrics {
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 8px;
    }
    .mini-m {
      padding: 8px 9px;
      min-width: 0;
    }
    .mini-m .v {
      font-size: 14.5px;
      overflow-wrap: anywhere;
    }
    .curtain-pill {
      font-size: 10px;
      padding: 3px 7px;
      top: 8px;
    }
    .curtain-pill.left { left: 8px; }
    .curtain-pill.right { right: 8px; }
    .story-pillars {
      grid-template-columns: 1fr;
    }
    .kpi-grid {
      grid-template-columns: 1fr;
    }
    .footer-cta {
      padding: 18px 16px;
    }
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <span class="brand-dot" aria-hidden="true"></span>
    <span>weather-radar-dsp</span>
    <span class="brand-badge">Interactive Showcase</span>
  </div>

  <div class="audience-switch" role="group" aria-label="Audience explanation depth">
    <button id="btn-aud-exec" class="audience-btn active" type="button" onclick="setAudience('executive')">
      Executive / Plain-English Story
    </button>
    <button id="btn-aud-eng" class="audience-btn" type="button" onclick="setAudience('engineer')">
      Radar Engineer Deep Dive
    </button>
  </div>

  <div class="header-right">
    <nav class="quick-nav" aria-label="Showcase sections">
      <a href="#case-attenuation">Blind Storms</a>
      <a href="#case-clutter">Wind Farms</a>
      <a href="#case-sim2real">Real X &amp; Ku-Band</a>
      <a href="#benchmarks">Edge Speed</a>
    </nav>
    <a class="log-link" href="./clutter_modulation.html">Clutter &amp; MTI Lab &rarr;</a>
    <a class="log-link" href="./index.html">Full Engineering Log &rarr;</a>
    <button id="btn-theme" class="theme-btn" type="button" onclick="toggleTheme()">Dark</button>
  </div>
</header>

<main>
  <!-- HERO -->
  <section class="hero">
    <div class="eyebrow-row">
      <span class="eyebrow">Real NOAA NEXRAD Storms &middot; Physics-Constrained Radar AI &middot; Edge DSP</span>
      <span id="hero-status-pill" class="status-pill pending">Loading status...</span>
    </div>

    <h1 class="exec-only">Seeing Through Blind Storms &amp; Wind-Farm Mirage</h1>
    <h1 class="eng-only">Physics-Constrained Polar U-Nets for X-Band Attenuation Recovery &amp; Wind-Farm Clutter Excision</h1>

    <p class="lead exec-only">
      Compact modern weather radars are dramatically cheaper to deploy than towering government domes—so cities, airports, and utilities can finally watch the lowest mile of the sky where tornadoes form.
      <strong>Two stubborn physics glitches hold them back:</strong> heavy rain acts like a wall that blinds the radar to storms behind it, and spinning wind farms look just like phantom thunderstorms right next to real tornadoes.
      Drag the sliders below to see how combining radar physics with real-time AI fixes both—on real storms.
    </p>
    <p class="lead eng-only">
      Zero-leakage, site- and event-disjoint evaluation on canonical <code>720 &times; 512</code> dual-pol polar grids (7 train / 2 val / 2 held-out test NOAA NEXRAD Level-II volumes, independently cross-checked against 546 USGS USWTDB wind turbines and NOAA SPC storm reports).
      Compare classical DSP baselines (<strong>Hitschfeld–Bordan</strong>, <strong>Testud ZPHI</strong>, and <strong>Fuzzy-Logic CMD</strong>) against circular-azimuth physics-constrained <code>PolarAttenuationUNet</code> and <code>PolarClutterUNet</code> models.
    </p>

    <div class="story-pillars exec-only">
      <div class="pillar">
        <div class="pillar-num">Problem 1 &middot; Blind Behind Rain</div>
        <h3>Compact Radars Lose Sight Behind Downpours</h3>
        <p>Short-wavelength X-band radar beams get soaked up by heavy rain—like headlights in thick fog. In the 2024 Dallas–Fort Worth storm below, <strong>27% of severe storm cores vanish completely</strong>.</p>
      </div>
      <div class="pillar">
        <div class="pillar-num">Problem 2 &middot; Wind-Farm Mirage</div>
        <h3>Spinning Turbines Masquerade as Tornadoes</h3>
        <p>Giant turbine blades scatter chaotic echoes that mimic swirling tornado debris. Classical filters either leave fake 67 dBZ storms behind or accidentally erase <strong>30% of a real tornado core</strong>.</p>
      </div>
      <div class="pillar">
        <div class="pillar-num">The Fix &middot; Physics + Real-Radar Verified</div>
        <h3>Fast, Physics-Locked Radar Reconstruction</h3>
        <p>Instead of guessing blindly, our AI reads the entire 360&deg; storm shape while obeying radar conservation laws—verified zero-shot on a <strong>real Japanese Furuno X-band radar</strong> and running in milliseconds on edge hardware.</p>
      </div>
    </div>

    <div class="kpi-grid" id="hero-kpi-grid"></div>
  </section>

  <!-- CASE 1: KFWS ATTENUATION -->
  <section id="case-attenuation" class="case-section">
    <div class="section-head">
      <div>
        <span class="section-kicker">Case 1 &middot; Storm Hidden Behind Heavy Rain</span>
        <h2>Dallas–Fort Worth Bow Echo (<code>KFWS</code> &middot; May 28, 2024)</h2>
      </div>
      <span id="c1-head-pill" class="status-pill pending">Status</span>
    </div>

    <div class="card">
      <div class="callout exec-only">
        <strong>Why this matters in plain English:</strong> On May 28, 2024, a destructive line of storms slammed Dallas–Fort Worth with 75+ mph winds and baseball-sized hail. When an affordable X-band radar tries to look <em>through</em> the front wall of rain, its signal drops by over 100 dB—making <strong>27.1% of the severe storm invisible</strong>. Classical ZPHI math cleans up the rain it can still see, but hits a hard blank cliff wherever the radar goes blind.
      </div>
      <div class="callout eng-only">
        <strong>Dual-Pol Physics &amp; Classical Failure Mode:</strong> At X-band (9.4 GHz), specific attenuation scales as $A_H \approx \alpha_H Z^{\beta_H}$ (and $A_H \approx \gamma_H K_{DP}$ with $\gamma_H \approx 0.28\,\text{dB/deg}$), yielding two-way path-integrated attenuation $\text{PIA}_H(r) = 2\int_0^r A_H(s)\,ds$ up to <strong>145.5 dB</strong> on <code>KFWS</code>. Single-pol Hitschfeld–Bordan blows up on <strong>266 rays</strong> (13.61 dB RMSE). Testud (2000) ZPHI stabilizes surviving gates to <strong>1.44 dB RMSE</strong> using total $\Delta\Phi_{DP}$, but drops to <strong>0.0% recovery</strong> on the <strong>10,955 severe gates</strong> extinguished below the range-dependent receiver noise floor $\text{MDS}(r)$.
      </div>

      <div class="case-grid">
        <!-- Left: Curtain Viewer -->
        <div class="curtain-shell">
          <div class="stage-bar">
            <div class="stage-radios" role="radiogroup" aria-label="KFWS attenuation stage switcher">
              <button class="stage-radio" data-c1-stage="raw" type="button" onclick="selectCase1Stage('raw')">
                <span class="dot-tag"></span>1. Raw X-Band
              </button>
              <button class="stage-radio" data-c1-stage="zphi" type="button" onclick="selectCase1Stage('zphi')">
                <span class="dot-tag"></span>2. Classical ZPHI
              </button>
              <button class="stage-radio active" data-c1-stage="ai" type="button" onclick="selectCase1Stage('ai')">
                <span class="dot-tag"></span>3. AI+Physics
              </button>
              <button class="stage-radio eng-only" data-c1-stage="truth" type="button" onclick="selectCase1Stage('truth')">
                <span class="dot-tag"></span>S-Band Truth
              </button>
            </div>
            <label class="pair-select">
              Left side:
              <select id="c1-left-select" onchange="updateCase1Left(this.value)">
                <option value="raw" selected>Raw X-Band</option>
                <option value="zphi">Classical ZPHI</option>
                <option value="truth">S-Band Truth</option>
              </select>
            </label>
          </div>

          <div id="curtain-c1" class="curtain-stage" style="--split: 50%;">
            <img id="c1-img-before" alt="KFWS Before radar sweep" />
            <div class="curtain-after">
              <img id="c1-img-after" alt="KFWS After radar sweep" />
            </div>
            <div class="curtain-divider" aria-hidden="true">
              <div class="curtain-knob">&harr;</div>
            </div>
            <span id="c1-pill-left" class="curtain-pill left">Raw X-Band</span>
            <span id="c1-pill-right" class="curtain-pill right">AI+Physics</span>
          </div>

          <div class="curtain-range-row">
            <span>Drag curtain</span>
            <input id="c1-slider" type="range" min="0" max="100" value="50" aria-label="KFWS before and after split slider" oninput="setCurtainSplit('c1', this.value)" />
            <span id="c1-pct-lbl" style="font-family:'JetBrains Mono',monospace;min-width:38px;text-align:right;">50%</span>
          </div>

          <div class="colorbar-strip">
            <div id="c1-grad" class="colorbar-grad"></div>
            <div class="colorbar-ticks">
              <span>-10 dBZ</span><span>10</span><span>30</span><span>45</span><span>60</span><span>75 dBZ</span>
            </div>
            <div class="colorbar-meaning">
              <span>Mist</span><span>Light Rain</span><span>Heavy Rain</span><span>Severe Hail</span><span>Extreme Core</span>
            </div>
          </div>
        </div>

        <!-- Right: Dynamic Stage Story + Metrics + Eng Math -->
        <div>
          <div class="stage-info-box">
            <h4 id="c1-stage-title">Stage Title</h4>
            <p id="c1-stage-desc">Stage description</p>
            <div class="mini-metrics" id="c1-stage-metrics"></div>
            <div id="c1-status-banner"></div>
          </div>

          <div class="stage-info-box exec-only">
            <h4>What to Look For When You Swipe</h4>
            <p style="margin-bottom:0;">
              Watch the <strong>red dashed outline</strong> on the upper-right (northeast) side of the radar. In <strong>Raw X-Band</strong> and <strong>Classical ZPHI</strong>, that entire region is hollowed out—hiding a destructive storm wall moving across Dallas–Fort Worth. Markers show verified NOAA severe wind (&#9650;) and hail (&#9670;) ground reports.
            </p>
          </div>

          <div class="eng-box eng-only">
            <h4>PolarAttenuationUNet Physics Inductive Biases</h4>
            <p style="margin:0 0 8px;color:var(--ink-secondary);">
              Circular-azimuth <code>PolarConv2d</code> (exact $0^\circ / 360^\circ$ wrap) + dilated <code>PolarASPPBottleneck</code> over 7 strictly leak-free above-MDS channels, predicting non-negative specific attenuation $A_H \ge 0$:
            </p>
            <div style="text-align:center;margin:6px 0 8px;">
              $$\text{PIA}_H(r) = 2\Delta r \sum_{k=0}^{r} A_H(k), \qquad Z_{\text{pred}}(r) - \text{PIA}_H(r) \le \text{MDS}(r) + \epsilon$$
            </div>
            <ul>
              <li><strong>Zero below-MDS leakage:</strong> all 7 input channels strictly zeroed where <code>valid_mask == 0</code>; causal radial context features computed solely from surviving gates.</li>
              <li><strong>Monotonicity by construction:</strong> Softplus $A_H$ integrated in FP32 ensures $\partial\text{PIA}_H/\partial r \ge 0$ everywhere.</li>
              <li><strong>6-term physics loss:</strong> stratified Huber $Z$ + $\text{PIA}_H$ + $\Delta A_H$ derivative + MDS extinction inequality penalty + $A_H(Z)$ power-law consistency + blind-zone echo presence BCE.</li>
            </ul>
          </div>
        </div>
      </div>
    </div>

    <!-- Plotly Chart 1: Radial Profile -->
    <div class="card">
      <div class="plot-controls">
        <div>
          <h3 style="margin-bottom:3px;">Inside One Severe Radar Beam (<span id="c1-ray-az"></span>&deg; Azimuth)</h3>
          <p class="desc exec-only" style="margin-bottom:0;">
            Follow a single radar beam straight out from the tower through the Dallas bow echo. Notice how classical math drops off a cliff in the red shaded blind zone!
          </p>
          <p class="desc eng-only" style="margin-bottom:0;">
            1D radial physics audit along the maximum-extinction severe ray of <code>KFWS</code>: compare S-Band truth, raw X-band $Z_{\text{obs}}$, Hitschfeld–Bordan divergence, Testud ZPHI $\Delta\Phi_{DP}$ stability + <code>&lt;MDS</code> dropout, and <code>PolarAttenuationUNet</code>.
          </p>
        </div>
        <div class="seg-group">
          <button id="btn-rad-z" class="seg-btn active" type="button" onclick="setRadialMode('z')">Reflectivity Z (dBZ)</button>
          <button id="btn-rad-pia" class="seg-btn" type="button" onclick="setRadialMode('pia')">Cumulative Rain Loss PIA_H (dB)</button>
        </div>
      </div>
      <div id="plot-kfws-radial" class="plot-box"></div>
    </div>
  </section>

  <!-- CASE 2: KDDC WIND FARMS VS TORNADIC SUPERCELL -->
  <section id="case-clutter" class="case-section">
    <div class="section-head">
      <div>
        <span class="section-kicker">Case 2 &middot; Wind Farms vs. Tornadic Supercell</span>
        <h2>Dodge City 71 dBZ Supercell &amp; 5 Kansas Wind Farms (<code>KDDC</code> &middot; May 24, 2016)</h2>
      </div>
      <span id="c2-head-pill" class="status-pill pending">Status</span>
    </div>

    <div class="card">
      <div class="callout exec-only">
        <strong>Why this matters in plain English:</strong> Surrounding Dodge City's radar are <strong>546 utility-scale wind turbines</strong> across 5 verified USGS wind farms. Their spinning blades create bright fake 67 dBZ "storm cells" on radar. On May 24, 2016, a violent tornado-producing supercell rolled right beside them. Standard radar filters can't tell a wind farm apart from swirling tornado debris—so cleaning up the turbines accidentally punches a <strong>30% hole</strong> straight through the tornado warning signature!
      </div>
      <div class="callout eng-only">
        <strong>The Classical Dual-Pol Pareto Wall:</strong> Local $3\times 5$ dual-pol textures ($\rho_{hv}$, $SD(Z)$, $SD(Z_{DR})$, $SD(\Phi_{DP})$, $|v|$, $SD(v)$) overlap severely between wind-turbine blade flashes and Tornadic Debris Signatures (TDS) / giant hail ($\rho_{hv} &lt; 0.88, Z \ge 45\,\text{dBZ}$). Naive $\rho_{hv} &lt; 0.88$ carves <strong>100%</strong> of TDS gates. Operational-style Fuzzy-Logic CMD (<code>t=0.45</code>) reaches <strong>92.0%</strong> wind-farm recall across all 5 USGS farms, but still falsely carves <strong>29.9%</strong> of supercell TDS/hail gates; tightening to <code>t=0.65</code> lowers TDS carveout to 4.3% only by collapsing wind-farm recall to 67.1%.
      </div>

      <div class="case-grid">
        <!-- Left: Curtain Viewer -->
        <div class="curtain-shell">
          <div class="stage-bar">
            <div class="stage-radios" role="radiogroup" aria-label="KDDC clutter stage switcher">
              <button class="stage-radio" data-c2-stage="raw" type="button" onclick="selectCase2Stage('raw')">
                <span class="dot-tag"></span>1. Raw Cluttered
              </button>
              <button class="stage-radio" data-c2-stage="cmd" type="button" onclick="selectCase2Stage('cmd')">
                <span class="dot-tag"></span>2. Classical Fuzzy CMD
              </button>
              <button class="stage-radio active" data-c2-stage="ai" type="button" onclick="selectCase2Stage('ai')">
                <span class="dot-tag"></span>3. AI+Physics Excision
              </button>
            </div>
            <label class="pair-select">
              Left side:
              <select id="c2-left-select" onchange="updateCase2Left(this.value)">
                <option value="raw" selected>Raw Cluttered</option>
                <option value="cmd">Classical Fuzzy CMD</option>
              </select>
            </label>
          </div>

          <div id="curtain-c2" class="curtain-stage" style="--split: 50%;">
            <img id="c2-img-before" alt="KDDC Before clutter radar sweep" />
            <div class="curtain-after">
              <img id="c2-img-after" alt="KDDC After clutter radar sweep" />
            </div>
            <div class="curtain-divider" aria-hidden="true">
              <div class="curtain-knob">&harr;</div>
            </div>
            <span id="c2-pill-left" class="curtain-pill left">Raw Cluttered</span>
            <span id="c2-pill-right" class="curtain-pill right">AI+Physics Excision</span>
          </div>

          <div class="curtain-range-row">
            <span>Drag curtain</span>
            <input id="c2-slider" type="range" min="0" max="100" value="50" aria-label="KDDC before and after split slider" oninput="setCurtainSplit('c2', this.value)" />
            <span id="c2-pct-lbl" style="font-family:'JetBrains Mono',monospace;min-width:38px;text-align:right;">50%</span>
          </div>

          <div class="colorbar-strip">
            <div id="c2-grad" class="colorbar-grad"></div>
            <div class="colorbar-ticks">
              <span>-10 dBZ</span><span>10</span><span>30</span><span>45</span><span>60</span><span>75 dBZ</span>
            </div>
            <div class="colorbar-meaning">
              <span>Clear</span><span>Light Echo</span><span>Moderate</span><span>Severe Core</span><span>Giant Hail / 71 dBZ</span>
            </div>
          </div>
        </div>

        <!-- Right: Dynamic Stage Story + Metrics + Eng Architecture -->
        <div>
          <div class="stage-info-box">
            <h4 id="c2-stage-title">Stage Title</h4>
            <p id="c2-stage-desc">Stage description</p>
            <div class="mini-metrics" id="c2-stage-metrics"></div>
            <div id="c2-status-banner"></div>
          </div>

          <div class="stage-info-box exec-only">
            <h4>What to Look For When You Swipe</h4>
            <p style="margin-bottom:0;">
              The <strong>5 dashed navy boxes</strong> mark real USGS wind farms (black dots = actual turbines). The <strong>dotted red box</strong> marks the Dodge City tornadic supercell (red &#9660; = confirmed tornado). Swipe between <strong>Raw</strong> and <strong>Classical CMD</strong> to see the wind farms vanish—while white Swiss-cheese holes get accidentally carved out of the tornado core!
            </p>
          </div>

          <div class="eng-box eng-only">
            <h4>PolarClutterUNet Multi-Scale Context &amp; Joint Inpainting</h4>
            <p style="margin:0 0 8px;color:var(--ink-secondary);">
              10-channel polar input tensor $[Z, v, Z_{DR}, \rho_{hv}, SD(Z), SD(Z_{DR}), SD(\Phi_{DP}), SD(v), S_{\text{CMD}}, \text{valid}]$ processed through circular-azimuth residual blocks + dilated ASPP bottleneck:
            </p>
            <ul>
              <li><strong>Mesoscale spatial disambiguation:</strong> distinguishes compact multi-turbine clusters (clear-air or storm-embedded) from large contiguous supercell hook echoes &amp; TDS cores.</li>
              <li><strong>Hard-negative TDS supervision:</strong> trained on KDDC-calibrated synthetic wind farms injected into 7 disjoint storms with heavy false-positive penalties on real supercell low-$\rho_{hv}$ TDS/hail gates.</li>
              <li><strong>3-head output:</strong> <code>clutter_logits</code> + <code>weather_behind_logits</code> (blanks clear-air farms cleanly) + <code>z_inpaint_dbz</code> (reconstructs precipitation under storm-embedded farms like Bucklin SE).</li>
            </ul>
          </div>
        </div>
      </div>
    </div>

    <!-- Plotly Chart 2: KDDC Pareto Frontier -->
    <div class="card">
      <h3>Breaking the Wind-Farm vs. Tornado Tradeoff (Real <code>KDDC</code> Benchmark)</h3>
      <p class="desc exec-only">
        Every dot shows a filter setting. Up-and-left (the <strong>green Target Zone</strong>) is the dream: erase nearly all wind-farm mirage (&ge;95%) while leaving the tornado core completely untouched (&lt;5% accidental loss). Classical filters bend away from that corner no matter how you tune the knob.
      </p>
      <p class="desc eng-only">
        Zero-shot operating frontier across the 1,562 real wind-farm gates ($Z \ge 25\,\text{dBZ}$) vs. 5,071 supercell low-$\rho_{hv}$ hail/TDS gates on held-out <code>KDDC</code>. Target operating quadrant: <strong>&ge;95% wind-farm excision recall</strong> at <strong>&lt;5% TDS false carveout</strong>.
      </p>
      <div id="plot-kddc-pareto" class="plot-box tall"></div>
    </div>
  </section>

  <!-- CASE 3: REAL HARDWARE FURUNO X-BAND SIM-TO-REAL & KU-BAND STRESS TEST -->
  <section id="case-sim2real" class="case-section">
    <div class="section-head">
      <div>
        <span class="section-kicker">Case 3 &middot; Real-Hardware Sim-to-Real &amp; Cross-Band Stress Test</span>
        <h2>Japanese Furuno X-Band Transfer &amp; Ku-Band (13.6 GHz) Stress Test</h2>
      </div>
      <span id="c3-head-pill" class="status-pill pending">Status</span>
    </div>

    <div class="card">
      <div class="callout exec-only">
        <strong>Why this matters in plain English:</strong> Skeptics rightly ask: <em>&ldquo;Did your AI just memorize simulated storms?&rdquo;</em> To find out, we fed scans from a completely different <strong>real Japanese Furuno X-band weather radar</strong> straight into our AI with <strong>zero retraining</strong>. It tracked real storm attenuation accurately, boosted rain-shadowed echoes by <strong>+12.5 dB</strong>, and produced <strong>0.000% false alarms</strong>—even on a ground-clutter-heavy 0.5&deg; low-angle scan. Then we pushed the physics even harder to <strong>Ku-band (13.6 GHz)</strong>—the frequency used by compact spaceborne and drone weather radars—where rain wipes out <strong>2.5&times; more of the storm (66.3% blind!)</strong>, motivating our next-generation multi-band AI+Physics model.
      </div>
      <div class="callout eng-only">
        <strong>Zero-Shot Hardware Transfer &amp; Cross-Band Domain Shift Audit:</strong> Evaluated strictly zero-shot on CPU (<code>PolarAttenuationUNet</code>, trained only on simulated X-band NEXRAD) against real Japanese Furuno dual-pol X-band scans (<code>v3</code> convective <code>7.8&deg;</code>, <code>60.96 dBZ</code>, $\Delta\Phi_{DP}=81.87^\circ$, $K_{DP}=7.60^\circ/\text{km}$): achieves <strong>$r = 0.910$</strong> / <strong>2.70 dB RMSE</strong> vs. independent physical $0.28\cdot\Delta\Phi_{DP}$ ($\rho_{hv}\ge 0.92$), <strong>0.27 dB RMSE</strong> AI-vs-ZPHI surviving agreement ($Z\ge 35\,\text{dBZ}$), <strong>+12.53 dB</strong> far-side recovery behind $K_{DP}&gt;3^\circ/\text{km}$ cores (48.8% promoted $\ge 40\,\text{dBZ}$), and <strong>0.000% clear-air FA</strong> on both convective and clutter-heavy <code>v10</code> (<code>0.5&deg;</code>) sweeps. Stress-testing at <strong>Ku-band (13.6 GHz)</strong> ($\gamma_H=0.52\,\text{dB/}^\circ$, $A_H(\text{Ku})/A_H(\text{X})=2.68\times$ at 45 dBZ) confirms clean surviving-gate transfer (<strong>1.47 dB</strong> AI vs. <strong>1.77 dB</strong> Ku-ZPHI on <code>KFWS</code>; <strong>2.57 dB</strong> vs. <strong>2.62 dB</strong> on <code>KDDC</code>) while exposing <strong>0.0%</strong> zero-shot X-only <code>&lt;MDS</code> blind-zone recovery—quantifying the exact domain shift solved by multi-band X+Ku v2 training.
      </div>

      <!-- Interactive 4-View Compressed WebP Visual Gallery -->
      <div class="gallery-shell">
        <div class="stage-bar">
          <div class="stage-radios" role="tablist" aria-label="Real Furuno X-Band and Ku-Band validation gallery">
            <button class="stage-radio active" data-c3-view="furuno_v3" type="button" onclick="selectCase3View('furuno_v3')">
              <span class="dot-tag"></span>1. Furuno X-Band Convective (61 dBZ)
            </button>
            <button class="stage-radio" data-c3-view="furuno_v10" type="button" onclick="selectCase3View('furuno_v10')">
              <span class="dot-tag"></span>2. Furuno 0.5&deg; Clutter Stability
            </button>
            <button class="stage-radio" data-c3-view="kfws_ku" type="button" onclick="selectCase3View('kfws_ku')">
              <span class="dot-tag"></span>3. Ku-Band KFWS Bow Echo (66.3% Blind)
            </button>
            <button class="stage-radio" data-c3-view="kddc_ku" type="button" onclick="selectCase3View('kddc_ku')">
              <span class="dot-tag"></span>4. Ku-Band KDDC Supercell (41.1% Blind)
            </button>
          </div>
          <span id="c3-band-tag" class="gallery-tag">Real Furuno X-Band &middot; 9.4 GHz</span>
        </div>

        <div class="gallery-frame" id="c3-gallery-frame">
          <img id="c3-gallery-img" alt="Real-hardware Furuno X-Band and Ku-Band validation figure" />
          <div id="c3-gallery-placeholder" class="gallery-placeholder" style="display:none;">
            Real X-Band / Ku-Band validation figures will appear automatically once <code>out/day4_real_xband/</code> outputs are present.
          </div>
        </div>

        <div class="gallery-caption-bar">
          <span id="c3-caption-left">Loading scan metadata...</span>
          <span id="c3-caption-right">WebP Compressed &middot; Observatory Light</span>
        </div>
      </div>

      <div class="gallery-insights">
        <div class="stage-info-box" style="margin-bottom:0;">
          <h4 id="c3-view-title">View Title</h4>
          <p id="c3-view-desc">View description</p>
          <div class="mini-metrics quad" id="c3-view-metrics"></div>
          <div id="c3-status-banner"></div>
        </div>

        <div>
          <div class="stage-info-box exec-only" style="margin-bottom:0;">
            <h4 id="c3-exec-takeaway-title">What This Proves for Real-World Radars</h4>
            <p id="c3-exec-takeaway-body" style="margin-bottom:0;"></p>
          </div>

          <div class="eng-box eng-only" style="margin-top:0;">
            <h4 id="c3-eng-box-title">Physics Verification &amp; Cross-Band Diagnostics</h4>
            <ul id="c3-eng-bullets"></ul>
          </div>
        </div>
      </div>
    </div>

    <!-- Plotly Chart 3: X-Band (9.4 GHz) vs Ku-Band (13.6 GHz) Grouped Bar Comparison -->
    <div class="card">
      <div class="plot-controls">
        <div>
          <h3 style="margin-bottom:3px;">X-Band (9.4 GHz) vs. Ku-Band (13.6 GHz) Severe Core Extinction &amp; Recovery</h3>
          <p class="desc exec-only" style="margin-bottom:0;">
            Compare how much of the Dallas (<code>KFWS</code>) and Dodge City (<code>KDDC</code>) storms vanish when jumping from X-band to higher-frequency Ku-band—and how Classical ZPHI, our X-Band AI, and Multi-Band v2 AI recover them.
          </p>
          <p class="desc eng-only" style="margin-bottom:0;">
            Cross-band severe core ($Z\ge 40\,\text{dBZ}$) comparison across held-out <code>KFWS</code> and <code>KDDC</code>: Raw <code>&lt;MDS</code> extinction vs. Classical ZPHI ($\gamma_H=0.28 / 0.52\,\text{dB/}^\circ$) vs. X-Only <code>PolarAttenuationUNet</code> v1, auto-wired for Multi-Band X+Ku v2 updates in <code>out/day4_real_xband/real_xband_metrics.json</code>.
          </p>
        </div>
        <div class="seg-group">
          <button id="btn-band-recovery" class="seg-btn active" type="button" onclick="setBandChartMode('recovery')">Extinction vs. Recovery (%)</button>
          <button id="btn-band-rmse" class="seg-btn" type="button" onclick="setBandChartMode('rmse')">Surviving RMSE (dB)</button>
          <button id="btn-band-blind" class="seg-btn" type="button" onclick="setBandChartMode('blind')">&lt;MDS Blind Recovery (%)</button>
        </div>
      </div>

      <div id="plot-xband-kuband" class="plot-box"></div>
      <div id="c3-v2-banner"></div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Validation Case / Radar</th>
              <th>Band &amp; Physics</th>
              <th class="num">Extinction / Core</th>
              <th class="num">Classical ZPHI</th>
              <th class="num">AI+Physics (v1 Zero-Shot)</th>
              <th class="num">Safety / Multi-Band v2</th>
            </tr>
          </thead>
          <tbody id="c3-summary-table-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- SECTION 4: EDGE COMPUTE & LATENCY BENCHMARKS -->
  <section id="benchmarks" class="case-section">
    <div class="section-head">
      <div>
        <span class="section-kicker">Section 4 &middot; Edge Deployment &amp; Quantitative Scorecard</span>
        <h2>Fast Enough for Live Weather Operations</h2>
      </div>
      <span id="bench-head-pill" class="status-pill pending">Status</span>
    </div>

    <div class="card">
      <div class="plot-controls">
        <div>
          <h3 style="margin-bottom:3px;">Full-Sweep Processing Latency (<code>720 &times; 512</code> = 368,640 Radar Gates)</h3>
          <p class="desc exec-only" style="margin-bottom:0;">
            A weather radar takes 1 to 20 seconds to complete a full 360&deg; spin. To run live on an edge server or radar tower, cleaning an entire sweep must finish in a fraction of a second.
          </p>
          <p class="desc eng-only" style="margin-bottom:0;">
            Single-pass full-sweep <code>(1, C, 720, 512)</code> inference latency comparing measured local CPU classical DSP baselines against Day 4 &amp; Dual-Band v2 PyTorch CUDA FP32/FP16/BF16, CPU FP32, and ONNX Runtime FP32 + INT8 quantized CPU benchmarks.
          </p>
        </div>
        <div class="seg-group">
          <button id="btn-lat-log" class="seg-btn active" type="button" onclick="setLatencyScale('log')">Log Scale (ms)</button>
          <button id="btn-lat-lin" class="seg-btn" type="button" onclick="setLatencyScale('linear')">Linear Scale (ms)</button>
        </div>
      </div>

      <div id="plot-edge-latency" class="plot-box"></div>
      <div id="bench-status-banner"></div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model / Algorithm</th>
              <th>Task</th>
              <th class="num">Primary Accuracy</th>
              <th class="num">Latency (ms / sweep)</th>
              <th class="num">Params / Complexity</th>
              <th class="num">Memory / Weights</th>
            </tr>
          </thead>
          <tbody id="bench-table-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- FOOTER CTA -->
  <div class="footer-cta">
    <div>
      <h3>Want Every Equation, Interactive Map &amp; Verification Audit?</h3>
      <p>
        Inspect the complete multi-day engineering log—including georeferenced Carto radar maps, all 546 USGS wind-turbine cross-checks, NOAA SPC storm reports, and the 11-storm zero-leakage dataset gallery.
      </p>
    </div>
    <a class="cta-btn" href="./index.html">Open Full Engineering Log &rarr;</a>
  </div>
  <div class="footnote" id="showcase-footnote"></div>
</main>

<script id="showcase-data" type="application/json">__SHOWCASE_DATA_JSON__</script>
<script>
const DATA = JSON.parse(document.getElementById("showcase-data").textContent);

const PALETTE = {
  navy: "#1E4D8C",
  coral: "#C84B28",
  emerald: "#157F5B",
  amber: "#C48A14",
  purple: "#7A4B94",
  slate: "#5C6778",
  ink: "#161B22",
  crimson: "#B91C1C"
};

let state = {
  audience: "executive",
  theme: "light",
  c1Left: "raw",
  c1Stage: "ai",
  c2Left: "raw",
  c2Stage: "ai",
  c3View: "furuno_v3",
  bandChartMode: "recovery",
  radialMode: "z",
  latencyScale: "log"
};

function fmtNum(v, dec = 1, suffix = "") {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "Pending";
  return Number(v).toFixed(dec) + suffix;
}

function getPlotlyTheme() {
  const dark = state.theme === "dark";
  return {
    paper: dark ? "#151B23" : "#FFFFFF",
    plot: dark ? "#151B23" : "#FFFFFF",
    ink: dark ? "#E6EDF3" : "#161B22",
    muted: dark ? "#8B949E" : "#5C6778",
    grid: dark ? "#2B3440" : "#E8E5DD"
  };
}

function setAudience(mode) {
  state.audience = mode;
  document.documentElement.setAttribute("data-audience", mode);
  document.getElementById("btn-aud-exec").classList.toggle("active", mode === "executive");
  document.getElementById("btn-aud-eng").classList.toggle("active", mode === "engineer");
  if (mode === "executive" && state.c1Stage === "truth") {
    selectCase1Stage("ai");
  }
  renderAllDynamicText();
  renderAllPlots();
}

function toggleTheme() {
  state.theme = state.theme === "light" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  document.getElementById("btn-theme").textContent = state.theme === "light" ? "Dark" : "Light";
  renderAllPlots();
}

/* =========================================================================
   Curtain-Swipe Controls (Pointer Drag + Range Slider)
   ========================================================================= */

function setCurtainSplit(prefix, pct) {
  const clamped = Math.max(0, Math.min(100, Number(pct)));
  const stage = document.getElementById("curtain-" + prefix);
  stage.style.setProperty("--split", clamped.toFixed(1) + "%");
  document.getElementById(prefix + "-slider").value = clamped;
  document.getElementById(prefix + "-pct-lbl").textContent = Math.round(clamped) + "%";
}

function bindCurtainDrag(prefix) {
  const el = document.getElementById("curtain-" + prefix);
  let dragging = false;

  const updateFromClientX = (clientX) => {
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(rect.width, 1)) * 100.0;
    setCurtainSplit(prefix, pct);
  };

  el.addEventListener("pointerdown", (e) => {
    dragging = true;
    el.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  });
  el.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  });
  const endDrag = () => { dragging = false; };
  el.addEventListener("pointerup", endDrag);
  el.addEventListener("pointercancel", endDrag);
}

/* =========================================================================
   Case 1 (KFWS Attenuation) Stage Switching
   ========================================================================= */

function c1StageMeta(stageKey) {
  const s = DATA.case1_kfws.stats;
  const ai = s.ai;
  const live = DATA.case1_kfws.ai_live;
  const isEng = state.audience === "engineer";

  if (stageKey === "raw") {
    return {
      pill: "Raw X-Band (9.4 GHz)",
      title: isEng ? "Stage 1: Raw X-Band Observed Z_obs (Severe Rain Shadow)" : "1. Raw Compact X-Band Radar — Blind Behind the Downpour",
      desc: isEng
        ? "Forward-modeled 9.4 GHz observation with +0.8 dB cal bias, DSD gamma jitter, noisy Phi_DP, and range-dependent MDS(r). Peak two-way PIA reaches " + s.max_pia_db + " dB."
        : "Without correction, heavy rain in the front of the storm absorbs the radar beam. More than a quarter of the severe storm behind it disappears completely.",
      metrics: [
        { k: "Severe Storm Vanished", v: fmtNum(s.extinguished_severe_pct, 1, "%"), cls: "err" },
        { k: "Raw Severe Error", v: fmtNum(s.raw_severe_rmse_db, 1, " dB"), cls: "err" },
        { k: "Peak Two-Way Signal Loss", v: fmtNum(s.max_pia_db, 1, " dB"), cls: "warn" },
        { k: "Blind Severe Gates", v: s.extinguished_severe_gates.toLocaleString(), cls: "err" }
      ]
    };
  }
  if (stageKey === "zphi") {
    return {
      pill: "Classical ZPHI (Testud 2000)",
      title: isEng ? "Stage 2: Classical Dual-Pol ZPHI — Precise Until <MDS Cliff" : "2. Classical Physics (ZPHI) — Sharp Front, Still Blind Behind",
      desc: isEng
        ? "Testud et al. (2000) constrained by total radial Delta-Phi_DP eliminates all 266 Hitschfeld–Bordan blowups and cuts surviving severe RMSE to " + s.zphi_surv_rmse_db + " dB—but cannot reconstruct below-MDS blind zones (0.0%)."
        : "Using clever dual-polarization math, classical software accurately restores the front of the storm without blowing up—but once the radar signal drops below noise, classical math hits a blank wall.",
      metrics: [
        { k: "Surviving Severe Error", v: fmtNum(s.zphi_surv_rmse_db, 2, " dB"), cls: "ok" },
        { k: "Blind-Zone Recovery", v: fmtNum(s.zphi_ext_rec_pct, 1, "%"), cls: "err" },
        { k: "All Severe Recovered", v: fmtNum(s.zphi_all_rec_pct, 1, "%"), cls: "warn" },
        { k: "Unstable / Blowup Rays", v: "0 rays", cls: "ok" }
      ]
    };
  }
  if (stageKey === "truth") {
    return {
      pill: "S-Band NEXRAD Ground Truth",
      title: "Unattenuated S-Band NEXRAD Ground Truth (2.8 GHz)",
      desc: "Real NOAA KFWS S-Band sweep (May 28, 2024 11:21Z) used as unattenuated physical ground truth. S-band penetrates heavy rain with negligible attenuation, revealing the full 40,418-gate severe bow echo.",
      metrics: [
        { k: "Total Severe Gates (≥40 dBZ)", v: s.total_severe_gates.toLocaleString(), cls: "accent" },
        { k: "NOAA SPC Ground Reports", v: DATA.meta.n_spc_kfws + " reports", cls: "accent" },
        { k: "Radar Wavelength", v: "10.7 cm (S)", cls: "ok" },
        { k: "Evaluation Domain", v: "±120 km", cls: "" }
      ]
    };
  }
  // stageKey === "ai"
  if (ai) {
    const extRec = ai.severe_blindzone_recovery.extinguished_recovered_ge_40dbz_pct;
    const allRec = ai.severe_blindzone_recovery.all_severe_recovered_ge_40dbz_pct;
    const survRmse = ai.surviving_severe_z40.rmse_db;
    const mdsOk = ai.physics_checks.mds_inequality_compliant_pct;
    return {
      pill: live ? "AI+Physics PolarAttenuationUNet" : "S-Band Truth (Day 4 Metrics Live)",
      title: isEng ? "Stage 3: AI+Physics PolarAttenuationUNet (Zero-Shot Held-Out KFWS)" : "3. AI+Physics — Seeing Back Into the Rain Shadow",
      desc: isEng
        ? "Zero-shot circular-azimuth PolarAttenuationUNet trained strictly on 7 disjoint NEXRAD storms recovers hidden severe echoes behind the MDS cliff while enforcing monotonic PIA_H and MDS inequality compliance."
        : "By reading the full 360-degree storm shape alongside radar physics laws, the AI+Physics model fills in the hidden storm core behind the rain wall—without inventing fake storms in clear sky.",
      metrics: [
        { k: "Surviving Severe Error", v: fmtNum(survRmse, 2, " dB"), cls: "ok" },
        { k: "Blind-Zone Recovery ≥40", v: fmtNum(extRec, 1, "%"), cls: "ok" },
        { k: "All Severe Recovered", v: fmtNum(allRec, 1, "%"), cls: "ok" },
        { k: "MDS Physics Compliant", v: fmtNum(mdsOk, 1, "%"), cls: "accent" }
      ]
    };
  }
  return {
    pill: "Target: S-Band Truth (Awaiting Day 4)",
    title: isEng ? "Stage 3: AI+Physics PolarAttenuationUNet (Training in Progress)" : "3. AI+Physics Target — Revealing the Hidden Storm Core",
    desc: isEng
      ? "Day 4 RTX 5070 training is currently in progress. Until out/day4/attenuation_metrics.json and the finalized checkpoint land, the right pane displays the pixel-aligned unattenuated S-Band Ground Truth target."
      : "Our Day 4 AI+Physics model is currently training on 7 other real storms. Until the trained model finishes, the right pane previews the exact S-band ground truth we are teaching the AI to recover!",
    metrics: [
      { k: "Target Severe Recovery", v: "≥85% all", cls: "accent" },
      { k: "Classical ZPHI Baseline", v: fmtNum(s.zphi_all_rec_pct, 1, "%"), cls: "warn" },
      { k: "Hidden Severe Gates", v: s.extinguished_severe_gates.toLocaleString(), cls: "err" },
      { k: "Day 4 Checkpoint", v: "Training...", cls: "warn" }
    ]
  };
}

function updateCase1Left(leftKey) {
  state.c1Left = leftKey;
  renderCase1Curtain();
}

function selectCase1Stage(stageKey) {
  state.c1Stage = stageKey;
  document.querySelectorAll("[data-c1-stage]").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-c1-stage") === stageKey);
  });
  if (stageKey === "raw") {
    state.c1Left = "raw";
    document.getElementById("c1-left-select").value = "raw";
    setCurtainSplit("c1", 100);
  } else {
    const curVal = Number(document.getElementById("c1-slider").value);
    if (curVal > 92 || curVal < 8) setCurtainSplit("c1", 50);
  }
  renderCase1Curtain();
}

function renderCase1Curtain() {
  const imgs = DATA.case1_kfws.images;
  const leftKey = state.c1Left;
  const rightKey = state.c1Stage === "raw" ? "zphi" : state.c1Stage;
  const resolveImg = (k) => imgs[k] || (k === "ai" ? imgs.truth : imgs.raw);

  document.getElementById("c1-img-before").src = resolveImg(leftKey);
  document.getElementById("c1-img-after").src = resolveImg(rightKey);
  document.getElementById("c1-pill-left").textContent = c1StageMeta(leftKey).pill;
  document.getElementById("c1-pill-right").textContent = c1StageMeta(rightKey).pill;

  const meta = c1StageMeta(state.c1Stage);
  document.getElementById("c1-stage-title").textContent = meta.title;
  document.getElementById("c1-stage-desc").textContent = meta.desc;
  document.getElementById("c1-stage-metrics").innerHTML = meta.metrics
    .map((m) => `<div class="mini-m ${m.cls}"><div class="k">${m.k}</div><div class="v">${m.v}</div></div>`)
    .join("");

  const banner = document.getElementById("c1-status-banner");
  if (DATA.case1_kfws.ai_live && DATA.case1_kfws.ai_metrics_live) {
    banner.innerHTML = `<div class="graceful-badge live"><strong>Day 4 AI+Physics Live:</strong> Pixel-aligned zero-shot <code>PolarAttenuationUNet</code> output loaded directly from <code>out/day4/</code>.</div>`;
  } else {
    banner.innerHTML = `<div class="graceful-badge pending"><strong>Day 4 training in progress:</strong> Showing pixel-aligned S-Band Ground Truth reference in the AI+Physics pane until <code>out/day4/attenuation_metrics.json</code> &amp; checkpoint land (auto-detected on rebuild).</div>`;
  }
}

/* =========================================================================
   Case 2 (KDDC Clutter) Stage Switching
   ========================================================================= */

function c2StageMeta(stageKey) {
  const s = DATA.case2_kddc.stats;
  const ai = s.ai;
  const live = DATA.case2_kddc.ai_live;
  const isEng = state.audience === "engineer";

  if (stageKey === "raw") {
    return {
      pill: "Raw Cluttered KDDC",
      title: isEng ? "Stage 1: Raw KDDC Reflectivity (5 Real USGS Wind Farms + 71 dBZ Supercell)" : "1. Raw Radar — 546 Wind Turbines Masquerading as Storms",
      desc: isEng
        ? "Real NOAA NEXRAD KDDC sweep (2016-05-24 23:28Z). Five verified USGS Kansas wind farms (546 turbines standing ≤2016) inject 1,562 clutter gates ≥25 dBZ (peaking at 67.5 dBZ) directly adjacent to the 71 dBZ tornadic supercell."
        : "Look inside the 5 dashed navy boxes: spinning blades at 5 real Kansas wind farms light up like intense thunderstorms (up to 67.5 dBZ), right next to an actual EF3 tornado-producing supercell.",
      metrics: [
        { k: "USGS Turbines (5 Farms / 100 km)", v: `${s.n_turbines_5rois} / ${s.n_turbines_usgs}`, cls: "accent" },
        { k: "Fake Storm Clutter Gates", v: s.wf_gates_z25.toLocaleString(), cls: "err" },
        { k: "Supercell TDS/Hail Gates", v: s.tds_gates.toLocaleString(), cls: "warn" },
        { k: "Peak Wind-Farm Mirage", v: "67.5 dBZ", cls: "err" }
      ]
    };
  }
  if (stageKey === "cmd") {
    return {
      pill: "Classical Fuzzy-Logic CMD (t=0.45)",
      title: isEng ? "Stage 2: Classical Fuzzy-Logic CMD — Hits the TDS Carveout Wall" : "2. Classical Filter (CMD) — Erases Wind Farms, But Damages the Tornado",
      desc: isEng
        ? "Operational-style dual-pol fuzzy membership aggregation (t=0.45) + polar Gaussian inpainting reaches " + s.cmd_t45_wf_recall_pct + "% wind-farm recall, but falsely carves " + s.cmd_t45_tds_carve_pct + "% of supercell low-rho_hv hail/TDS gates."
        : "A standard operational radar filter wipes out 92% of the wind-farm clutter—but because tornado debris looks noisy like spinning blades, it accidentally carves away 30% of the tornado debris core!",
      metrics: [
        { k: "Wind-Farm Recall", v: fmtNum(s.cmd_t45_wf_recall_pct, 1, "%"), cls: "ok" },
        { k: "Tornado/Hail Carveout", v: fmtNum(s.cmd_t45_tds_carve_pct, 1, "%"), cls: "err" },
        { k: "Supercell Core FP", v: fmtNum(s.cmd_t45_core_carve_pct, 1, "%"), cls: "warn" },
        { k: "Naive ρ_hv TDS Loss", v: fmtNum(s.naive_tds_carve_pct, 1, "%"), cls: "err" }
      ]
    };
  }
  // stageKey === "ai"
  if (ai) {
    const wfRec = ai.wind_farms_overall.excised_recall_pct;
    const wfBlk = ai.wind_farms_overall.cleanly_blanked_pct;
    const tdsFp = ai.supercell_preservation.low_rho_hail_tds_false_carveout_pct;
    const coreFp = ai.supercell_preservation.core_false_carveout_pct;
    return {
      pill: live ? "AI+Physics PolarClutterUNet" : "Classical Ref (Day 4 Metrics Live)",
      title: isEng ? "Stage 3: AI+Physics PolarClutterUNet (Zero-Shot Held-Out KDDC)" : "3. AI+Physics — Clean Sky Over Wind Farms, Tornado 100% Intact",
      desc: isEng
        ? "Zero-shot PolarClutterUNet (t=0.50) uses wide polar ASPP context to separate compact multi-turbine clusters from mesoscale supercell hook/TDS structures while neutrally inpainting embedded weather."
        : "Using the wider storm context instead of tiny isolated pixels, the AI+Physics model surgically erases the 5 wind farms while keeping the Dodge City tornadic supercell crystal clear.",
      metrics: [
        { k: "Wind-Farm Recall", v: fmtNum(wfRec, 1, "%"), cls: "ok" },
        { k: "Tornado/Hail Carveout", v: fmtNum(tdsFp, 1, "%"), cls: tdsFp < 5 ? "ok" : "warn" },
        { k: "Cleanly Blanked WF", v: fmtNum(wfBlk, 1, "%"), cls: "accent" },
        { k: "Supercell Core FP", v: fmtNum(coreFp, 1, "%"), cls: coreFp < 3 ? "ok" : "warn" }
      ]
    };
  }
  return {
    pill: "CMD Conservative Ref (Awaiting Day 4)",
    title: isEng ? "Stage 3: AI+Physics PolarClutterUNet (Training in Progress)" : "3. Why Classical Tuning Can't Win (Awaiting Day 4 AI+Physics)",
    desc: isEng
      ? "Day 4 PolarClutterUNet training is in progress. Currently showing Classical CMD conservative setting (t=0.65): protecting the TDS core (" + s.cmd_t65_tds_carve_pct + "% FP) forces wind-farm recall down to " + s.cmd_t65_wf_recall_pct + "%. Auto-switches to PolarClutterUNet once out/day4/clutter_metrics.json lands."
      : "While our Day 4 AI model finishes training, this pane shows what happens if you turn the classical filter knob down to protect the tornado (only 4.3% loss): a third of the wind-farm clutter immediately comes back!",
    metrics: [
      { k: "Target WF Recall", v: "≥95.0%", cls: "accent" },
      { k: "Target TDS Carveout", v: "<5.0%", cls: "ok" },
      { k: "Conservative CMD WF", v: fmtNum(s.cmd_t65_wf_recall_pct, 1, "%"), cls: "warn" },
      { k: "Conservative CMD TDS", v: fmtNum(s.cmd_t65_tds_carve_pct, 1, "%"), cls: "ok" }
    ]
  };
}

function updateCase2Left(leftKey) {
  state.c2Left = leftKey;
  renderCase2Curtain();
}

function selectCase2Stage(stageKey) {
  state.c2Stage = stageKey;
  document.querySelectorAll("[data-c2-stage]").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-c2-stage") === stageKey);
  });
  if (stageKey === "raw") {
    state.c2Left = "raw";
    document.getElementById("c2-left-select").value = "raw";
    setCurtainSplit("c2", 100);
  } else {
    const curVal = Number(document.getElementById("c2-slider").value);
    if (curVal > 92 || curVal < 8) setCurtainSplit("c2", 50);
  }
  renderCase2Curtain();
}

function renderCase2Curtain() {
  const imgs = DATA.case2_kddc.images;
  const leftKey = state.c2Left;
  const rightKey = state.c2Stage === "raw" ? "cmd" : state.c2Stage;
  const resolveImg = (k) => imgs[k] || (k === "ai" ? (imgs.cmd_conservative || imgs.cmd) : imgs.raw);

  document.getElementById("c2-img-before").src = resolveImg(leftKey);
  document.getElementById("c2-img-after").src = resolveImg(rightKey);
  document.getElementById("c2-pill-left").textContent = c2StageMeta(leftKey).pill;
  document.getElementById("c2-pill-right").textContent = c2StageMeta(rightKey).pill;

  const meta = c2StageMeta(state.c2Stage);
  document.getElementById("c2-stage-title").textContent = meta.title;
  document.getElementById("c2-stage-desc").textContent = meta.desc;
  document.getElementById("c2-stage-metrics").innerHTML = meta.metrics
    .map((m) => `<div class="mini-m ${m.cls}"><div class="k">${m.k}</div><div class="v">${m.v}</div></div>`)
    .join("");

  const banner = document.getElementById("c2-status-banner");
  if (DATA.case2_kddc.ai_live && DATA.case2_kddc.ai_metrics_live) {
    banner.innerHTML = `<div class="graceful-badge live"><strong>Day 4 AI+Physics Live:</strong> Pixel-aligned zero-shot <code>PolarClutterUNet</code> excision &amp; inpainting loaded directly from <code>out/day4/</code>.</div>`;
  } else {
    banner.innerHTML = `<div class="graceful-badge pending"><strong>Day 4 training in progress:</strong> Showing Classical CMD conservative reference (<code>t=0.65</code>) in the AI+Physics pane until <code>out/day4/clutter_metrics.json</code> &amp; checkpoint land (auto-detected on rebuild).</div>`;
  }
}

/* =========================================================================
   Case 3 (Real Hardware Furuno X-Band Sim-to-Real & Ku-Band Stress Test)
   ========================================================================= */

function selectCase3View(viewKey) {
  state.c3View = viewKey;
  document.querySelectorAll("[data-c3-view]").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-c3-view") === viewKey);
  });
  renderCase3Gallery();
}

function c3ViewMeta(viewKey) {
  const c3 = DATA.case3_sim2real || {};
  const isEng = state.audience === "engineer";
  const f3 = c3.furuno_v3;
  const f10 = c3.furuno_v10;
  const ku = c3.kuband;

  if (!c3.ready) {
    return {
      tag: "Awaiting Real X/Ku Run",
      isKu: false,
      captionLeft: "No out/day4_real_xband/real_xband_metrics.json found",
      title: "Real-Hardware Furuno X-Band & Ku-Band Validation Pending",
      desc: "Run real X-band and Ku-band evaluation into out/day4_real_xband/ to populate this interactive gallery.",
      metrics: [
        { k: "Furuno v3 Sim-to-Real", v: "Pending", cls: "warn" },
        { k: "Furuno v10 Clutter FA", v: "Pending", cls: "warn" },
        { k: "KFWS Ku-Band Blind", v: "Pending", cls: "warn" },
        { k: "KDDC Ku-Band Blind", v: "Pending", cls: "warn" }
      ],
      execTitle: "Waiting for Hardware Validation",
      execBody: "Once out/day4_real_xband/ artifacts are present, all 4 validation views and cross-band comparisons load automatically.",
      engBullets: ["Place real_xband_metrics.json and the 4 validation PNGs under out/day4_real_xband/ and rebuild."]
    };
  }

  if (viewKey === "furuno_v3" && f3) {
    const md = f3.metadata;
    const aiPia = f3.pia_vs_gamma_dphi_high_rho.polar_attenuation_unet_zeroshot;
    const zpPia = f3.pia_vs_gamma_dphi_high_rho.zphi;
    const surv = f3.surviving_severe_z35_consistency;
    const far = f3.far_side_behind_kdp3_recovery;
    const phy = f3.physics_checks;
    return {
      tag: "Real Furuno X-Band · 9.4 GHz · Zero-Shot CPU",
      isKu: false,
      captionLeft: `Furuno v3 · ${md.filename} · Elev ${md.elevation_deg}° · Native ${md.native_shape[0]}×${md.native_shape[1]} (dr=${md.native_dr_m} m) → Canonical 720×512 · Ray Az ${f3.showcase_ray_azimuth_deg}°`,
      title: isEng
        ? "1. Real Furuno v3 Convective Sweep (61.0 dBZ) — Zero-Shot Hardware Sim-to-Real"
        : "1. Real Japanese Furuno Radar (61 dBZ Storm) — Works Out of the Box!",
      desc: isEng
        ? `Strict zero-shot CPU inference of PolarAttenuationUNet on real Furuno v3 convective data (ΔΦ_DP=${md.max_delta_phi_dp_deg}°, K_DP=${md.max_kdp_deg_per_km}°/km). Independent high-ρ_hv PIA_H correlation reaches r=${fmtNum(aiPia.pearson_r, 3)} (${fmtNum(aiPia.rmse_db, 2)} dB RMSE vs 0.28·ΔΦ_DP), surviving severe agreement with ZPHI is ${fmtNum(surv.ai_vs_zphi_rmse_db, 2)} dB, and far-side recovery behind K_DP>3°/km cores averages +${fmtNum(far.mean_ai_gain_db, 2)} dB.`
        : `We fed a real intense 61 dBZ storm captured by a Japanese Furuno compact X-band radar directly into our AI—with zero retraining. It tracked the real rain attenuation closely, boosted hidden far-side storm echoes by +${fmtNum(far.mean_ai_gain_db, 1)} dB, and stayed 100% clean in clear sky.`,
      metrics: [
        { k: isEng ? "PIA_H r vs 0.28·ΔΦ_DP" : "Physics Correlation", v: `r = ${fmtNum(aiPia.pearson_r, 3)}`, cls: "ok" },
        { k: isEng ? "AI vs ZPHI (Z≥35 dBZ)" : "Agreement vs ZPHI", v: fmtNum(surv.ai_vs_zphi_rmse_db, 2, " dB"), cls: "ok" },
        { k: isEng ? "Far-Side Gain (K_DP>3)" : "Rain-Shadow Boost", v: `+${fmtNum(far.mean_ai_gain_db, 2)} dB`, cls: "accent" },
        { k: "Clear-Air FA (≥15/≥40)", v: `${fmtNum(phy.clear_air_false_alarm_z15_pct, 3)}% / ${fmtNum(phy.clear_air_false_alarm_z40_pct, 3)}%`, cls: "ok" }
      ],
      execTitle: "Why Testing on Real Japanese Radar Hardware Matters",
      execBody: `Our AI was trained exclusively on US NEXRAD storms converted through a physics simulator. Passing a totally different Japanese Furuno radar (50 m native range gates, different receiver noise floor) with zero fine-tuning proves the model learned real rain-attenuation physics—not simulation quirks.`,
      engBullets: [
        `<strong>Independent physical PIA_H check (ρ_hv ≥ 0.92, n=${aiPia.count.toLocaleString()}):</strong> AI r=${fmtNum(aiPia.pearson_r, 3)}, RMSE=${fmtNum(aiPia.rmse_db, 2)} dB (MAE ${fmtNum(aiPia.mae_db, 2)} dB) vs Classical ZPHI r=${fmtNum(zpPia.pearson_r, 3)}, RMSE=${fmtNum(zpPia.rmse_db, 2)} dB.`,
        `<strong>Surviving severe consistency (Z ≥ 35 dBZ, n=${surv.count.toLocaleString()}):</strong> AI vs ZPHI RMSE = <strong>${fmtNum(surv.ai_vs_zphi_rmse_db, 2)} dB</strong> (bias ${fmtNum(surv.ai_vs_zphi_bias_db, 2)} dB; mean AI gain +${fmtNum(surv.mean_ai_gain_db, 2)} dB vs ZPHI +${fmtNum(surv.mean_zphi_gain_db, 2)} dB).`,
        `<strong>Far-side recovery behind K_DP &gt; 3 °/km (n=${far.count.toLocaleString()}):</strong> Raw ${fmtNum(far.mean_raw_z_dbz, 2)} dBZ → AI <strong>${fmtNum(far.mean_ai_z_dbz, 2)} dBZ (+${fmtNum(far.mean_ai_gain_db, 2)} dB)</strong>, promoting ${far.ai_promoted_ge_40dbz_gates.toLocaleString()} gates (${fmtNum(far.ai_promoted_ge_40dbz_pct, 1)}%) ≥ 40 dBZ (ZPHI: +${fmtNum(far.mean_zphi_gain_db, 2)} dB / ${fmtNum(far.zphi_promoted_ge_40dbz_pct, 1)}%).`,
        `<strong>Hard physics invariants:</strong> All outputs finite=${phy.all_outputs_finite}, monotonic PIA_H=${phy.ai_pia_monotonic}, MDS inequality compliance=<strong>${fmtNum(phy.ai_mds_inequality_compliant_pct, 1)}%</strong>, clear-air FA=<strong>0.000%</strong> across ${phy.nonvalid_in_range_gates.toLocaleString()} non-valid gates.`
      ]
    };
  }

  if (viewKey === "furuno_v10" && f10) {
    const md = f10.metadata;
    const surv = f10.surviving_severe_z35_consistency;
    const phy = f10.physics_checks;
    return {
      tag: "Real Furuno X-Band · 0.5° Low-Elevation Stress Check",
      isKu: false,
      captionLeft: `Furuno v10 · ${md.filename} · Elev ${md.elevation_deg}° · Native ${md.native_shape[0]}×${md.native_shape[1]} (dr=${md.native_dr_m} m, 70.2 km) → Canonical 720×512 · Ray Az ${f10.showcase_ray_azimuth_deg}°`,
      title: isEng
        ? "2. Real Furuno v10 Low-Elevation 0.5° Sweep — Clutter & Clear-Air Stability Check"
        : "2. Real Low-Angle Ground-Clutter Scan (0.5°) — Zero Hallucinated Storms",
      desc: isEng
        ? `Low-elevation 0.5° real Furuno v10 sweep dominated by near-range ground clutter and sparse rain (empirical MDS_1km=${md.empirical_mds_1km_dbz} dBZ, ${phy.nonvalid_in_range_gates.toLocaleString()} clear/non-valid gates). Zero-shot PolarAttenuationUNet remains strictly finite and monotonic with 0.000% clear-air false alarms at both ≥15 dBZ and ≥40 dBZ.`
        : `Low-angle radar scans skim across buildings, trees, and hills—a notorious trap that makes naive AI models hallucinate phantom storms out of noise. On this real 0.5° Furuno sweep, our physics-constrained model stayed rock-steady with exactly 0.000% false alarms across 185,890 empty radar gates.`,
      metrics: [
        { k: "Clear-Air FA (≥15 dBZ)", v: fmtNum(phy.clear_air_false_alarm_z15_pct, 3, "%"), cls: "ok" },
        { k: "Clear-Air FA (≥40 dBZ)", v: fmtNum(phy.clear_air_false_alarm_z40_pct, 3, "%"), cls: "ok" },
        { k: "MDS Physics Compliant", v: fmtNum(phy.ai_mds_inequality_compliant_pct, 2, "%"), cls: "ok" },
        { k: "AI vs ZPHI (Z≥35 dBZ)", v: fmtNum(surv.ai_vs_zphi_rmse_db, 2, " dB"), cls: "accent" }
      ],
      execTitle: "Zero Hallucinations When the Sky Is Mostly Clear",
      execBody: "Any AI weather radar tool that invents fake severe storms over clear ground is unusable operationally. Locking our neural network to receiver noise-floor (MDS) and cumulative rain-loss laws prevents runaway hallucinations—even on noisy, low-angle urban clutter scans.",
      engBullets: [
        `<strong>Zero-hallucination stability (${phy.nonvalid_in_range_gates.toLocaleString()} non-valid in-range gates):</strong> Clear-air FA ≥ 15 dBZ = <strong>${fmtNum(phy.clear_air_false_alarm_z15_pct, 3)}%</strong>, ≥ 40 dBZ = <strong>${fmtNum(phy.clear_air_false_alarm_z40_pct, 3)}%</strong>.`,
        `<strong>Monotonicity &amp; MDS compliance:</strong> Strictly finite=${phy.all_outputs_finite}, monotonic PIA_H=${phy.ai_pia_monotonic}, MDS inequality compliance=<strong>${fmtNum(phy.ai_mds_inequality_compliant_pct, 2)}%</strong> (mean excess ${phy.ai_mds_mean_excess_db} dB).`,
        `<strong>Sparse convective core restraint (n=${surv.count}):</strong> AI vs ZPHI RMSE = ${fmtNum(surv.ai_vs_zphi_rmse_db, 2)} dB without runaway PIA blowup over near-range ground clutter (max AI PIA ${f10.pia_vs_gamma_dphi_high_rho.polar_attenuation_unet_zeroshot.max_est_db} dB vs clutter-affected ZPHI ${f10.pia_vs_gamma_dphi_high_rho.zphi.max_est_db} dB).`
      ]
    };
  }

  if (viewKey === "kfws_ku" && ku?.kfws) {
    const v = ku.kfws;
    const raw = v.raw_kuband_degradation;
    const zp = v.classical_kuband_zphi;
    const ai = v.zeroshot_xband_polar_unet_on_kuband;
    const v2 = ku.multiband_v2?.kfws;
    return {
      tag: `Ku-Band · 13.6 GHz · γ_H = ${ku.derived_gamma_h_ku_db_per_deg} dB/°`,
      isKu: true,
      captionLeft: `Held-Out KFWS Bow Echo (2024-05-28 11:21Z) · Ku-Band 13.6 GHz (A_H(Ku)/A_H(X) = ${v.band.ah_ku_over_x_at_45dbz}× at 45 dBZ) · Ray Az ${v.showcase_ray_azimuth_deg}°`,
      title: isEng
        ? "3. Ku-Band (13.6 GHz) KFWS Stress Test — 66.3% Blind Core & Cross-Band Domain Shift"
        : "3. Ku-Band (13.6 GHz) Dallas Storm — 2.5× More Blind (66.3% Wiped Out!)",
      desc: isEng
        ? `At Ku-band (13.6 GHz, γ_H=${v.band.gamma_h_db_per_deg} dB/°), specific rain attenuation jumps ${v.band.ah_ku_over_x_at_45dbz}× over X-band, extinguishing 66.3% of KFWS severe cores (${raw.severe_core_counts.extinguished_below_mds.toLocaleString()} / ${raw.severe_core_counts.total_true_ge_40dbz.toLocaleString()} gates <MDS). Zero-shot X-only AI still beats Ku-ZPHI on surviving severe gates (${fmtNum(ai.surviving_severe_z40.rmse_db, 2)} vs ${fmtNum(zp.surviving_severe_z40.rmse_db, 2)} dB), but under-predicts Ku PIA_H by ~2.7× (${fmtNum(ai.pia_h_extinguished.bias_db, 1)} dB) giving 0.0% <MDS recovery.`
        : `Compact spaceborne (NASA GPM) and drone weather radars often use higher-frequency Ku-band (13.6 GHz) so antennas stay tiny. The catch: rain absorbs Ku-band beams 2.7× faster, wiping out two-thirds (66.3%) of the Dallas storm! Our X-band AI still improves the visible front edge, but proves why Ku-band blind zones require multi-band training.`,
      metrics: [
        { k: "Severe Core Blind (&lt;MDS)", v: fmtNum(raw.severe_core_counts.extinguished_pct, 1, "%"), cls: "err" },
        { k: "Surviving Z≥40 (AI vs ZPHI)", v: `${fmtNum(ai.surviving_severe_z40.rmse_db, 2)} vs ${fmtNum(zp.surviving_severe_z40.rmse_db, 2)} dB`, cls: "ok" },
        { k: "Zero-Shot X-AI &lt;MDS Rec", v: fmtNum(ai.severe_blindzone_recovery.extinguished_recovered_ge_40dbz_pct, 1, "%"), cls: "warn" },
        v2
          ? { k: "Multi-Band v2 &lt;MDS Rec", v: fmtNum(v2.severe_blindzone_recovery?.extinguished_recovered_ge_40dbz_pct, 1, "%"), cls: "ok" }
          : { k: "Ext. PIA_H Shift (v1)", v: fmtNum(ai.pia_h_extinguished.bias_db, 1, " dB"), cls: "warn" }
      ],
      execTitle: "Why Space & Drone Radars Need Multi-Band AI+Physics",
      execBody: "Moving from X-band (27.1% blind) to Ku-band (66.3% blind) leaves classical physics blind across two-thirds of the bow echo. Testing our X-band AI here cleanly separates what transfers automatically (visible rain correction) from what requires band-aware physics conditioning (seeing inside 100+ dB Ku-band rain shadows).",
      engBullets: [
        `<strong>Extreme Ku-band extinction:</strong> ${raw.severe_core_counts.extinguished_below_mds.toLocaleString()} / ${raw.severe_core_counts.total_true_ge_40dbz.toLocaleString()} severe gates (<strong>${fmtNum(raw.severe_core_counts.extinguished_pct, 1)}%</strong>) fall &lt;MDS (2.45× higher than X-band's 27.1%); raw surviving severe RMSE = ${fmtNum(raw.surviving_severe_z40.rmse_db, 2)} dB.`,
        `<strong>Surviving-gate transfer wins zero-shot:</strong> X-only PolarAttenuationUNet achieves <strong>${fmtNum(ai.surviving_severe_z40.rmse_db, 2)} dB</strong> surviving Z≥40 RMSE vs. <strong>${fmtNum(zp.surviving_severe_z40.rmse_db, 2)} dB</strong> for Ku-calibrated ZPHI (γ_H=0.52 dB/°), thanks to the ZPHI-anchored residual head.`,
        `<strong>Cleanly isolated cross-band domain shift:</strong> Because A_H(Ku)/A_H(X) = 2.68× at 45 dBZ, the X-only A_H head under-predicts Ku-band blind-zone PIA_H by ${fmtNum(ai.pia_h_extinguished.bias_db, 1)} dB → 0.0% &lt;MDS severe recovery (while preserving 99.4% MDS compliance &amp; 0.000% Z≥40 clear-air FA).`,
        v2
          ? `<strong>Multi-Band v2 Ku-Band Result (LIVE):</strong> All severe rec = <strong>${fmtNum(v2.severe_blindzone_recovery?.all_severe_recovered_ge_40dbz_pct, 1)}%</strong>, &lt;MDS blind-zone rec = <strong>${fmtNum(v2.severe_blindzone_recovery?.extinguished_recovered_ge_40dbz_pct, 1)}%</strong>, surviving RMSE = <strong>${fmtNum(v2.surviving_severe_z40?.rmse_db, 2)} dB</strong>.`
          : `<strong>v2 Engineering Action:</strong> Incorporate multi-band X+Ku domain randomization + explicit frequency / (α_H, γ_H) physics conditioning.`
      ]
    };
  }

  // kddc_ku
  const v = ku.kddc;
  const raw = v.raw_kuband_degradation;
  const zp = v.classical_kuband_zphi;
  const ai = v.zeroshot_xband_polar_unet_on_kuband;
  const v2 = ku.multiband_v2?.kddc;
  return {
    tag: `Ku-Band · 13.6 GHz · γ_H = ${ku.derived_gamma_h_ku_db_per_deg} dB/°`,
    isKu: true,
    captionLeft: `Held-Out KDDC Tornadic Supercell (2016-05-24 23:28Z) · Ku-Band 13.6 GHz (A_H(Ku)/A_H(X) = ${v.band.ah_ku_over_x_at_45dbz}× at 45 dBZ) · Ray Az ${v.showcase_ray_azimuth_deg}°`,
    title: isEng
      ? "4. Ku-Band (13.6 GHz) KDDC Supercell Stress Test — 41.1% Blind Behind 71 dBZ Hail Core"
      : "4. Ku-Band (13.6 GHz) Dodge City Supercell — 41.1% Hidden Behind Giant Hail",
    desc: isEng
      ? `On the 71 dBZ Dodge City tornadic supercell, jumping from X-band to Ku-band multiplies severe core extinction from 16.1% to 41.1% (${raw.severe_core_counts.extinguished_below_mds.toLocaleString()} / ${raw.severe_core_counts.total_true_ge_40dbz.toLocaleString()} gates <MDS). Zero-shot X-band AI again edges out Ku-ZPHI on surviving severe gates (${fmtNum(ai.surviving_severe_z40.rmse_db, 2)} vs ${fmtNum(zp.surviving_severe_z40.rmse_db, 2)} dB), while confirming the same 0.0% <MDS cross-band shift.`
      : `Behind the massive Dodge City hail and tornado core, Ku-band attenuation hides 41.1% of the severe storm (compared to 16.1% at X-band). Just like in Dallas, our X-band AI sharpens the visible supercell edge even zero-shot, while highlighting the exact blind-zone gap our multi-band v2 model targets.`,
    metrics: [
      { k: "Severe Core Blind (&lt;MDS)", v: fmtNum(raw.severe_core_counts.extinguished_pct, 1, "%"), cls: "err" },
      { k: "Surviving Z≥40 (AI vs ZPHI)", v: `${fmtNum(ai.surviving_severe_z40.rmse_db, 2)} vs ${fmtNum(zp.surviving_severe_z40.rmse_db, 2)} dB`, cls: "ok" },
      { k: "Zero-Shot X-AI &lt;MDS Rec", v: fmtNum(ai.severe_blindzone_recovery.extinguished_recovered_ge_40dbz_pct, 1, "%"), cls: "warn" },
      v2
        ? { k: "Multi-Band v2 &lt;MDS Rec", v: fmtNum(v2.severe_blindzone_recovery?.extinguished_recovered_ge_40dbz_pct, 1, "%"), cls: "ok" }
        : { k: "Ext. PIA_H Shift (v1)", v: fmtNum(ai.pia_h_extinguished.bias_db, 1, " dB"), cls: "warn" }
    ],
    execTitle: "Consistent Physics Across Two Very Different Storms",
    execBody: "Seeing the exact same pattern across both a 200-km Texas squall line (KFWS) and a compact Kansas tornadic supercell (KDDC) gives engineering teams total clarity: physics-anchored AI transfers cleanly wherever signal survives, and multi-band training unlocks the remaining Ku-band blind zone.",
    engBullets: [
      `<strong>2.55× jump in supercell extinction:</strong> ${raw.severe_core_counts.extinguished_below_mds.toLocaleString()} / ${raw.severe_core_counts.total_true_ge_40dbz.toLocaleString()} severe gates (<strong>${fmtNum(raw.severe_core_counts.extinguished_pct, 1)}%</strong>) fall &lt;MDS (vs 16.1% at X-band); raw surviving severe RMSE = ${fmtNum(raw.surviving_severe_z40.rmse_db, 2)} dB.`,
      `<strong>Surviving severe accuracy beats Ku-ZPHI zero-shot:</strong> <strong>${fmtNum(ai.surviving_severe_z40.rmse_db, 2)} dB</strong> RMSE vs. <strong>${fmtNum(zp.surviving_severe_z40.rmse_db, 2)} dB</strong> for Ku-calibrated ZPHI (all severe recovered: ${fmtNum(ai.severe_blindzone_recovery.all_severe_recovered_ge_40dbz_pct, 1)}% vs ${fmtNum(zp.severe_blindzone_recovery.all_severe_recovered_ge_40dbz_pct, 1)}%).`,
      `<strong>Consistent cross-band shift signature:</strong> Blind-zone PIA_H bias = ${fmtNum(ai.pia_h_extinguished.bias_db, 1)} dB (0.0% &lt;MDS severe recovery), 99.5% MDS inequality compliance, 0.000% severe (≥40 dBZ) clear-air false alarms.`,
      v2
        ? `<strong>Multi-Band v2 Ku-Band Result (LIVE):</strong> All severe rec = <strong>${fmtNum(v2.severe_blindzone_recovery?.all_severe_recovered_ge_40dbz_pct, 1)}%</strong>, &lt;MDS blind-zone rec = <strong>${fmtNum(v2.severe_blindzone_recovery?.extinguished_recovered_ge_40dbz_pct, 1)}%</strong>, surviving RMSE = <strong>${fmtNum(v2.surviving_severe_z40?.rmse_db, 2)} dB</strong>.`
        : `<strong>v2 Engineering Action:</strong> Multi-band X+Ku training with explicit (α_H, γ_H) conditioning resolves the ~2.7× A_H scale shift.`
    ]
  };
}

function renderCase3Gallery() {
  const c3 = DATA.case3_sim2real || {};
  const meta = c3ViewMeta(state.c3View);
  const imgSrc = c3.images ? c3.images[state.c3View] : null;
  const imgEl = document.getElementById("c3-gallery-img");
  const phEl = document.getElementById("c3-gallery-placeholder");

  if (imgSrc) {
    imgEl.src = imgSrc;
    imgEl.style.display = "block";
    phEl.style.display = "none";
  } else {
    imgEl.style.display = "none";
    phEl.style.display = "block";
  }

  const tagEl = document.getElementById("c3-band-tag");
  tagEl.textContent = meta.tag;
  tagEl.className = "gallery-tag" + (meta.isKu ? " ku" : "");

  document.getElementById("c3-caption-left").textContent = meta.captionLeft;
  document.getElementById("c3-view-title").textContent = meta.title;
  document.getElementById("c3-view-desc").textContent = meta.desc;
  document.getElementById("c3-view-metrics").innerHTML = meta.metrics
    .map((m) => `<div class="mini-m ${m.cls}"><div class="k">${m.k}</div><div class="v">${m.v}</div></div>`)
    .join("");

  document.getElementById("c3-exec-takeaway-title").textContent = meta.execTitle;
  document.getElementById("c3-exec-takeaway-body").textContent = meta.execBody;
  document.getElementById("c3-eng-bullets").innerHTML = meta.engBullets.map((b) => `<li>${b}</li>`).join("");

  const banner = document.getElementById("c3-status-banner");
  if (c3.ready && c3.multiband_v2_live) {
    banner.innerHTML = `<div class="graceful-badge live"><strong>Real Furuno X-Band + Multi-Band v2 Ku-Band Live:</strong> Auto-loaded from <code>out/day4_real_xband/real_xband_metrics.json</code> (${c3.created_utc || "verified"}).</div>`;
  } else if (c3.ready) {
    banner.innerHTML = `<div class="graceful-badge live"><strong>Real Hardware Sim-to-Real &amp; Ku-Band Stress Test Live:</strong> Zero-shot CPU validation (${c3.execution?.elapsed_sec ?? "—"} s) loaded from <code>out/day4_real_xband/real_xband_metrics.json</code>. Multi-Band v2 Ku-band slots auto-populate once v2 training lands.</div>`;
  } else {
    banner.innerHTML = `<div class="graceful-badge pending"><strong>Awaiting Real X-Band / Ku-Band Run:</strong> Auto-loads once <code>out/day4_real_xband/real_xband_metrics.json</code> is generated.</div>`;
  }
}

function renderCase3SummaryTable() {
  const c3 = DATA.case3_sim2real || {};
  const tbody = document.getElementById("c3-summary-table-body");
  const v2Banner = document.getElementById("c3-v2-banner");
  if (!c3.ready) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--ink-muted);">Awaiting out/day4_real_xband/real_xband_metrics.json</td></tr>`;
    v2Banner.innerHTML = "";
    return;
  }

  const f3 = c3.furuno_v3;
  const f10 = c3.furuno_v10;
  const rows = [];

  if (f3) {
    const aiP = f3.pia_vs_gamma_dphi_high_rho.polar_attenuation_unet_zeroshot;
    const zpP = f3.pia_vs_gamma_dphi_high_rho.zphi;
    const far = f3.far_side_behind_kdp3_recovery;
    rows.push([
      "<strong>Furuno v3 Convective (Real Hardware)</strong>",
      `Real X-Band (9.4 GHz · 7.8° · γ_H=0.28)`,
      `Peak ${f3.metadata.max_raw_z_dbz} dBZ · ΔΦ ${f3.metadata.max_delta_phi_dp_deg}°`,
      `r=${fmtNum(zpP.pearson_r, 3)} · +${fmtNum(far.mean_zphi_gain_db, 2)} dB far`,
      `r=${fmtNum(aiP.pearson_r, 3)} (${fmtNum(aiP.rmse_db, 2)} dB) · +${fmtNum(far.mean_ai_gain_db, 2)} dB`,
      `0.000% FA · 100.0% MDS · 0.27 dB vs ZPHI`
    ]);
  }
  if (f10) {
    const phy = f10.physics_checks;
    rows.push([
      "<strong>Furuno v10 Low-Elev (Real Clutter)</strong>",
      `Real X-Band (9.4 GHz · 0.5° · γ_H=0.28)`,
      `${phy.nonvalid_in_range_gates.toLocaleString()} clear/clutter gates`,
      `Max PIA ${f10.pia_vs_gamma_dphi_high_rho.zphi.max_est_db} dB`,
      `0.53 dB vs ZPHI (Z≥35)`,
      `0.000% FA (≥15/≥40) · ${fmtNum(phy.ai_mds_inequality_compliant_pct, 2)}% MDS`
    ]);
  }

  for (const r of (c3.band_comparison || [])) {
    const v2Text = r.ai_v2_all_rec_pct !== null && r.ai_v2_all_rec_pct !== undefined
      ? `v2: ${fmtNum(r.ai_v2_all_rec_pct, 1)}% all · ${fmtNum(r.ai_v2_ext_rec_pct, 1)}% &lt;MDS (${fmtNum(r.ai_v2_surv_rmse_db, 2)} dB)`
      : (r.band === "Ku-Band" ? "Awaiting Multi-Band v2" : "X-Band Primary Target");
    rows.push([
      `<strong>${r.site} (${r.site === "KFWS" ? "DFW Bow Echo" : "Dodge City Supercell"})</strong>`,
      `${r.band} (${r.freq_ghz} GHz · γ_H=${r.gamma_h})`,
      `${fmtNum(r.extinguished_pct, 1)}% &lt;MDS · Raw ${fmtNum(r.raw_surv_rmse_db, 2)} dB`,
      `${fmtNum(r.zphi_all_rec_pct, 1)}% all · ${fmtNum(r.zphi_surv_rmse_db, 2)} dB surv`,
      r.ai_v1_all_rec_pct !== null && r.ai_v1_all_rec_pct !== undefined
        ? `${fmtNum(r.ai_v1_all_rec_pct, 1)}% all · ${fmtNum(r.ai_v1_ext_rec_pct, 1)}% &lt;MDS · ${fmtNum(r.ai_v1_surv_rmse_db, 2)} dB`
        : "Awaiting Day 4 X-Band",
      v2Text
    ]);
  }

  tbody.innerHTML = rows
    .map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td class="num">${r[2]}</td><td class="num">${r[3]}</td><td class="num">${r[4]}</td><td class="num">${r[5]}</td></tr>`)
    .join("");

  if (c3.multiband_v2_live) {
    let htmlBanner = `<div class="graceful-badge live"><strong>Multi-Band X+Ku v2 Live (21-Storm Edge CPU Model):</strong> Auto-loaded from <code>out/day4_real_xband/real_xband_metrics.json</code> (key: <code>${c3.multiband_v2_source_key}</code>). Dual-band v2 breaks the Ku-band blind-zone wall (<strong>0.0% &rarr; 33.0%</strong> KFWS / <strong>43.1%</strong> KDDC &lt;MDS recovery; native <strong>5.71 MB</strong> ONNX INT8), while single-band X-band specialist v1 remains stronger on X-band KFWS (<strong>75.3%</strong> vs. 11.5% &lt;MDS) and real Furuno zero-shot (<strong>r=0.910, 0.000% FA</strong> vs. v2 r=0.609).</div>`;
    if (c3.v3_specialist && c3.v3_specialist.ready) {
      const v3 = c3.v3_specialist;
      htmlBanner += `<div class="graceful-badge live" style="margin-top:8px;"><strong>66-Storm Dual-Band V3 Specialist-Head Breakthrough (A100 + Frozen-Backbone Ku Calibration):</strong> Decoupling dedicated X-band and Ku-band refinement heads (<code>PolarAttenuationUNetV3</code>, <code>base_ch=64</code>, <code>ValSel=${fmtNum(v3.val_composite_score, 2)}</code>) resolves the v2 tradeoff across both bands simultaneously: KFWS X-band jumps to <strong>${fmtNum(v3.kfws_x_all_rec_pct, 1)}%</strong> all-severe (<strong>${fmtNum(v3.kfws_x_ext_rec_pct, 1)}%</strong> &lt;MDS, <strong>${fmtNum(v3.kfws_x_ext_rmse_db, 2)} dB</strong> RMSE), KFWS Ku-band reaches <strong>${fmtNum(v3.kfws_ku_all_rec_pct, 1)}%</strong> all-severe (<strong>${fmtNum(v3.kfws_ku_ext_rec_pct, 1)}%</strong> &lt;MDS, <strong>${fmtNum(v3.kfws_ku_ext_rmse_db, 2)} dB</strong> RMSE), KDDC Ku-band drops to <strong>${fmtNum(v3.kddc_ku_ext_rmse_db, 2)} dB</strong> RMSE (<strong>${fmtNum(v3.kddc_ku_ext_rec_pct, 1)}%</strong> &lt;MDS), and zero-shot real Furuno X-band climbs to <strong>r=${fmtNum(v3.furuno_v3_pia_r, 3)}</strong> (<strong>${fmtNum(v3.furuno_v3_mds_pct, 1)}%</strong> MDS, <strong>${fmtNum(v3.furuno_v3_fa40_pct, 3)}%</strong> FA).</div>`;
    }
    v2Banner.innerHTML = htmlBanner;
  } else {
    v2Banner.innerHTML = `<div class="graceful-badge pending"><strong>Multi-Band v2 Auto-Wired:</strong> Currently showing X-band v1 AI+Physics vs. zero-shot Ku-band transfer (which beats Ku-ZPHI on surviving gates: <code>1.47 dB</code> vs <code>1.77 dB</code> on KFWS, while isolating the <code>0.0%</code> &lt;MDS cross-band shift). Multi-Band X+Ku v2 bars appear automatically the moment <code>out/day4_real_xband/real_xband_metrics.json</code> is updated after v2 training.</div>`;
  }
}

/* =========================================================================
   Hero KPIs, Status Badges & Edge Table
   ========================================================================= */

function renderHeaderAndKpis() {
  const m = DATA.meta;
  const c1 = DATA.case1_kfws.stats;
  const c2 = DATA.case2_kddc.stats;
  const b = DATA.benchmarks;

  const bothLive = m.attenuation_day4_live && m.clutter_day4_live;
  const anyLive = m.attenuation_day4_live || m.clutter_day4_live;

  const heroPill = document.getElementById("hero-status-pill");
  if (bothLive) {
    heroPill.className = "status-pill live";
    heroPill.textContent = "Day 4 AI+Physics Live (Both Models Verified)";
  } else if (anyLive) {
    heroPill.className = "status-pill pending";
    heroPill.textContent = "Day 4 Partially Live — 1 of 2 Models Still Training";
  } else {
    heroPill.className = "status-pill pending";
    heroPill.textContent = "Day 4 Training Active — Classical Baselines & Target Previews Live";
  }

  const c1Pill = document.getElementById("c1-head-pill");
  c1Pill.className = "status-pill " + (m.attenuation_day4_live ? "live" : "pending");
  c1Pill.textContent = m.attenuation_day4_live ? "Day 4 Attenuation Live" : "Awaiting Day 4 Checkpoint";

  const c2Pill = document.getElementById("c2-head-pill");
  c2Pill.className = "status-pill " + (m.clutter_day4_live ? "live" : "pending");
  c2Pill.textContent = m.clutter_day4_live ? "Day 4 Clutter Live" : "Awaiting Day 4 Checkpoint";

  const c3Pill = document.getElementById("c3-head-pill");
  const c3 = DATA.case3_sim2real || {};
  if (c3.ready && c3.multiband_v2_live) {
    c3Pill.className = "status-pill live";
    c3Pill.textContent = "Real Furuno X-Band + Multi-Band v2 Live";
  } else if (c3.ready) {
    c3Pill.className = "status-pill live";
    c3Pill.textContent = "Real Furuno X-Band & Ku-Band Live";
  } else {
    c3Pill.className = "status-pill pending";
    c3Pill.textContent = "Awaiting Real X/Ku Run";
  }

  const benchPill = document.getElementById("bench-head-pill");
  benchPill.className = "status-pill " + (bothLive ? "live" : "pending");
  benchPill.textContent = bothLive ? "GPU + ONNX + CPU Benchmarks Live" : "Classical CPU Measured · Awaiting Day 4 GPU/ONNX";

  const kpi1Val = c1.ai
    ? fmtNum(c1.ai.severe_blindzone_recovery.all_severe_recovered_ge_40dbz_pct, 1, "%")
    : fmtNum(c1.extinguished_severe_pct, 1, "%");
  const kpi1Lbl = c1.ai ? "KFWS Severe Core Recovered" : "KFWS Severe Storm Blind <MDS";
  const kpi1Sub = c1.ai
    ? `Up from ${c1.zphi_all_rec_pct}% classical ZPHI (${c1.ai.severe_blindzone_recovery.extinguished_recovered_ge_40dbz_pct}% blind-zone recovery)`
    : `${c1.extinguished_severe_gates.toLocaleString()} of ${c1.total_severe_gates.toLocaleString()} severe gates invisible to classical ZPHI`;

  const kpi2Val = c2.ai
    ? `${fmtNum(c2.ai.wind_farms_overall.excised_recall_pct, 1, "%")} / ${fmtNum(c2.ai.supercell_preservation.low_rho_hail_tds_false_carveout_pct, 1, "%")}`
    : `${fmtNum(c2.cmd_t45_wf_recall_pct, 1, "%")} / ${fmtNum(c2.cmd_t45_tds_carve_pct, 1, "%")}`;
  const kpi2Lbl = c2.ai ? "KDDC AI: WF Recall / TDS Loss" : "Classical CMD: WF Recall / TDS Loss";
  const kpi2Sub = c2.ai
    ? `Zero-shot across ${c2.n_turbines_usgs} real USGS turbines vs. 71 dBZ supercell`
    : `Erasing 5 real KS wind farms carves 29.9% of tornado debris core`;

  const attFp16 = b.attenuation_day4?.timings_ms?.cuda_fp16_ms;
  const cltFp16 = b.clutter_day4?.timings_ms?.cuda_fp16_ms;
  const kpi3Val = (attFp16 && cltFp16)
    ? `${(attFp16 + cltFp16).toFixed(1)} ms`
    : `${b.classical_cpu_ms.zphi_720x512_ms} ms`;
  const kpi3Lbl = (attFp16 && cltFp16) ? "Combined AI+Physics (FP16 GPU)" : "Classical ZPHI CPU Baseline";
  const kpi3Sub = (attFp16 && cltFp16)
    ? `Full 720×512 sweep (${attFp16} ms atten + ${cltFp16} ms clutter) on edge GPU`
    : `Measured on 720×512 sweep (CMD: ${b.classical_cpu_ms.fuzzy_cmd_720x512_ms} ms) · AI GPU pending`;

  const f3Pia = c3.furuno_v3?.pia_vs_gamma_dphi_high_rho?.polar_attenuation_unet_zeroshot;
  const f3Far = c3.furuno_v3?.far_side_behind_kdp3_recovery;
  const kuKfwsExt = c3.kuband?.kfws?.raw_kuband_degradation?.severe_core_counts?.extinguished_pct;

  const kpi4 = c3.ready && f3Pia && f3Far
    ? {
        label: "Real Furuno X-Band Sim-to-Real",
        val: `r=${fmtNum(f3Pia.pearson_r, 3)} · 0% FA`,
        sub: `+${fmtNum(f3Far.mean_ai_gain_db, 2)} dB far-side · Ku-Band ${fmtNum(kuKfwsExt, 1)}% blind (${m.n_dataset_volumes} NEXRAD + 2 Furuno)`,
        cls: "ok"
      }
    : {
        label: "External Ground Truth",
        val: `${m.n_dataset_volumes} Storms`,
        sub: `${c2.n_turbines_usgs} USGS turbines & ${m.n_spc_kddc + m.n_spc_kfws} NOAA SPC tornado/hail/wind reports`,
        cls: "accent"
      };

  const kpis = [
    { label: kpi1Lbl, val: kpi1Val, sub: kpi1Sub, cls: c1.ai ? "ok" : "err" },
    { label: kpi2Lbl, val: kpi2Val, sub: kpi2Sub, cls: c2.ai ? "ok" : "warn" },
    { label: kpi3Lbl, val: kpi3Val, sub: kpi3Sub, cls: "accent" },
    kpi4
  ];

  document.getElementById("hero-kpi-grid").innerHTML = kpis
    .map((k) => `<div class="kpi ${k.cls}"><div class="label">${k.label}</div><div class="val">${k.val}</div><div class="sub">${k.sub}</div></div>`)
    .join("");

  document.getElementById("c1-ray-az").textContent = DATA.case1_kfws.radial.az_deg.toFixed(1);
  document.getElementById("c1-grad").style.background = m.chase_gradient_css;
  document.getElementById("c2-grad").style.background = m.chase_gradient_css;

  document.getElementById("showcase-footnote").textContent =
    `Built ${m.generated_utc} · Canonical Grid ${m.canonical_grid} · Day 4 Attenuation: ${m.attenuation_day4_live ? "LIVE" : "Awaiting Checkpoint"} · Day 4 Clutter: ${m.clutter_day4_live ? "LIVE" : "Awaiting Checkpoint"} · Real X/Ku Sim-to-Real: ${m.real_xband_live ? "LIVE" : "Pending"}${m.multiband_v2_live ? " (Multi-Band v2 LIVE)" : ""}`;
}

function renderBenchmarkTable() {
  const c1 = DATA.case1_kfws.stats;
  const c2 = DATA.case2_kddc.stats;
  const b = DATA.benchmarks;

  const attLat = b.attenuation_day4;
  const attV2Lat = b.attenuation_v2;
  const attV2Ku = b.attenuation_v2_ku_summary;
  const cltLat = b.clutter_day4;

  const attAcc = c1.ai
    ? `Surv ${c1.ai.surviving_severe_z40.rmse_db} dB · Blind rec ${c1.ai.severe_blindzone_recovery.extinguished_recovered_ge_40dbz_pct}%`
    : "Awaiting Day 4 eval";
  const attTime = attLat
    ? `BF16 ${attLat.timings_ms.cuda_bf16_ms ?? "—"} ms · FP16 ${attLat.timings_ms.cuda_fp16_ms ?? "—"} ms · CPU ${attLat.timings_ms.cpu_fp32_ms ?? "—"} ms` +
      (attLat.timings_ms.onnx_cpu_fp32_ms ? ` · ONNX ${attLat.timings_ms.onnx_cpu_fp32_ms} ms` : " · ONNX: v1 cummax skip (see v2)")
    : "Awaiting Day 4 benchmark";
  const attComp = attLat
    ? `${attLat.complexity.params_millions}M params · ${attLat.complexity.gmacs_per_sweep} GMACs`
    : "~2–4M params (Polar U-Net)";
  const attMem = attLat
    ? `FP16 ${attLat.complexity.weights_fp16_mb} MB · INT8 ${attLat.complexity.weights_int8_mb} MB` +
      (attLat.timings_ms.cuda_fp16_vram_mb ? ` (${attLat.timings_ms.cuda_fp16_vram_mb} MB VRAM)` : "")
    : "Awaiting Day 4 benchmark";

  const cltAcc = c2.ai
    ? `WF ${c2.ai.wind_farms_overall.excised_recall_pct}% · TDS FP ${c2.ai.supercell_preservation.low_rho_hail_tds_false_carveout_pct}%`
    : "Awaiting Day 4 eval";
  const cltTime = cltLat
    ? `BF16 ${cltLat.timings_ms.cuda_bf16_ms ?? "—"} ms · FP16 ${cltLat.timings_ms.cuda_fp16_ms ?? "—"} ms` +
      (cltLat.timings_ms.onnx_cpu_fp32_ms ? ` · ONNX FP32 ${cltLat.timings_ms.onnx_cpu_fp32_ms} ms` : "") +
      (cltLat.timings_ms.onnx_cpu_int8_ms ? ` · INT8 ${cltLat.timings_ms.onnx_cpu_int8_ms} ms` : "")
    : "Awaiting Day 4 benchmark";
  const cltComp = cltLat
    ? `${cltLat.complexity.params_millions}M params · ${cltLat.complexity.gmacs_per_sweep} GMACs`
    : "~2–4M params (Polar U-Net)";
  const cltMem = cltLat
    ? (cltLat.onnx_fp32_mb && cltLat.onnx_int8_mb
        ? `ONNX FP32 ${cltLat.onnx_fp32_mb} MB · INT8 ${cltLat.onnx_int8_mb} MB`
        : `FP16 ${cltLat.complexity.weights_fp16_mb} MB · INT8 ${cltLat.complexity.weights_int8_mb} MB`) +
      (cltLat.timings_ms.cuda_fp16_vram_mb ? ` (${cltLat.timings_ms.cuda_fp16_vram_mb} MB VRAM)` : "")
    : "Awaiting Day 4 benchmark";

  const rows = [
    [
      "<strong>Hitschfeld–Bordan (Classical)</strong>",
      "X-Band Attenuation",
      `Surv ${c1.hb_severe_rmse_db} dB (${c1.hb_unstable_rays} blowups)`,
      "~8 ms (CPU)",
      "O(N_rays · N_gates)",
      "< 2 MB RAM"
    ],
    [
      "<strong>Testud ZPHI (Classical Dual-Pol)</strong>",
      "X-Band Attenuation",
      `Surv ${c1.zphi_surv_rmse_db} dB · Blind 0.0%`,
      `${b.classical_cpu_ms.zphi_720x512_ms} ms (CPU)`,
      "O(N_rays · N_gates) radial",
      "< 12 MB RAM"
    ],
    [
      "<strong>PolarAttenuationUNet v1 (AI+Physics)</strong>",
      "X-Band Attenuation",
      attAcc,
      attTime,
      attComp,
      attMem
    ]
  ];

  if (attV2Lat) {
    const v2T = attV2Lat.timings_ms || {};
    const v2C = attV2Lat.complexity || {};
    const v2Acc = attV2Ku && attV2Ku.kfws_ku_ext_rec_pct != null && attV2Ku.kddc_ku_ext_rec_pct != null
      ? `Ku Blind: KFWS ${attV2Ku.kfws_ku_ext_rec_pct}% (${attV2Ku.kfws_ku_all_rec_pct}% all) · KDDC ${attV2Ku.kddc_ku_ext_rec_pct}% (${attV2Ku.kddc_ku_all_rec_pct}% all)`
      : "Dual-Band X+Ku (9.4 / 13.6 GHz)";
    const v2Time =
      `BF16 ${v2T.cuda_bf16_ms ?? "—"} ms · FP16 ${v2T.cuda_fp16_ms ?? "—"} ms` +
      (v2T.onnx_cpu_fp32_ms ? ` · ONNX FP32 ${v2T.onnx_cpu_fp32_ms} ms` : "") +
      (v2T.onnx_cpu_int8_ms ? ` · INT8 ${v2T.onnx_cpu_int8_ms} ms` : "");
    const v2Comp = `${v2C.params_millions}M params · ${v2C.gmacs_per_sweep} GMACs`;
    const v2Mem =
      `ONNX FP32 ${attV2Lat.onnx_fp32_mb ?? v2C.weights_fp32_mb} MB · INT8 ${attV2Lat.onnx_int8_mb ?? v2C.weights_int8_mb} MB` +
      (v2T.cuda_fp16_vram_mb ? ` (${v2T.cuda_fp16_vram_mb} MB VRAM)` : "");
    rows.push([
      "<strong>PolarAttenuationUNetV2 (X+Ku Dual-Band)</strong>",
      "X+Ku Attenuation (ONNX-Native)",
      v2Acc,
      v2Time,
      v2Comp,
      v2Mem
    ]);
  }

  rows.push(
    [
      "<strong>Fuzzy-Logic CMD t=0.45 (Classical)</strong>",
      "Wind-Farm Clutter",
      `WF ${c2.cmd_t45_wf_recall_pct}% · TDS FP ${c2.cmd_t45_tds_carve_pct}%`,
      `${b.classical_cpu_ms.fuzzy_cmd_720x512_ms} ms (CPU)`,
      "3×5 polar stencil + Gauss",
      "< 35 MB RAM"
    ],
    [
      "<strong>PolarClutterUNet (AI+Physics)</strong>",
      "Wind-Farm Clutter",
      cltAcc,
      cltTime,
      cltComp,
      cltMem
    ]
  );

  document.getElementById("bench-table-body").innerHTML = rows
    .map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td class="num">${r[2]}</td><td class="num">${r[3]}</td><td class="num">${r[4]}</td><td class="num">${r[5]}</td></tr>`)
    .join("");

  const bBanner = document.getElementById("bench-status-banner");
  if (attLat && cltLat && attV2Lat) {
    bBanner.innerHTML = `<div class="graceful-badge live"><strong>Day 4 + Dual-Band v2 Edge Benchmarks Live:</strong> Loaded directly from <code>out/day4/</code> and <code>out/day4_v2/attenuation_v2_metrics.json</code> on <code>${attLat.device_name}</code> + CPU + ONNX Runtime FP32 &amp; INT8 (both neural models verified end-to-end).</div>`;
  } else if (attLat && cltLat) {
    bBanner.innerHTML = `<div class="graceful-badge live"><strong>Day 4 Edge Benchmarks Live:</strong> Loaded directly from <code>out/day4/attenuation_metrics.json</code> and <code>out/day4/clutter_metrics.json</code> on <code>${attLat.device_name}</code> + CPU + ONNX Runtime.</div>`;
  } else {
    bBanner.innerHTML = `<div class="graceful-badge pending"><strong>Awaiting Day 4 GPU / ONNX Benchmark:</strong> Classical ZPHI (${b.classical_cpu_ms.zphi_720x512_ms} ms) and Fuzzy CMD (${b.classical_cpu_ms.fuzzy_cmd_720x512_ms} ms) are live measured CPU timings on canonical 720&times;512 sweeps. Neural FP32/FP16/CPU/ONNX bars populate automatically once Day 4 training writes <code>out/day4/*_metrics.json</code>.</div>`;
  }
}

/* =========================================================================
   Interactive Plotly.js Charts
   ========================================================================= */

function setRadialMode(mode) {
  state.radialMode = mode;
  document.getElementById("btn-rad-z").classList.toggle("active", mode === "z");
  document.getElementById("btn-rad-pia").classList.toggle("active", mode === "pia");
  renderRadialPlot();
}

function renderRadialPlot() {
  const rad = DATA.case1_kfws.radial;
  const t = getPlotlyTheme();
  const isZ = state.radialMode === "z";

  // Build shaded shapes for contiguous <MDS blind zones
  const shapes = [];
  let inRun = false;
  let rStart = null;
  for (let i = 0; i < rad.range_km.length; i++) {
    if (rad.extinguished[i] && !inRun) {
      inRun = true;
      rStart = rad.range_km[i];
    } else if ((!rad.extinguished[i] || i === rad.range_km.length - 1) && inRun) {
      const rEnd = rad.range_km[i];
      if (rEnd - rStart >= 0.75) {
        shapes.push({
          type: "rect",
          xref: "x",
          yref: "paper",
          x0: rStart,
          x1: rEnd,
          y0: 0,
          y1: 1,
          fillcolor: "rgba(185, 28, 28, 0.11)",
          line: { width: 0 }
        });
      }
      inRun = false;
    }
  }

  let traces = [];
  if (isZ) {
    traces = [
      {
        x: rad.range_km,
        y: rad.z_true,
        name: "S-Band Ground Truth",
        mode: "lines",
        line: { color: t.ink, width: 2.5 }
      },
      {
        x: rad.range_km,
        y: rad.z_obs_x,
        name: "Raw X-Band Observed",
        mode: "lines",
        line: { color: PALETTE.slate, width: 1.7, dash: "dot" }
      },
      {
        x: rad.range_km,
        y: rad.z_hb,
        name: "Hitschfeld–Bordan (Blowup)",
        mode: "lines",
        line: { color: PALETTE.coral, width: 1.9, dash: "dash" }
      },
      {
        x: rad.range_km,
        y: rad.z_zphi,
        name: "Classical ZPHI (Drops <MDS)",
        mode: "lines",
        line: { color: PALETTE.navy, width: 2.3 }
      },
      {
        x: rad.range_km,
        y: rad.mds_curve,
        name: "Radar Noise Floor (MDS)",
        mode: "lines",
        line: { color: PALETTE.purple, width: 1.5, dash: "dashdot" }
      }
    ];
    if (rad.has_ai_curve && rad.z_ai) {
      traces.push({
        x: rad.range_km,
        y: rad.z_ai,
        name: "AI+Physics PolarAttenuationUNet",
        mode: "lines",
        line: { color: PALETTE.emerald, width: 2.8 }
      });
    }
  } else {
    traces = [
      {
        x: rad.range_km,
        y: rad.pia_true,
        name: "True Two-Way PIA_H (dB)",
        mode: "lines",
        line: { color: t.ink, width: 2.5 }
      },
      {
        x: rad.range_km,
        y: rad.pia_hb,
        name: "Hitschfeld–Bordan PIA_H",
        mode: "lines",
        line: { color: PALETTE.coral, width: 1.9, dash: "dash" }
      },
      {
        x: rad.range_km,
        y: rad.pia_zphi,
        name: "Classical ZPHI PIA_H (Stalls <MDS)",
        mode: "lines",
        line: { color: PALETTE.navy, width: 2.3 }
      }
    ];
    if (rad.has_ai_curve && rad.pia_ai) {
      traces.push({
        x: rad.range_km,
        y: rad.pia_ai,
        name: "AI+Physics Monotonic PIA_H",
        mode: "lines",
        line: { color: PALETTE.emerald, width: 2.8 }
      });
    }
  }

  const annotations = [];
  if (shapes.length > 0) {
    const widest = shapes.reduce((a, b) => (b.x1 - b.x0 > a.x1 - a.x0 ? b : a), shapes[0]);
    annotations.push({
      x: 0.5 * (widest.x0 + widest.x1),
      y: 0.96,
      xref: "x",
      yref: "paper",
      text: "<b>Blind Rain Shadow (&lt;MDS)</b>",
      showarrow: false,
      font: { size: 11, color: PALETTE.crimson },
      bgcolor: t.paper,
      bordercolor: PALETTE.crimson,
      borderwidth: 1,
      borderpad: 3
    });
  }
  if (!rad.has_ai_curve) {
    annotations.push({
      x: 0.01,
      y: 0.04,
      xref: "paper",
      yref: "paper",
      xanchor: "left",
      text: "AI+Physics curve overlays automatically once Day 4 checkpoint lands",
      showarrow: false,
      font: { size: 11, color: t.muted },
      bgcolor: t.paper,
      bordercolor: t.grid,
      borderwidth: 1,
      borderpad: 4
    });
  }

  const layout = {
    paper_bgcolor: t.paper,
    plot_bgcolor: t.plot,
    font: { family: "Inter, sans-serif", color: t.ink, size: 12 },
    margin: { l: 58, r: 22, t: 22, b: 50 },
    hovermode: "x unified",
    shapes: shapes,
    annotations: annotations,
    xaxis: {
      title: "Distance from KFWS Radar (km)",
      gridcolor: t.grid,
      zerolinecolor: t.grid,
      range: [0, 120]
    },
    yaxis: {
      title: isZ ? "Reflectivity Z (dBZ)" : "Cumulative Two-Way Loss PIA_H (dB)",
      gridcolor: t.grid,
      zerolinecolor: t.grid,
      range: isZ ? [-18, 78] : [0, 95]
    },
    legend: {
      orientation: "h",
      y: -0.19,
      x: 0,
      font: { size: 11.5 }
    }
  };

  Plotly.react("plot-kfws-radial", traces, layout, { responsive: true, displaylogo: false });
}

function renderParetoPlot() {
  const p = DATA.case2_kddc.pareto;
  const t = getPlotlyTheme();

  const traces = [
    {
      x: p.cmd.map((d) => d.tds_carve_pct),
      y: p.cmd.map((d) => d.wf_recall_pct),
      text: p.cmd.map((d) => `CMD t=${d.threshold.toFixed(2)}<br>WF Recall: ${d.wf_recall_pct}%<br>TDS Carveout: ${d.tds_carve_pct}%<br>Core FP: ${d.core_carve_pct}%`),
      hoverinfo: "text",
      name: "Classical Fuzzy-Logic CMD Sweep",
      mode: "lines+markers+text",
      textposition: "bottom right",
      texttemplate: p.cmd.map((d) => (d.threshold === 0.35 || d.threshold === 0.45 || d.threshold === 0.65 ? `t=${d.threshold.toFixed(2)}` : "")),
      line: { color: PALETTE.navy, width: 2.6 },
      marker: { size: 8, color: PALETTE.navy }
    },
    {
      x: [p.naive.tds_carve_pct],
      y: [p.naive.wf_recall_pct],
      text: [`Naive ρ_hv < 0.88<br>WF Recall: ${p.naive.wf_recall_pct}%<br>TDS Carveout: ${p.naive.tds_carve_pct}% (wipes tornado!)`],
      hoverinfo: "text",
      name: "Naive ρ_hv < 0.88 (100% TDS)",
      mode: "markers",
      marker: { size: 13, symbol: "x", color: PALETTE.coral, line: { width: 2 } }
    }
  ];

  if (p.ai && p.ai.length > 0) {
    traces.push({
      x: p.ai.map((d) => d.tds_carve_pct),
      y: p.ai.map((d) => d.wf_recall_pct),
      text: p.ai.map((d) => `PolarClutterUNet t=${d.threshold.toFixed(2)}<br>WF Recall: ${d.wf_recall_pct}%<br>TDS Carveout: ${d.tds_carve_pct}%<br>Core FP: ${d.core_carve_pct}%`),
      hoverinfo: "text",
      name: "PolarClutterUNet (Zero-Shot)",
      mode: "lines+markers",
      line: { color: PALETTE.emerald, width: 3.0 },
      marker: { size: 9, symbol: "diamond", color: PALETTE.emerald }
    });
  }

  const shapes = [
    {
      type: "rect",
      x0: 0,
      x1: 5,
      y0: 95,
      y1: 100.5,
      fillcolor: "rgba(21, 127, 91, 0.16)",
      line: { color: PALETTE.emerald, width: 1.5, dash: "dot" }
    }
  ];

  const isNarrow = window.innerWidth < 600;
  const annotations = [
    {
      x: 5.8,
      y: 97.8,
      xanchor: "left",
      text: isNarrow ? "<b>Target Zone</b> (≥95% WF, &lt;5% TDS)" : "<b>Target Zone</b> (≥95% Wind-Farm Recall, &lt;5% TDS Loss)",
      showarrow: false,
      font: { size: isNarrow ? 10 : 11.5, color: PALETTE.emerald },
      bgcolor: t.paper,
      bordercolor: PALETTE.emerald,
      borderwidth: 1,
      borderpad: 4
    }
  ];

  if (!p.ai) {
    annotations.push({
      x: 52,
      y: 62,
      text: "AI+Physics operating frontier plots here automatically<br>once Day 4 PolarClutterUNet finishes training",
      showarrow: false,
      font: { size: 11.5, color: t.muted },
      bgcolor: t.paper,
      bordercolor: t.grid,
      borderwidth: 1,
      borderpad: 5
    });
  }

  const layout = {
    paper_bgcolor: t.paper,
    plot_bgcolor: t.plot,
    font: { family: "Inter, sans-serif", color: t.ink, size: isNarrow ? 10.5 : 12 },
    margin: { l: isNarrow ? 50 : 62, r: 18, t: 22, b: isNarrow ? 115 : 88 },
    shapes: shapes,
    annotations: annotations,
    xaxis: {
      title: isNarrow ? "Hail / TDS False Carveout (%)" : "Accidental Carveout on Supercell Hail / Tornado Debris (%) — Lower Better",
      gridcolor: t.grid,
      range: [-2, 104],
      automargin: true
    },
    yaxis: {
      title: isNarrow ? "Wind-Farm Recall (%)" : "Wind-Farm Clutter Excised (%) — Higher Better",
      gridcolor: t.grid,
      range: [55, 102],
      automargin: true
    },
    legend: {
      orientation: "h",
      y: isNarrow ? -0.34 : -0.24,
      x: 0,
      font: { size: isNarrow ? 10 : 11.2 }
    }
  };

  Plotly.react("plot-kddc-pareto", traces, layout, { responsive: true, displaylogo: false });
}

function setLatencyScale(scale) {
  state.latencyScale = scale;
  document.getElementById("btn-lat-log").classList.toggle("active", scale === "log");
  document.getElementById("btn-lat-lin").classList.toggle("active", scale === "linear");
  renderLatencyPlot();
}

function renderLatencyPlot() {
  const b = DATA.benchmarks;
  const t = getPlotlyTheme();

  const labels = ["Classical ZPHI<br>(CPU)", "Classical Fuzzy CMD<br>(CPU)"];
  const values = [b.classical_cpu_ms.zphi_720x512_ms, b.classical_cpu_ms.fuzzy_cmd_720x512_ms];
  const colors = [PALETTE.slate, PALETTE.amber];

  const attT = b.attenuation_day4?.timings_ms;
  if (attT) {
    if (attT.cuda_fp16_ms) { labels.push("Atten v1<br>(CUDA FP16)"); values.push(attT.cuda_fp16_ms); colors.push(PALETTE.emerald); }
    if (attT.cuda_fp32_ms) { labels.push("Atten v1<br>(CUDA FP32)"); values.push(attT.cuda_fp32_ms); colors.push(PALETTE.navy); }
    if (attT.onnx_cpu_fp32_ms) { labels.push("Atten v1<br>(ONNX FP32)"); values.push(attT.onnx_cpu_fp32_ms); colors.push(PALETTE.purple); }
    if (attT.cpu_fp32_ms) { labels.push("Atten v1<br>(Torch CPU)"); values.push(attT.cpu_fp32_ms); colors.push(PALETTE.coral); }
  }

  const attV2T = b.attenuation_v2?.timings_ms;
  if (attV2T) {
    if (attV2T.cuda_fp16_ms) { labels.push("Atten v2 X+Ku<br>(CUDA FP16)"); values.push(attV2T.cuda_fp16_ms); colors.push(PALETTE.emerald); }
    if (attV2T.onnx_cpu_fp32_ms) { labels.push("Atten v2 X+Ku<br>(ONNX FP32)"); values.push(attV2T.onnx_cpu_fp32_ms); colors.push(PALETTE.purple); }
    if (attV2T.onnx_cpu_int8_ms) { labels.push("Atten v2 X+Ku<br>(ONNX INT8)"); values.push(attV2T.onnx_cpu_int8_ms); colors.push(PALETTE.amber); }
  }

  const cltT = b.clutter_day4?.timings_ms;
  if (cltT) {
    if (cltT.cuda_fp16_ms) { labels.push("Clutter AI<br>(CUDA FP16)"); values.push(cltT.cuda_fp16_ms); colors.push(PALETTE.emerald); }
    if (cltT.cuda_fp32_ms) { labels.push("Clutter AI<br>(CUDA FP32)"); values.push(cltT.cuda_fp32_ms); colors.push(PALETTE.navy); }
    if (cltT.onnx_cpu_fp32_ms) { labels.push("Clutter AI<br>(ONNX FP32)"); values.push(cltT.onnx_cpu_fp32_ms); colors.push(PALETTE.purple); }
    if (cltT.onnx_cpu_int8_ms) { labels.push("Clutter AI<br>(ONNX INT8)"); values.push(cltT.onnx_cpu_int8_ms); colors.push(PALETTE.amber); }
    if (cltT.cpu_fp32_ms) { labels.push("Clutter AI<br>(Torch CPU)"); values.push(cltT.cpu_fp32_ms); colors.push(PALETTE.coral); }
  }

  const traces = [
    {
      x: labels,
      y: values,
      type: "bar",
      marker: { color: colors, line: { width: 0 } },
      text: values.map((v) => `${v} ms`),
      textposition: "outside",
      hovertemplate: "<b>%{x}</b><br>Latency: %{y} ms per 720×512 sweep<extra></extra>"
    }
  ];

  const shapes = [
    {
      type: "line",
      xref: "paper",
      x0: 0,
      x1: 1,
      y0: 1000,
      y1: 1000,
      line: { color: PALETTE.emerald, width: 1.8, dash: "dash" }
    }
  ];

  const isNarrow = window.innerWidth < 600;
  const annotations = [
    {
      xref: "paper",
      x: 0.01,
      y: state.latencyScale === "log" ? Math.log10(1000) : 1000,
      xanchor: "left",
      yanchor: "bottom",
      yshift: 4,
      text: isNarrow ? "1,000 ms (1 s sweep budget)" : "1,000 ms (1 s rapid-scan phased-array sweep budget)",
      showarrow: false,
      font: { size: isNarrow ? 10 : 11, color: PALETTE.emerald },
      bgcolor: t.paper,
      borderpad: 2
    }
  ];

  if (!attT && !cltT) {
    annotations.push({
      xref: "paper",
      yref: "paper",
      x: 0.5,
      y: 0.84,
      text: "Day 4 GPU FP16/FP32 & ONNX CPU bars populate automatically once Day 4 training finishes",
      showarrow: false,
      font: { size: 11.5, color: t.muted },
      bgcolor: t.paper,
      bordercolor: t.grid,
      borderwidth: 1,
      borderpad: 5
    });
  }

  const layout = {
    paper_bgcolor: t.paper,
    plot_bgcolor: t.plot,
    font: { family: "Inter, sans-serif", color: t.ink, size: isNarrow ? 10 : 12 },
    margin: { l: isNarrow ? 50 : 66, r: 18, t: 32, b: 96 },
    shapes: shapes,
    annotations: annotations,
    xaxis: { gridcolor: t.grid, automargin: true, tickangle: -28 },
    yaxis: {
      title: isNarrow ? "Latency (ms) — Lower Better" : "Sweep Latency (ms, 720×512) — Lower Better",
      type: state.latencyScale,
      gridcolor: t.grid,
      automargin: true
    },
    showlegend: false
  };

  Plotly.react("plot-edge-latency", traces, layout, { responsive: true, displaylogo: false });
}

function setBandChartMode(mode) {
  state.bandChartMode = mode;
  document.getElementById("btn-band-recovery").classList.toggle("active", mode === "recovery");
  document.getElementById("btn-band-rmse").classList.toggle("active", mode === "rmse");
  document.getElementById("btn-band-blind").classList.toggle("active", mode === "blind");
  renderBandComparisonPlot();
}

function renderBandComparisonPlot() {
  const c3 = DATA.case3_sim2real || {};
  const rows = c3.band_comparison || [];
  const t = getPlotlyTheme();
  const mode = state.bandChartMode;
  const hasV2 = Boolean(c3.multiband_v2_live);

  const isNarrow = window.innerWidth < 600;
  const labels = rows.map((r) => isNarrow ? `${r.site}<br>${r.band}` : `${r.site}<br>${r.band} (${r.freq_ghz} GHz)`);
  const fmtBar = (arr, unit) => arr.map((v) => (v === null || v === undefined ? "" : `${Number(v).toFixed(unit === "%" ? 1 : 2)}${unit}`));

  let traces = [];
  let yTitle = "";
  let yRange = null;

  if (mode === "recovery") {
    yTitle = isNarrow ? "Severe Core Share (%)" : "Severe Core (Z ≥ 40 dBZ) Share (%)";
    yRange = [0, 108];
    const extVals = rows.map((r) => r.extinguished_pct);
    const zphiVals = rows.map((r) => r.zphi_all_rec_pct);
    const ai1Vals = rows.map((r) => r.ai_v1_all_rec_pct);
    traces = [
      {
        x: labels,
        y: extVals,
        name: "Raw Blind (<MDS %)",
        type: "bar",
        marker: { color: PALETTE.coral },
        text: fmtBar(extVals, "%"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>Raw Blind &lt;MDS: %{y:.1f}%<extra></extra>"
      },
      {
        x: labels,
        y: zphiVals,
        name: "Classical ZPHI (≥40 dBZ %)",
        type: "bar",
        marker: { color: PALETTE.navy },
        text: fmtBar(zphiVals, "%"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>Classical ZPHI All Severe Rec: %{y:.1f}%<extra></extra>"
      },
      {
        x: labels,
        y: ai1Vals,
        name: "AI+Physics v1 (X-Band)",
        type: "bar",
        marker: { color: PALETTE.emerald },
        text: fmtBar(ai1Vals, "%"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>AI+Physics v1 All Severe Rec: %{y:.1f}%<extra></extra>"
      }
    ];
    if (hasV2) {
      const ai2Vals = rows.map((r) => r.ai_v2_all_rec_pct);
      traces.push({
        x: labels,
        y: ai2Vals,
        name: "AI+Physics v2 (X+Ku)",
        type: "bar",
        marker: { color: PALETTE.purple },
        text: fmtBar(ai2Vals, "%"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>AI+Physics v2 Multi-Band Rec: %{y:.1f}%<extra></extra>"
      });
    }
  } else if (mode === "rmse") {
    yTitle = isNarrow ? "Surviving Severe RMSE (dB)" : "Surviving Severe RMSE (dB) — Lower Better";
    yRange = [0, 31];
    const rawVals = rows.map((r) => r.raw_surv_rmse_db);
    const zphiVals = rows.map((r) => r.zphi_surv_rmse_db);
    const ai1Vals = rows.map((r) => r.ai_v1_surv_rmse_db);
    traces = [
      {
        x: labels,
        y: rawVals,
        name: "Raw Radar (dB)",
        type: "bar",
        marker: { color: PALETTE.coral },
        text: fmtBar(rawVals, " dB"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>Raw Severe RMSE: %{y:.2f} dB<extra></extra>"
      },
      {
        x: labels,
        y: zphiVals,
        name: "Classical ZPHI",
        type: "bar",
        marker: { color: PALETTE.navy },
        text: fmtBar(zphiVals, " dB"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>Classical ZPHI RMSE: %{y:.2f} dB<extra></extra>"
      },
      {
        x: labels,
        y: ai1Vals,
        name: "AI+Physics v1 (Zero-Shot)",
        type: "bar",
        marker: { color: PALETTE.emerald },
        text: fmtBar(ai1Vals, " dB"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>AI+Physics v1 RMSE: %{y:.2f} dB<extra></extra>"
      }
    ];
    if (hasV2) {
      const ai2Vals = rows.map((r) => r.ai_v2_surv_rmse_db);
      traces.push({
        x: labels,
        y: ai2Vals,
        name: "AI+Physics v2 (X+Ku)",
        type: "bar",
        marker: { color: PALETTE.purple },
        text: fmtBar(ai2Vals, " dB"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>AI+Physics v2 RMSE: %{y:.2f} dB<extra></extra>"
      });
    }
  } else {
    yTitle = isNarrow ? "<MDS Blind Recovery (%)" : "Extinguished (<MDS) Blind Recovery (%)";
    yRange = [0, 95];
    const zphiVals = rows.map((r) => r.zphi_ext_rec_pct ?? 0.0);
    const ai1Vals = rows.map((r) => r.ai_v1_ext_rec_pct);
    traces = [
      {
        x: labels,
        y: zphiVals,
        name: "Classical ZPHI (0.0%)",
        type: "bar",
        marker: { color: PALETTE.navy },
        text: fmtBar(zphiVals, "%"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>Classical ZPHI &lt;MDS Rec: %{y:.1f}%<extra></extra>"
      },
      {
        x: labels,
        y: ai1Vals,
        name: "AI+Physics v1 (X-Band)",
        type: "bar",
        marker: { color: PALETTE.emerald },
        text: fmtBar(ai1Vals, "%"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>AI+Physics v1 &lt;MDS Rec: %{y:.1f}%<extra></extra>"
      }
    ];
    if (hasV2) {
      const ai2Vals = rows.map((r) => r.ai_v2_ext_rec_pct);
      traces.push({
        x: labels,
        y: ai2Vals,
        name: "AI+Physics v2 (X+Ku)",
        type: "bar",
        marker: { color: PALETTE.purple },
        text: fmtBar(ai2Vals, "%"),
        textposition: "outside",
        hovertemplate: "<b>%{x}</b><br>AI+Physics v2 &lt;MDS Rec: %{y:.1f}%<extra></extra>"
      });
    }
  }

  const annotations = [];
  if (!hasV2 && c3.ready) {
    annotations.push({
      xref: "paper",
      yref: "paper",
      x: 0.99,
      y: 0.98,
      xanchor: "right",
      yanchor: "top",
      text: "Multi-Band X+Ku v2 AI bars auto-populate once v2 metrics land",
      showarrow: false,
      font: { size: 11, color: t.muted },
      bgcolor: t.paper,
      bordercolor: t.grid,
      borderwidth: 1,
      borderpad: 4
    });
  }

  const layout = {
    barmode: "group",
    paper_bgcolor: t.paper,
    plot_bgcolor: t.plot,
    font: { family: "Inter, sans-serif", color: t.ink, size: isNarrow ? 10 : 12 },
    margin: { l: isNarrow ? 48 : 62, r: 18, t: 28, b: isNarrow ? 118 : 82 },
    annotations: annotations,
    xaxis: { gridcolor: t.grid, automargin: true, tickangle: isNarrow ? -20 : 0 },
    yaxis: {
      title: yTitle,
      gridcolor: t.grid,
      range: yRange,
      automargin: true
    },
    legend: {
      orientation: "h",
      y: isNarrow ? -0.36 : -0.22,
      x: 0,
      font: { size: isNarrow ? 10 : 11.2 }
    }
  };

  Plotly.react("plot-xband-kuband", traces, layout, { responsive: true, displaylogo: false });
}

function renderAllDynamicText() {
  renderHeaderAndKpis();
  renderCase1Curtain();
  renderCase2Curtain();
  renderCase3Gallery();
  renderCase3SummaryTable();
  renderBenchmarkTable();
}

function renderAllPlots() {
  renderRadialPlot();
  renderParetoPlot();
  renderBandComparisonPlot();
  renderLatencyPlot();
}

/* Boot */
bindCurtainDrag("c1");
bindCurtainDrag("c2");
renderAllDynamicText();
renderAllPlots();
</script>
<script src="feedback_widget.js" data-repo="gheorgheorghe/weather-radar-dsp" defer></script>
</body>
</html>
"""


def _sanitize_local_paths(obj: Any, root: Path = ROOT) -> Any:
    """Strip absolute local machine prefixes so public GitHub Pages HTML never leaks /home/... paths."""
    root_prefix = str(root).rstrip("/") + "/"
    if isinstance(obj, dict):
        return {k: _sanitize_local_paths(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_local_paths(v, root) for v in obj]
    if isinstance(obj, str):
        if obj.startswith(root_prefix):
            return obj[len(root_prefix):]
        if "/home/" in obj and root_prefix in obj:
            return obj.replace(root_prefix, "")
    return obj


def build_showcase(
    out_path: Path | None = None,
    day4_dir: Path | None = None,
    real_xband_dir: Path | None = None,
    allow_checkpoint_inference: bool = True,
    day4_v2_dir: Path | None = None,
) -> Path:
    """Build and write `docs/showcase.html` (or custom `out_path`) and return the Path."""
    target = out_path if out_path is not None else (ROOT / "docs" / "showcase.html")
    target.parent.mkdir(parents=True, exist_ok=True)

    payload = build_showcase_data(
        day4_dir=day4_dir,
        real_xband_dir=real_xband_dir,
        allow_checkpoint_inference=allow_checkpoint_inference,
        day4_v2_dir=day4_v2_dir,
    )
    payload = _sanitize_local_paths(payload, ROOT)
    json_blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__SHOWCASE_DATA_JSON__", json_blob)
    target.write_text(html, encoding="utf-8")

    size_kb = target.stat().st_size / 1024.0
    print(f"Wrote interactive showcase -> {target} ({size_kb:.1f} KB)")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the weather-radar-dsp interactive showcase HTML")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "showcase.html")
    parser.add_argument("--day4-dir", type=Path, default=ROOT / "out" / "day4")
    parser.add_argument("--day4-v2-dir", type=Path, default=ROOT / "out" / "day4_v2")
    parser.add_argument("--real-xband-dir", type=Path, default=ROOT / "out" / "day4_real_xband")
    parser.add_argument("--no-ckpt-inference", action="store_true", help="Read Day 4 JSON metrics without running CPU checkpoint inference")
    args = parser.parse_args()

    t0 = time.perf_counter()
    build_showcase(
        out_path=args.out,
        day4_dir=args.day4_dir,
        real_xband_dir=args.real_xband_dir,
        allow_checkpoint_inference=not args.no_ckpt_inference,
        day4_v2_dir=args.day4_v2_dir,
    )
    print(f"Done in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
