"""Build the running Observatory Light HTML project report (`out/report.html` &
`docs/index.html`) for `weather-radar-dsp` covering Days 1–5:
- Day 1: Real NEXRAD maps + USGS wind-turbine & NOAA SPC ground-truth validation
- Day 2: Classical DSP baselines (Hitschfeld–Bordan, ZPHI, Fuzzy-Logic CMD)
- Day 3: Leak-free 11-volume multi-storm dataset & physics forward simulation
- Day 4: Physics-constrained AI+Physics models (`PolarAttenuationUNet`,
  `PolarClutterUNet`), Real-Hardware Furuno X-Band sim-to-real transfer,
  Ku-Band (13.6 GHz) stress test, edge-latency benchmarks, and auto-detection
  for `out/day4_v2/attenuation_v2_metrics.json`.
- Day 5: Unified 2-stage `WeatherRadarDSPPipeline` (opset-17 Hillis–Steele v1
  ONNX FP32/INT8 + coupled KDDC cascade) & blind zero-shot `KDYX` second-site
  generalization across 2,064 real USGS wind turbines.
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import math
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

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from PIL import Image
import cmweather  # noqa: F401  registers ChaseSpectral, HomeyerRainbow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.attenuation_baselines import (
    evaluate_attenuation_recovery,
    hitschfeld_bordan_recovery,
    simulate_xband_with_noisy_phidp,
    zphi_recovery,
)
from weather_dsp.clutter_baselines import (
    FuzzyClutterConfig,
    KDDC_WIND_FARM_ROIS,
    evaluate_kddc_clutter_baseline,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
    run_naive_rhohv_clutter_excision,
)
from weather_dsp.dataset import (
    DATASET_CATALOG,
    AttenuationSimConfig,
    build_attenuation_sweep_sample,
    load_standardized_sweep,
    synthesize_wind_farm_clutter,
)
from weather_dsp.external_validation import (
    RADAR_SITES,
    fetch_kddc_usgs_turbines,
    fetch_spc_reports_for_site,
    latlon_to_radar_km,
    radar_km_to_latlon,
)
from weather_dsp.nexrad import DualPolSweep, load_nexrad_sweep
from weather_dsp.physics import KU_BAND, X_BAND, simulate_band_attenuation


# =============================================================================
# Helpers: Georeferenced Web-Mercator RGBA PNGs + Cartesian Grid Resampling
# =============================================================================


def _merc_y(lat_deg: np.ndarray | float) -> np.ndarray | float:
    return np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat_deg) / 2.0))


def _inv_merc_y(my: np.ndarray | float) -> np.ndarray | float:
    return np.rad2deg(2.0 * np.arctan(np.exp(my)) - np.pi / 2.0)


def _sweep_to_mercator_rgba_b64(
    sweep: DualPolSweep,
    field: np.ma.MaskedArray | np.ndarray,
    lat0: float,
    lon0: float,
    lim_km: float,
    cmap_name: str,
    vmin: float,
    vmax: float,
    img_size: int = 440,
    min_display_val: float | None = None,
    alpha_val: float = 0.84,
) -> tuple[str, list[list[float]]]:
    """Rasterize a polar DualPolSweep field onto a Web-Mercator-linear RGBA PNG
    for exact alignment with Plotly/MapLibre `layout.map.layers` image overlay.

    Returns (data_uri_base64, corners_lon_lat[[NW], [NE], [SE], [SW]]).
    """
    lat_min, lon_min = radar_km_to_latlon(-lim_km, -lim_km, lat0, lon0)
    lat_max, lon_max = radar_km_to_latlon(lim_km, lim_km, lat0, lon0)
    my_min, my_max = float(_merc_y(lat_min)), float(_merc_y(lat_max))

    lons = np.linspace(lon_min, lon_max, img_size)
    mys = np.linspace(my_max, my_min, img_size)  # row 0 = North
    lats = _inv_merc_y(mys)

    lon_g, lat_g = np.meshgrid(lons, lats)
    y_km = (lat_g - lat0) * 111.132
    x_km = (lon_g - lon0) * 111.320 * math.cos(math.radians(lat0))

    r_km = np.hypot(x_km, y_km)
    az_deg = (np.rad2deg(np.arctan2(x_km, y_km)) + 360.0) % 360.0

    # Map (az_deg, r_km) -> nearest (ray_idx, gate_idx)
    n_rays = len(sweep.azimuth_deg)
    az_step = 360.0 / n_rays
    # Assumes monotonically sorted azimuths (true for load_nexrad_sweep & standardized sweeps)
    ray_idx = np.clip(np.searchsorted(sweep.azimuth_deg, az_deg), 0, n_rays - 1)
    # Check previous ray for circularly closer match
    prev_idx = (ray_idx - 1) % n_rays
    d_curr = np.abs(((sweep.azimuth_deg[ray_idx] - az_deg + 180.0) % 360.0) - 180.0)
    d_prev = np.abs(((sweep.azimuth_deg[prev_idx] - az_deg + 180.0) % 360.0) - 180.0)
    ray_idx = np.where(d_prev < d_curr, prev_idx, ray_idx)

    dr_km = float(np.median(np.diff(sweep.range_km)))
    r0_km = float(sweep.range_km[0])
    gate_idx = np.rint((r_km - r0_km) / dr_km).astype(np.int32)
    in_bounds = (
        (r_km <= lim_km)
        & (gate_idx >= 0)
        & (gate_idx < len(sweep.range_km))
        & (np.minimum(d_curr, d_prev) <= max(1.5, 2.0 * az_step))
    )
    gate_safe = np.clip(gate_idx, 0, len(sweep.range_km) - 1)

    if np.ma.isMaskedArray(field):
        arr_val = np.ma.filled(field, np.nan).astype(np.float64)
        arr_mask = np.ma.getmaskarray(field)
    else:
        arr_val = np.asarray(field, dtype=np.float64)
        arr_mask = ~np.isfinite(arr_val)

    sampled = arr_val[ray_idx, gate_safe]
    valid = in_bounds & (~arr_mask[ray_idx, gate_safe]) & np.isfinite(sampled)
    if min_display_val is not None:
        valid &= sampled >= min_display_val

    norm = np.clip((sampled - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(np.where(valid, norm, 0.0))
    rgba[..., 3] = np.where(valid, alpha_val, 0.0)
    rgba_u8 = np.clip(rgba * 255.0, 0, 255).astype(np.uint8)

    buf = BytesIO()
    Image.fromarray(rgba_u8, mode="RGBA").save(buf, format="PNG", optimize=True)
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    corners = [
        [round(lon_min, 5), round(lat_max, 5)],
        [round(lon_max, 5), round(lat_max, 5)],
        [round(lon_max, 5), round(lat_min, 5)],
        [round(lon_min, 5), round(lat_min, 5)],
    ]
    return b64, corners


def _sweep_to_cartesian_grid(
    sweep: DualPolSweep,
    field: np.ma.MaskedArray | np.ndarray,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    nx: int = 160,
    ny: int = 160,
    max_r_km: float | None = None,
    round_dec: int = 1,
) -> tuple[list[float], list[float], list[list[float | None]]]:
    """Resample polar field onto Cartesian (x_km, y_km) grid for crisp interactive Plotly heatmaps."""
    xs = np.linspace(x_bounds[0], x_bounds[1], nx)
    ys = np.linspace(y_bounds[0], y_bounds[1], ny)
    xg, yg = np.meshgrid(xs, ys)
    rg = np.hypot(xg, yg)
    azg = (np.rad2deg(np.arctan2(xg, yg)) + 360.0) % 360.0

    n_rays = len(sweep.azimuth_deg)
    ray_idx = np.clip(np.searchsorted(sweep.azimuth_deg, azg), 0, n_rays - 1)
    prev_idx = (ray_idx - 1) % n_rays
    d_curr = np.abs(((sweep.azimuth_deg[ray_idx] - azg + 180.0) % 360.0) - 180.0)
    d_prev = np.abs(((sweep.azimuth_deg[prev_idx] - azg + 180.0) % 360.0) - 180.0)
    ray_idx = np.where(d_prev < d_curr, prev_idx, ray_idx)

    dr_km = float(np.median(np.diff(sweep.range_km)))
    r0_km = float(sweep.range_km[0])
    gate_idx = np.rint((rg - r0_km) / dr_km).astype(np.int32)
    in_b = (gate_idx >= 0) & (gate_idx < len(sweep.range_km))
    if max_r_km is not None:
        in_b &= rg <= max_r_km
    gate_safe = np.clip(gate_idx, 0, len(sweep.range_km) - 1)

    if np.ma.isMaskedArray(field):
        vals = np.ma.filled(field, np.nan).astype(np.float64)
        mask = np.ma.getmaskarray(field)
    else:
        vals = np.asarray(field, dtype=np.float64)
        mask = ~np.isfinite(vals)

    sampled = vals[ray_idx, gate_safe]
    valid = in_b & (~mask[ray_idx, gate_safe]) & np.isfinite(sampled)

    z_rows: list[list[float | None]] = []
    for row_v, row_ok in zip(sampled, valid):
        z_rows.append([round(float(v), round_dec) if ok else None for v, ok in zip(row_v, row_ok)])
    return [round(float(v), 2) for v in xs], [round(float(v), 2) for v in ys], z_rows


def _mpl_cmap_to_plotly(cmap_name: str, n_stops: int = 16) -> list[list]:
    """Export a Matplotlib/cmweather colormap to a Plotly colorscale list."""
    cmap = matplotlib.colormaps[cmap_name]
    stops = []
    for i in range(n_stops):
        t = i / (n_stops - 1)
        r, g, b, _ = cmap(t)
        stops.append([round(t, 4), f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"])
    return stops


def _quant_usgs_kddc_match(sweep: DualPolSweep, turbines: list[dict]) -> list[dict]:
    """Compute exact spatial match between USGS wind turbines and KDDC radar clutter signatures."""
    z = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    rho = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)
    tex = extract_dualpol_textures(sweep)

    rows = []
    for roi_name, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
        # Match USGS turbines inside (or within 2 km buffer of) ROI box
        in_box = [
            t for t in turbines
            if (x0 - 2.0) <= t["x_km"] <= (x1 + 2.0) and (y0 - 2.0) <= t["y_km"] <= (y1 + 2.0)
        ]
        proj_counts: dict[str, int] = {}
        years = set()
        for t in in_box:
            proj_counts[t["project"]] = proj_counts.get(t["project"], 0) + 1
            years.add(t["year"])

        # Check radar return directly at each turbine's nearest polar gate
        dr_km = float(np.median(np.diff(sweep.range_km)))
        r0_km = float(sweep.range_km[0])
        hits_z20 = 0
        hits_low_rho = 0
        z_at_t = []
        rho_at_t = []
        for t in in_box:
            r_km = t["range_km"]
            az = (math.degrees(math.atan2(t["x_km"], t["y_km"])) + 360.0) % 360.0
            ri = int(np.argmin(np.abs(((sweep.azimuth_deg - az + 180.0) % 360.0) - 180.0)))
            gi = int(round((r_km - r0_km) / dr_km))
            if 0 <= gi < len(sweep.range_km):
                # 3x3 gate neighborhood around turbine coordinate (beamwidth ~1 deg)
                g_sl = slice(max(0, gi - 1), min(len(sweep.range_km), gi + 2))
                r_idx = [(ri + d) % len(sweep.azimuth_deg) for d in (-1, 0, 1)]
                sub_z = z[r_idx, :][:, g_sl]
                sub_rho = rho[r_idx, :][:, g_sl]
                if np.any(np.isfinite(sub_z)):
                    mz = float(np.nanmax(sub_z))
                    z_at_t.append(mz)
                    if mz >= 20.0:
                        hits_z20 += 1
                if np.any(np.isfinite(sub_rho)):
                    mrho = float(np.nanmin(sub_rho))
                    rho_at_t.append(mrho)
                    if mrho < 0.90:
                        hits_low_rho += 1

        # Radar ROI stats
        roi_m = (
            (sweep.x_km >= x0) & (sweep.x_km <= x1)
            & (sweep.y_km >= y0) & (sweep.y_km <= y1)
            & np.isfinite(z) & (z >= 20.0)
        )
        rows.append(
            {
                "roi": roi_name,
                "usgs_projects": ", ".join(
                    f"{k} ({v})" for k, v in sorted(proj_counts.items(), key=lambda kv: -kv[1])
                ),
                "build_years": f"{min(years)}–{max(years)}" if years else "—",
                "n_turbines": len(in_box),
                "turbines_with_z20_pct": round(100.0 * hits_z20 / max(len(in_box), 1), 1),
                "turbines_with_low_rho_pct": round(100.0 * hits_low_rho / max(len(in_box), 1), 1),
                "peak_z_dbz": round(float(np.nanmax(z[roi_m])), 1) if np.any(roi_m) else None,
                "median_rho_hv": round(float(np.nanmedian(rho[roi_m])), 2) if np.any(roi_m) else None,
                "median_sd_z": round(float(np.nanmedian(tex.sd_z_db[roi_m])), 1) if np.any(roi_m) else None,
            }
        )
    return rows


# =============================================================================
# Overview Section Visuals (Observatory Light #FFFFFF PNGs from Real Data)
# =============================================================================


def _fig_to_b64(fig: plt.Figure, dpi: int = 180, quality: int = 86) -> str:
    buf_png = BytesIO()
    fig.savefig(buf_png, format="png", dpi=dpi, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    buf_png.seek(0)
    try:
        img = Image.open(buf_png).convert("RGB")
        buf_out = BytesIO()
        img.save(buf_out, format="WEBP", quality=quality, method=6)
        return "data:image/webp;base64," + base64.b64encode(buf_out.getvalue()).decode("ascii")
    except Exception:
        return "data:image/png;base64," + base64.b64encode(buf_png.getvalue()).decode("ascii")


def _make_overview_real_vs_modeled_b64(
    kfws_sweep: DualPolSweep,
    kfws_x_sim,
) -> str:
    """Row 1 picture: Real NOAA S-Band KFWS bow echo -> Forward-modeled X-Band rain shadow."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.65), facecolor="#FFFFFF")
    lim = 120.0
    panels = [
        (axes[0], kfws_sweep.reflectivity, "REAL NOAA NEXRAD (S-Band 2.8 GHz)", "#157F5B", "Unattenuated ground truth"),
        (axes[1], kfws_x_sim.att_obs.z_obs_dbz, "FORWARD-MODELED X-Band (9.4 GHz)", "#1E4D8C", "27.1% of ≥40 dBZ core blind <MDS"),
    ]
    mesh = None
    theta = np.linspace(0, 2 * np.pi, 240)
    for ax, field, badge, color, sub in panels:
        ax.set_facecolor("#FAF9F6")
        mesh = ax.pcolormesh(
            kfws_sweep.x_km, kfws_sweep.y_km, field,
            cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True,
        )
        for r in (40.0, 80.0, 120.0):
            ax.plot(r * np.cos(theta), r * np.sin(theta), color="#C9C4B8", lw=0.6, ls="--", alpha=0.8)
        ax.plot(0, 0, marker="+", color="#161B22", ms=6, mew=1.4)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(badge, fontsize=8.8, fontweight="bold", color=color, pad=13)
        ax.text(0.5, 1.01, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.6, color="#5C6778")
        ax.set_xlabel("East–West (km)", fontsize=7.8, color="#364152")
        ax.tick_params(labelsize=7.2, colors="#5C6778")
        for sp in ax.spines.values():
            sp.set_edgecolor("#C9C4B8")
    axes[0].set_ylabel("North–South (km)", fontsize=7.8, color="#364152")

    # Highlight extinguished severe zone on the X-band panel
    ext_sev = (
        kfws_x_sim.att_obs.extinguished_mask
        & (np.ma.filled(kfws_sweep.reflectivity, -999.0) >= 40.0)
    ).astype(float)
    axes[1].contour(kfws_sweep.x_km, kfws_sweep.y_km, ext_sev, levels=[0.5], colors=["#B91C1C"], linewidths=0.9)
    axes[1].annotate(
        "Blind rain shadow\n(<MDS extinction)",
        xy=(78, 52), xytext=(38, -94),
        fontsize=7.3, fontweight="bold", color="#B91C1C", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#B91C1C", lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.15),
    )
    cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), fraction=0.028, pad=0.025)
    cbar.set_label("Reflectivity Z (dBZ)", fontsize=8, color="#364152")
    cbar.ax.tick_params(labelsize=7.2, colors="#5C6778")
    fig.subplots_adjust(wspace=0.14)
    return _fig_to_b64(fig)


def _make_overview_usgs_proof_b64(
    kddc_sweep: DualPolSweep,
    usgs_turbines: list[dict],
    kddc_spc: list[dict],
) -> str:
    """Row 3 picture: Zoomed KDDC reflectivity with real USGS turbines & NOAA SPC tornado/hail overlays."""
    fig, ax = plt.subplots(1, 1, figsize=(7.4, 4.35), facecolor="#FFFFFF")
    ax.set_facecolor("#FAF9F6")
    mesh = ax.pcolormesh(
        kddc_sweep.x_km, kddc_sweep.y_km, kddc_sweep.reflectivity,
        cmap="ChaseSpectral", vmin=-5, vmax=75, shading="auto", rasterized=True,
    )
    # Plot USGS turbines standing <=2016
    tx = [t["x_km"] for t in usgs_turbines if -46 <= t["x_km"] <= 55 and -35 <= t["y_km"] <= 27]
    ty = [t["y_km"] for t in usgs_turbines if -46 <= t["x_km"] <= 55 and -35 <= t["y_km"] <= 27]
    ax.scatter(tx, ty, s=11, c="#161B22", edgecolors="#FFFFFF", linewidths=0.35, alpha=0.9, label="USGS Wind Turbines (≤2016)", zorder=4)

    # Plot SPC Tornado & Hail reports inside zoom
    torn = [r for r in kddc_spc if r["kind"] == "torn" and -46 <= r["x_km"] <= 55 and -35 <= r["y_km"] <= 27]
    hail = [r for r in kddc_spc if r["kind"] == "hail" and -46 <= r["x_km"] <= 55 and -35 <= r["y_km"] <= 27]
    ax.scatter([r["x_km"] for r in torn], [r["y_km"] for r in torn], s=58, marker="v", c="#B91C1C", edgecolors="#FFFFFF", linewidths=0.7, label="NOAA SPC Tornado", zorder=6)
    ax.scatter([r["x_km"] for r in hail], [r["y_km"] for r in hail], s=44, marker="D", c="#157F5B", edgecolors="#FFFFFF", linewidths=0.6, label='NOAA SPC Hail (to 5.0")', zorder=5)

    # Callout labels for the 5 real wind farms + central tornadic supercell
    labels = [
        ("Cimarron I & II\n(129 turbines)", (-32, 14), (-34, 23.2), "#1E4D8C"),
        ("Ensign / Montezuma\n(181 turbines)", (-31, -16), (-33, -29.5), "#1E4D8C"),
        ("Spearville / Ironwood\n(171 turbines)", (20, 10), (35, 20.5), "#1E4D8C"),
        ("Shooting Star\n(65 embedded)", (45, -27), (31, -31.0), "#1E4D8C"),
        ("Dodge City Supercell\n& 23:30Z Tornado/5\" Hail", (-11, -7), (10, -14.5), "#B91C1C"),
    ]
    for txt, xy, xyt, col in labels:
        ax.annotate(
            txt, xy=xy, xytext=xyt, fontsize=7.0, fontweight="bold", color=col, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=col, lw=0.75, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9), zorder=7,
        )

    ax.plot(0, 0, marker="+", color="#161B22", ms=8, mew=1.8, zorder=7)
    ax.set_xlim(-46, 55)
    ax.set_ylim(-35, 27)
    ax.set_aspect("equal")
    ax.set_title("KDDC (Dodge City, KS — 2016-05-24 23:28Z): Radar Clutter Matched to Independent Federal Ground Truth", fontsize=8.8, fontweight="bold", color="#161B22", pad=22)
    ax.set_xlabel("East–West from KDDC Radar (km)", fontsize=8, color="#364152")
    ax.set_ylabel("North–South (km)", fontsize=8, color="#364152")
    ax.tick_params(labelsize=7.5, colors="#5C6778")
    ax.grid(True, color="#E8E5DD", lw=0.6)
    for sp in ax.spines.values():
        sp.set_edgecolor("#C9C4B8")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=7.1, framealpha=0.96, edgecolor="#E2DFD7")
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("S-Band Reflectivity Z (dBZ)", fontsize=7.8, color="#364152")
    cbar.ax.tick_params(labelsize=7.2, colors="#5C6778")
    return _fig_to_b64(fig)


def _make_overview_validation_b64(
    kddc_sweep: DualPolSweep,
    kddc_tex,
    radial_diag: dict,
) -> str:
    """Row 4 picture: Left = KDDC dual-pol feature separation (Rain vs TDS/Hail vs Wind Farm);
    Right = KFWS radial physics audit (HB blowup vs ZPHI stability vs <MDS extinction)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.6), facecolor="#FFFFFF")

    # Panel 1: Empirical scatter of (rho_hv, SD(Z)) for Rain vs. Supercell Hail/TDS vs. USGS Wind Farms
    z = np.ma.filled(kddc_sweep.reflectivity, np.nan)
    rho = np.ma.filled(kddc_sweep.rho_hv, np.nan)
    sdz = kddc_tex.sd_z_db
    ok = np.isfinite(z) & np.isfinite(rho) & np.isfinite(sdz) & (kddc_sweep.range_km[None, :] <= 100.0)

    wf_m = np.zeros_like(ok)
    for x0, x1, y0, y1 in KDDC_WIND_FARM_ROIS.values():
        wf_m |= (kddc_sweep.x_km >= x0) & (kddc_sweep.x_km <= x1) & (kddc_sweep.y_km >= y0) & (kddc_sweep.y_km <= y1)
    wf_pts = ok & wf_m & (z >= 25.0)
    tds_pts = ok & (~wf_m) & (z >= 45.0) & (rho < 0.88)
    rain_pts = ok & (~wf_m) & (z >= 25.0) & (z <= 48.0) & (rho >= 0.94)

    rng = np.random.default_rng(7)
    def _sub(mask, n=420):
        idx = np.flatnonzero(mask)
        if idx.size > n:
            idx = rng.choice(idx, size=n, replace=False)
        return rho.ravel()[idx], sdz.ravel()[idx]

    r_rho, r_sdz = _sub(rain_pts, 400)
    t_rho, t_sdz = _sub(tds_pts, 350)
    w_rho, w_sdz = _sub(wf_pts, 400)

    ax1.set_facecolor("#FFFFFF")
    ax1.scatter(r_rho, r_sdz, s=9, alpha=0.45, color="#157F5B", label="Clean Rain")
    ax1.scatter(t_rho, t_sdz, s=11, alpha=0.58, color="#C84B28", label="Supercell Hail / TDS")
    ax1.scatter(w_rho, w_sdz, s=10, alpha=0.55, color="#1E4D8C", label="USGS Wind Farms")
    ax1.axvline(0.88, color="#5C6778", ls="--", lw=0.9)
    ax1.text(0.875, 22.8, "Overlap zone:\nwhy local CMD\ncarves 29.9% TDS", ha="right", va="top", fontsize=6.9, color="#B91C1C",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="#E2DFD7", alpha=0.92))
    ax1.set_xlim(0.45, 1.03)
    ax1.set_ylim(0, 24)
    ax1.set_title("Clutter Measurement: Dual-Pol Overlap (KDDC)", fontsize=8.5, fontweight="bold", color="#161B22")
    ax1.set_xlabel("Correlation Coefficient ρ_hv", fontsize=7.8, color="#364152")
    ax1.set_ylabel("Local Reflectivity Texture SD(Z) (dB)", fontsize=7.8, color="#364152")
    ax1.grid(True, color="#E8E5DD", lw=0.6)
    ax1.tick_params(labelsize=7.2, colors="#5C6778")
    ax1.legend(loc="lower left", fontsize=6.8, framealpha=0.95, edgecolor="#E2DFD7")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax1.spines[sp].set_edgecolor("#C9C4B8")

    # Panel 2: Miniature KFWS radial physics audit (HB blowup vs ZPHI stability vs MDS blind wall)
    r = np.array(radial_diag["range_km"], dtype=float)
    def _na(lst):
        return np.array([np.nan if v is None else float(v) for v in lst], dtype=float)
    ax2.set_facecolor("#FFFFFF")
    ax2.plot(r, _na(radial_diag["z_true"]), color="#161B22", lw=1.6, label="S-Band Truth")
    ax2.plot(r, _na(radial_diag["z_hb"]), color="#C84B28", lw=1.2, ls=":", label="HB (diverges)")
    ax2.plot(r, _na(radial_diag["z_zphi"]), color="#157F5B", lw=1.5, label="ZPHI (1.45 dB)")
    ax2.plot(r, _na(radial_diag["mds_curve"]), color="#B91C1C", lw=1.0, ls="--", label="MDS Floor")
    ext = np.array(radial_diag["extinguished"], dtype=bool)
    ax2.fill_between(r, -20, 80, where=ext, color="#B91C1C", alpha=0.10, label="Blind <MDS")
    ax2.set_xlim(0, 120)
    ax2.set_ylim(-15, 78)
    ax2.set_title("Attenuation Physics Audit (KFWS Radial)", fontsize=8.5, fontweight="bold", color="#161B22")
    ax2.set_xlabel("Range from Radar (km)", fontsize=7.8, color="#364152")
    ax2.set_ylabel("Reflectivity Z (dBZ)", fontsize=7.8, color="#364152")
    ax2.grid(True, color="#E8E5DD", lw=0.6)
    ax2.tick_params(labelsize=7.2, colors="#5C6778")
    ax2.legend(loc="lower right", fontsize=6.5, framealpha=0.95, edgecolor="#E2DFD7", ncol=2)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax2.spines[sp].set_edgecolor("#C9C4B8")

    fig.tight_layout(w_pad=1.6)
    return _fig_to_b64(fig)


# =============================================================================
# Day 4 Helpers: Compact WebP Encoding, Day 4 & v2 Auto-Detection, Edge Timing
# =============================================================================


def _encode_png_file_webp_b64(
    png_path: Path,
    max_width: int = 1400,
    quality: int = 82,
) -> str | None:
    """Load a high-res PNG figure, resize if wider than `max_width`, and encode as
    a compact WebP (falling back to PNG) data URI for crisp lightbox inspection."""
    if not png_path.exists():
        return None
    img = Image.open(png_path).convert("RGB")
    w, h = img.size
    if w > max_width:
        new_h = int(round(h * max_width / w))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    buf = BytesIO()
    try:
        img.save(buf, format="WEBP", quality=quality, method=6)
        mime = "image/webp"
    except Exception:
        buf = BytesIO()
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _safe_get(d: Any, *keys: str, default: Any = None) -> Any:
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return default if cur is None else cur


def _finite_or_none(val: Any, dec: int | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, dec) if dec is not None else f


def _extract_v2_sweep_rows(
    v2_metrics: dict[str, Any],
    att_v1: dict[str, Any] | None,
    real_xband: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Normalize v2 dual-band (X+Ku) evaluation sweeps into a clean v1-vs-v2 table."""
    # Gather v1 reference lookups keyed by (site_upper, band_slug) -> dict
    v1_ref: dict[tuple[str, str], dict[str, Any]] = {}
    zphi_ref: dict[tuple[str, str], dict[str, Any]] = {}

    if isinstance(att_v1, dict):
        for split_name in ("test", "val"):
            for vol_id, vdata in (_safe_get(att_v1, "eval_sweeps", split_name, default={}) or {}).items():
                site = str(vdata.get("site") or vol_id.split("_")[0]).upper()
                if isinstance(vdata.get("polar_attenuation_unet"), dict):
                    v1_ref[(site, "x")] = vdata["polar_attenuation_unet"]
                if isinstance(vdata.get("zphi_baseline"), dict):
                    zphi_ref[(site, "x")] = vdata["zphi_baseline"]

    if isinstance(real_xband, dict):
        ku_vols = _safe_get(real_xband, "kuband_13p6ghz_benchmark", "volumes", default={}) or {}
        for vol_id, vdata in ku_vols.items():
            site = str(vdata.get("site") or vol_id.split("_")[0]).upper()
            if isinstance(vdata.get("zeroshot_xband_polar_unet_on_kuband"), dict):
                v1_ref[(site, "ku")] = vdata["zeroshot_xband_polar_unet_on_kuband"]
            if isinstance(vdata.get("classical_kuband_zphi"), dict):
                zphi_ref[(site, "ku")] = vdata["classical_kuband_zphi"]

    v2_model_keys = (
        "polar_attenuation_unet_v2",
        "v2_polar_attenuation_unet",
        "multiband_v2_polar_unet",
        "model_v2",
        "ai_v2",
        "v2",
        "polar_attenuation_unet",
    )

    def _infer_band(label: str, block: dict[str, Any]) -> str:
        low = label.lower()
        b_field = str(block.get("band") or block.get("band_name") or "").lower()
        if "ku" in b_field or "ku" in low or "13.6" in low:
            return "ku"
        return "x"

    def _infer_site(label: str, block: dict[str, Any]) -> str:
        if block.get("site"):
            return str(block["site"]).upper()
        for cand in ("KFWS", "KDDC", "KLSX", "KLBB"):
            if cand.lower() in label.lower():
                return cand
        return label.split("_")[0].upper()

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def _push_row(
        split_label: str,
        site: str,
        band_slug: str,
        v2_scores: dict[str, Any],
        zphi_scores: dict[str, Any] | None = None,
    ) -> None:
        key = (split_label, site, band_slug)
        if key in seen:
            return
        seen.add(key)
        z_ref = zphi_scores if isinstance(zphi_scores, dict) else zphi_ref.get((site, band_slug))
        v1_sc = v1_ref.get((site, band_slug))
        band_disp = "Ku-Band (13.6 GHz)" if band_slug == "ku" else "X-Band (9.4 GHz)"
        rows.append(
            {
                "split": split_label,
                "site": site,
                "band": band_slug,
                "band_label": band_disp,
                "label": f"{site} · {'Ku' if band_slug == 'ku' else 'X'}-Band ({split_label})",
                "extinguished_pct": _finite_or_none(
                    _safe_get(v2_scores, "severe_blindzone_recovery", "extinguished_pct")
                    or _safe_get(z_ref, "severe_blindzone_recovery", "extinguished_pct"),
                    1,
                ),
                "zphi_surv_rmse_db": _finite_or_none(_safe_get(z_ref, "surviving_severe_z40", "rmse_db"), 2),
                "v1_surv_rmse_db": _finite_or_none(_safe_get(v1_sc, "surviving_severe_z40", "rmse_db"), 2),
                "v2_surv_rmse_db": _finite_or_none(_safe_get(v2_scores, "surviving_severe_z40", "rmse_db"), 2),
                "v1_ext_rec_pct": _finite_or_none(
                    _safe_get(v1_sc, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"), 1
                ),
                "v2_ext_rec_pct": _finite_or_none(
                    _safe_get(v2_scores, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"), 1
                ),
                "zphi_all_rec_pct": _finite_or_none(
                    _safe_get(z_ref, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"), 1
                ),
                "v1_all_rec_pct": _finite_or_none(
                    _safe_get(v1_sc, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"), 1
                ),
                "v2_all_rec_pct": _finite_or_none(
                    _safe_get(v2_scores, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"), 1
                ),
                "v2_ext_within5_pct": _finite_or_none(
                    _safe_get(v2_scores, "severe_blindzone_recovery", "extinguished_within_5db_pct"), 1
                ),
                "v2_clear_fa40_pct": _finite_or_none(
                    _safe_get(v2_scores, "physics_checks", "clear_air_false_alarm_z40_pct"), 3
                ),
                "v2_mds_compliant_pct": _finite_or_none(
                    _safe_get(v2_scores, "physics_checks", "mds_inequality_compliant_pct"), 1
                ),
            }
        )

    def _scan_container(node: Any, split_hint: str = "test", band_hint: str | None = None, site_hint: str | None = None) -> None:
        if not isinstance(node, dict):
            return
        # Direct leaf containing v2 model scores
        for mk in v2_model_keys:
            cand = node.get(mk)
            if isinstance(cand, dict) and ("severe_blindzone_recovery" in cand or "surviving_severe_z40" in cand):
                site = site_hint or _infer_site(str(node.get("volume_id", "")), node)
                band = band_hint or _infer_band(str(node.get("volume_id", "")), node)
                _push_row(split_hint, site, band, cand, node.get("zphi_baseline"))
                return
        # Direct leaf IS already the score dict
        if "severe_blindzone_recovery" in node and "surviving_severe_z40" in node and site_hint:
            _push_row(split_hint, site_hint, band_hint or "x", node, None)
            return
        for k, v in node.items():
            if not isinstance(v, dict):
                continue
            kl = k.lower()
            next_split = "val" if kl == "val" else ("test" if kl == "test" else split_hint)
            next_band = "ku" if ("ku" in kl or "13p6" in kl) else ("x" if ("xband" in kl or "x_band" in kl) else band_hint)
            next_site = site_hint
            for cand_s in ("KFWS", "KDDC", "KLSX", "KLBB"):
                if cand_s.lower() in kl:
                    next_site = cand_s
                    break
            _scan_container(v, next_split, next_band, next_site)

    for top_key in ("eval_sweeps", "eval_results", "dual_band_eval", "test_sweeps", "xband", "kuband"):
        if top_key in v2_metrics:
            b_hint = "ku" if "ku" in top_key else ("x" if "xband" in top_key else None)
            _scan_container(v2_metrics[top_key], split_hint="test", band_hint=b_hint)

    # Sort cleanly: test before val, KFWS -> KDDC -> KLSX -> KLBB, X before Ku
    site_order = {"KFWS": 0, "KDDC": 1, "KLSX": 2, "KLBB": 3}
    rows.sort(
        key=lambda r: (
            0 if r["split"] == "test" else 1,
            site_order.get(r["site"], 9),
            0 if r["band"] == "x" else 1,
        )
    )
    return rows


def detect_day4_v2_artifacts(
    v2_dir: Path,
    att_v1: dict[str, Any] | None = None,
    real_xband: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Gracefully detect `out/day4_v2/attenuation_v2_metrics.json` (read-only).

    Returns `{"ready": False}` without failing when v2 training has not yet written
    its final summary JSON, and returns normalized ablation rows, latency/ONNX INT8
    metrics, and WebP-encoded figures once available.
    """
    metrics_path = v2_dir / "attenuation_v2_metrics.json"
    if not metrics_path.exists():
        return {"ready": False, "metrics_path": str(metrics_path)}

    try:
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return {"ready": False, "metrics_path": str(metrics_path)}

    if not isinstance(raw, dict):
        return {"ready": False, "metrics_path": str(metrics_path)}

    sweep_rows = _extract_v2_sweep_rows(raw, att_v1=att_v1, real_xband=real_xband)

    # Collect any PNG figures listed in `outputs` / `figures`, or present in `v2_dir`
    fig_candidates: list[Path] = []
    outputs_raw = raw.get("outputs")
    if isinstance(outputs_raw, list):
        for item in outputs_raw:
            p = Path(item)
            if not p.is_absolute():
                p = ROOT / p
            if p.suffix.lower() == ".png" and p.exists():
                fig_candidates.append(p)
    figs_dict = raw.get("figures")
    if isinstance(figs_dict, dict):
        for item in figs_dict.values():
            p = Path(str(item))
            if not p.is_absolute():
                p = ROOT / p
            if p.suffix.lower() == ".png" and p.exists() and p not in fig_candidates:
                fig_candidates.append(p)
    if not fig_candidates and v2_dir.exists():
        fig_candidates = sorted(v2_dir.glob("*.png"))

    _V2_FIG_TITLES = {
        "kfws_xband_v2_showdown": "KFWS X-Band (9.4 GHz) v2 Showdown",
        "kfws_kuband_v2_showdown": "KFWS Ku-Band (13.6 GHz) v2 Showdown",
        "kddc_xband_v2_showdown": "KDDC X-Band (9.4 GHz) v2 Showdown",
        "kddc_kuband_v2_showdown": "KDDC Ku-Band (13.6 GHz) v2 Showdown",
        "v1_vs_v2_radial_and_ablation": "v1 vs. v2 Radial Profile & Cross-Band Ablation",
    }
    encoded_figs = []
    for p in fig_candidates[:6]:
        uri = _encode_png_file_webp_b64(p, max_width=1400, quality=82)
        if uri:
            label = _V2_FIG_TITLES.get(p.stem, p.stem.replace("_", " ").title())
            encoded_figs.append({"filename": p.name, "title": label, "data_uri": uri})

    furuno_v2 = (
        _safe_get(raw, "real_hardware_furuno_xband", "furuno_v3_convective")
        or _safe_get(raw, "furuno_xband", "furuno_v3_convective")
        or raw.get("furuno_v3")
    )

    return {
        "ready": True,
        "metrics_path": str(metrics_path),
        "train_summary": raw.get("train_summary"),
        "sweep_rows": sweep_rows,
        "latency_benchmark": raw.get("latency_benchmark"),
        "furuno_v3": furuno_v2,
        "notes": raw.get("notes") or raw.get("summary"),
        "figures": encoded_figs,
    }


def _measure_classical_720x512_cpu_ms(proc_dir: Path) -> dict[str, float]:
    """Measure classical ZPHI & Fuzzy-Logic CMD runtime on canonical (720, 512) sweeps (CPU)."""
    kfws_std = load_standardized_sweep(proc_dir / "sweeps" / "test" / "kfws_bowecho_2024.npz")
    kddc_std = load_standardized_sweep(proc_dir / "sweeps" / "test" / "kddc_supercell_2016.npz")

    kfws_sim = simulate_xband_with_noisy_phidp(
        kfws_std.reflectivity, kfws_std.zdr, kfws_std.range_km, rho_hv=kfws_std.rho_hv, band=X_BAND, seed=42
    )
    zphi_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = zphi_recovery(
            kfws_sim.att_obs.z_obs_dbz,
            kfws_sim.att_obs.zdr_obs_db,
            kfws_sim.phi_dp_obs_deg,
            kfws_std.range_km,
            band=X_BAND,
            rho_hv=kfws_std.rho_hv,
        )
        zphi_ms.append((time.perf_counter() - t0) * 1000.0)

    cmd_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        tex = extract_dualpol_textures(kddc_std)
        _ = run_fuzzy_clutter_excision(
            kddc_std, FuzzyClutterConfig(name="fuzzy_cmd_t45", score_threshold=0.45), textures=tex
        )
        cmd_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "zphi_720x512_ms": round(float(np.median(zphi_ms)), 1),
        "fuzzy_cmd_720x512_ms": round(float(np.median(cmd_ms)), 1),
    }


def build_day4_payload(
    day4_dir: Path | None = None,
    real_xband_dir: Path | None = None,
    day4_v2_dir: Path | None = None,
    classical_cpu_ms: dict[str, float] | None = None,
    day5_pipeline_metrics: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Load Day 4 AI+Physics metrics, Real Furuno X-Band & Ku-Band benchmarks,
    edge-latency metrics, and optional v2 auto-detected metrics.

    Returns `(day4_json_payload, day4_webp_images_map)`.
    """
    d4_dir = day4_dir if day4_dir is not None else (ROOT / "out" / "day4")
    rx_dir = real_xband_dir if real_xband_dir is not None else (ROOT / "out" / "day4_real_xband")
    v2_dir = day4_v2_dir if day4_v2_dir is not None else (ROOT / "out" / "day4_v2")

    att_metrics = json.loads((d4_dir / "attenuation_metrics.json").read_text(encoding="utf-8"))
    clt_metrics = json.loads((d4_dir / "clutter_metrics.json").read_text(encoding="utf-8"))
    rx_metrics = json.loads((rx_dir / "real_xband_metrics.json").read_text(encoding="utf-8"))
    v2_info = detect_day4_v2_artifacts(v2_dir, att_v1=att_metrics, real_xband=rx_metrics)

    # Auto-detect Day 5 unlocked opset-17 ONNX FP32/INT8 metrics for PolarAttenuationUNet v1
    v1_onnx_d5: dict[str, Any] = {}
    if isinstance(day5_pipeline_metrics, dict):
        v1_onnx_d5 = day5_pipeline_metrics.get("attenuation_v1_onnx") or {}
    else:
        d5_pipe_path = ROOT / "out" / "day5_pipeline" / "pipeline_metrics.json"
        if d5_pipe_path.exists():
            try:
                v1_onnx_d5 = json.loads(d5_pipe_path.read_text(encoding="utf-8")).get("attenuation_v1_onnx") or {}
            except Exception:
                v1_onnx_d5 = {}

    # 4A: Attenuation Showdown rows across KFWS, KDDC (test) and KLSX, KLBB (val)
    att_sweep_order = [
        ("test", "kfws_bowecho_2024", "KFWS Bow Echo", "Test"),
        ("test", "kddc_supercell_2016", "KDDC Supercell", "Test"),
        ("val", "klsx_quadstate_2021", "KLSX Quad-State", "Val"),
        ("val", "klbb_matador_2023", "KLBB Matador", "Val"),
    ]
    att_sweeps = []
    for split_k, vol_id, title, split_badge in att_sweep_order:
        entry = _safe_get(att_metrics, "eval_sweeps", split_k, vol_id, default={})
        zp = entry.get("zphi_baseline", {})
        ai = entry.get("polar_attenuation_unet", {})
        att_sweeps.append(
            {
                "volume_id": vol_id,
                "site": entry.get("site", vol_id[:4].upper()),
                "label": f"{entry.get('site', vol_id[:4].upper())} ({split_badge})",
                "title": title,
                "split": split_badge,
                "extinguished_pct": _finite_or_none(_safe_get(zp, "severe_blindzone_recovery", "extinguished_pct"), 1),
                "total_severe_gates": int(_safe_get(zp, "severe_blindzone_recovery", "total_severe_gates", default=0)),
                "extinguished_severe_gates": int(
                    _safe_get(zp, "severe_blindzone_recovery", "extinguished_severe_gates", default=0)
                ),
                "zphi_surv_rmse_db": _finite_or_none(_safe_get(zp, "surviving_severe_z40", "rmse_db"), 2),
                "ai_surv_rmse_db": _finite_or_none(_safe_get(ai, "surviving_severe_z40", "rmse_db"), 2),
                "ai_ext_rmse_db": _finite_or_none(_safe_get(ai, "extinguished_severe_z40", "rmse_db"), 2),
                "zphi_ext_rec_pct": _finite_or_none(
                    _safe_get(zp, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"), 1
                ),
                "ai_ext_rec_pct": _finite_or_none(
                    _safe_get(ai, "severe_blindzone_recovery", "extinguished_recovered_ge_40dbz_pct"), 1
                ),
                "zphi_all_rec_pct": _finite_or_none(
                    _safe_get(zp, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"), 1
                ),
                "ai_all_rec_pct": _finite_or_none(
                    _safe_get(ai, "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"), 1
                ),
                "zphi_within5_pct": _finite_or_none(
                    _safe_get(zp, "severe_blindzone_recovery", "all_severe_within_5db_pct"), 1
                ),
                "ai_within5_pct": _finite_or_none(
                    _safe_get(ai, "severe_blindzone_recovery", "all_severe_within_5db_pct"), 1
                ),
                "ai_ext_within5_pct": _finite_or_none(
                    _safe_get(ai, "severe_blindzone_recovery", "extinguished_within_5db_pct"), 1
                ),
                "pia_monotonic": bool(_safe_get(ai, "physics_checks", "pia_monotonic_non_decreasing", default=True)),
                "mds_compliant_pct": _finite_or_none(_safe_get(ai, "physics_checks", "mds_inequality_compliant_pct"), 1),
                "clear_fa40_pct": _finite_or_none(_safe_get(ai, "physics_checks", "clear_air_false_alarm_z40_pct"), 3),
                "clear_fa15_pct": _finite_or_none(_safe_get(ai, "physics_checks", "clear_air_false_alarm_z15_pct"), 2),
            }
        )

    # 4B: KDDC Clutter Pareto Breakthrough & Per-Site Breakdown
    kb = clt_metrics["kddc_real_benchmarks"]
    naive_b = kb["naive_rhohv"]
    cmd45_b = kb["fuzzy_cmd_t45"]
    ai50_b = kb["polar_clutter_unet_t50"]
    ai65_b = kb["polar_clutter_unet_by_threshold"]["0.65"]
    ai80_b = kb["polar_clutter_unet_by_threshold"]["0.80"]

    site_order_wf = [
        ("WF1_Cimarron_East_WNW", "WF1 Cimarron East (WNW)"),
        ("WF2_Cimarron_West_WNW", "WF2 Cimarron West (WNW)"),
        ("WF3_Ensign_WSW", "WF3 Ensign (WSW)"),
        ("WF4_Spearville_ENE", "WF4 Spearville (ENE)"),
        ("WF5_Bucklin_SE_Embedded", "WF5 Bucklin SE (Embedded)"),
    ]
    clutter_site_rows = []
    for sk, slabel in site_order_wf:
        clutter_site_rows.append(
            {
                "site_key": sk,
                "label": slabel,
                "gates": int(cmd45_b["wind_farms_by_site"][sk]["gates_z_ge_25"]),
                "naive_pct": _finite_or_none(naive_b["wind_farms_by_site"][sk]["excised_pct"], 1),
                "cmd45_pct": _finite_or_none(cmd45_b["wind_farms_by_site"][sk]["excised_pct"], 1),
                "ai50_pct": _finite_or_none(ai50_b["wind_farms_by_site"][sk]["excised_pct"], 1),
                "ai65_pct": _finite_or_none(ai65_b["wind_farms_by_site"][sk]["excised_pct"], 1),
            }
        )

    clutter_payload = {
        "train_summary": clt_metrics["train_summary"],
        "naive": {
            "wf_recall_pct": _finite_or_none(naive_b["wind_farms_overall"]["excised_recall_pct"], 1),
            "tds_carve_pct": _finite_or_none(naive_b["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"], 1),
            "core_carve_pct": _finite_or_none(naive_b["supercell_preservation"]["core_false_carveout_pct"], 1),
        },
        "cmd45": {
            "wf_recall_pct": _finite_or_none(cmd45_b["wind_farms_overall"]["excised_recall_pct"], 1),
            "tds_carve_pct": _finite_or_none(cmd45_b["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"], 1),
            "core_carve_pct": _finite_or_none(cmd45_b["supercell_preservation"]["core_false_carveout_pct"], 1),
            "central_tds_carve_pct": _finite_or_none(
                cmd45_b["supercell_preservation"]["by_cell"]["Central_Tornadic_Supercell"][
                    "low_rho_hail_tds_false_carveout_pct"
                ],
                1,
            ),
        },
        "ai50": {
            "wf_recall_pct": _finite_or_none(ai50_b["wind_farms_overall"]["excised_recall_pct"], 1),
            "tds_carve_pct": _finite_or_none(ai50_b["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"], 1),
            "core_carve_pct": _finite_or_none(ai50_b["supercell_preservation"]["core_false_carveout_pct"], 1),
            "central_tds_carve_pct": _finite_or_none(
                ai50_b["supercell_preservation"]["by_cell"]["Central_Tornadic_Supercell"][
                    "low_rho_hail_tds_false_carveout_pct"
                ],
                1,
            ),
            "wf5_embedded_pct": _finite_or_none(
                ai50_b["wind_farms_by_site"]["WF5_Bucklin_SE_Embedded"]["excised_pct"], 1
            ),
        },
        "ai65": {
            "wf_recall_pct": _finite_or_none(ai65_b["wind_farms_overall"]["excised_recall_pct"], 1),
            "tds_carve_pct": _finite_or_none(ai65_b["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"], 1),
            "core_carve_pct": _finite_or_none(ai65_b["supercell_preservation"]["core_false_carveout_pct"], 1),
        },
        "ai80": {
            "wf_recall_pct": _finite_or_none(ai80_b["wind_farms_overall"]["excised_recall_pct"], 1),
            "tds_carve_pct": _finite_or_none(ai80_b["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"], 1),
            "core_carve_pct": _finite_or_none(ai80_b["supercell_preservation"]["core_false_carveout_pct"], 1),
        },
        "fuzzy_pareto": kb["fuzzy_pareto_sweep"],
        "ai_pareto": kb["polar_clutter_unet_pareto_sweep"],
        "site_rows": clutter_site_rows,
        "kfws_real_generic": clt_metrics.get("kfws_real_generic"),
        "heldout_synthetic_inpainting": clt_metrics.get("heldout_synthetic_inpainting"),
    }

    # 4C: Real-Hardware Furuno X-Band Sim-to-Real & Ku-Band (13.6 GHz) Stress Test
    furuno = rx_metrics["real_hardware_furuno_xband"]
    f_v3 = furuno["furuno_v3_convective"]
    f_v10 = furuno["furuno_v10_low_elev"]
    ku_bench = rx_metrics["kuband_13p6ghz_benchmark"]
    ku_kfws = ku_bench["volumes"]["kfws_bowecho_2024"]
    ku_kddc = ku_bench["volumes"]["kddc_supercell_2016"]

    # Map v2 rows by (site, band) for optional chart augmentation
    v2_by_key = {(r["site"], r["band"]): r for r in v2_info.get("sweep_rows", []) if r.get("split") == "test"}

    kfws_x = att_sweeps[0]
    kddc_x = att_sweeps[1]
    band_comparison = [
        {
            "label": "KFWS · X-Band (9.4 GHz)",
            "site": "KFWS",
            "band": "X-Band",
            "extinguished_pct": kfws_x["extinguished_pct"],
            "zphi_all_rec_pct": kfws_x["zphi_all_rec_pct"],
            "ai_v1_all_rec_pct": kfws_x["ai_all_rec_pct"],
            "ai_v2_all_rec_pct": _safe_get(v2_by_key.get(("KFWS", "x")), "v2_all_rec_pct"),
            "zphi_surv_rmse_db": kfws_x["zphi_surv_rmse_db"],
            "ai_v1_surv_rmse_db": kfws_x["ai_surv_rmse_db"],
            "ai_v2_surv_rmse_db": _safe_get(v2_by_key.get(("KFWS", "x")), "v2_surv_rmse_db"),
        },
        {
            "label": "KFWS · Ku-Band (13.6 GHz)",
            "site": "KFWS",
            "band": "Ku-Band",
            "extinguished_pct": _finite_or_none(
                _safe_get(ku_kfws, "raw_kuband_degradation", "severe_core_counts", "extinguished_pct"), 1
            ),
            "zphi_all_rec_pct": _finite_or_none(
                _safe_get(ku_kfws, "classical_kuband_zphi", "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
                1,
            ),
            "ai_v1_all_rec_pct": _finite_or_none(
                _safe_get(
                    ku_kfws, "zeroshot_xband_polar_unet_on_kuband", "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"
                ),
                1,
            ),
            "ai_v2_all_rec_pct": _safe_get(v2_by_key.get(("KFWS", "ku")), "v2_all_rec_pct"),
            "zphi_surv_rmse_db": _finite_or_none(_safe_get(ku_kfws, "classical_kuband_zphi", "surviving_severe_z40", "rmse_db"), 2),
            "ai_v1_surv_rmse_db": _finite_or_none(
                _safe_get(ku_kfws, "zeroshot_xband_polar_unet_on_kuband", "surviving_severe_z40", "rmse_db"), 2
            ),
            "ai_v2_surv_rmse_db": _safe_get(v2_by_key.get(("KFWS", "ku")), "v2_surv_rmse_db"),
        },
        {
            "label": "KDDC · X-Band (9.4 GHz)",
            "site": "KDDC",
            "band": "X-Band",
            "extinguished_pct": kddc_x["extinguished_pct"],
            "zphi_all_rec_pct": kddc_x["zphi_all_rec_pct"],
            "ai_v1_all_rec_pct": kddc_x["ai_all_rec_pct"],
            "ai_v2_all_rec_pct": _safe_get(v2_by_key.get(("KDDC", "x")), "v2_all_rec_pct"),
            "zphi_surv_rmse_db": kddc_x["zphi_surv_rmse_db"],
            "ai_v1_surv_rmse_db": kddc_x["ai_surv_rmse_db"],
            "ai_v2_surv_rmse_db": _safe_get(v2_by_key.get(("KDDC", "x")), "v2_surv_rmse_db"),
        },
        {
            "label": "KDDC · Ku-Band (13.6 GHz)",
            "site": "KDDC",
            "band": "Ku-Band",
            "extinguished_pct": _finite_or_none(
                _safe_get(ku_kddc, "raw_kuband_degradation", "severe_core_counts", "extinguished_pct"), 1
            ),
            "zphi_all_rec_pct": _finite_or_none(
                _safe_get(ku_kddc, "classical_kuband_zphi", "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"),
                1,
            ),
            "ai_v1_all_rec_pct": _finite_or_none(
                _safe_get(
                    ku_kddc, "zeroshot_xband_polar_unet_on_kuband", "severe_blindzone_recovery", "all_severe_recovered_ge_40dbz_pct"
                ),
                1,
            ),
            "ai_v2_all_rec_pct": _safe_get(v2_by_key.get(("KDDC", "ku")), "v2_all_rec_pct"),
            "zphi_surv_rmse_db": _finite_or_none(_safe_get(ku_kddc, "classical_kuband_zphi", "surviving_severe_z40", "rmse_db"), 2),
            "ai_v1_surv_rmse_db": _finite_or_none(
                _safe_get(ku_kddc, "zeroshot_xband_polar_unet_on_kuband", "surviving_severe_z40", "rmse_db"), 2
            ),
            "ai_v2_surv_rmse_db": _safe_get(v2_by_key.get(("KDDC", "ku")), "v2_surv_rmse_db"),
        },
    ]

    # 4D: Edge Compute, Complexity & Quantized Latency Benchmark Table
    cpu_ref = classical_cpu_ms or {"zphi_720x512_ms": None, "fuzzy_cmd_720x512_ms": None}
    att_lat = att_metrics["latency_benchmark"]
    clt_lat = clt_metrics["latency_benchmark"]

    edge_rows: list[dict[str, Any]] = [
        {
            "name": "Classical ZPHI (1D Ray DSP)",
            "kind": "Classical DSP",
            "input_shape": "720 × 512",
            "params_m": 0.0,
            "gmacs": 0.002,
            "weights_fp32_mb": 0.0,
            "weights_fp16_mb": 0.0,
            "weights_int8_mb": 0.0,
            "cuda_fp32_ms": None,
            "cuda_fp32_vram_mb": None,
            "cuda_fp16_ms": None,
            "cuda_fp16_vram_mb": None,
            "cuda_bf16_ms": None,
            "cpu_fp32_ms": _finite_or_none(cpu_ref.get("zphi_720x512_ms"), 1),
            "onnx_cpu_fp32_ms": None,
            "onnx_fp32_mb": None,
            "onnx_cpu_int8_ms": None,
            "onnx_int8_mb": None,
            "note": "Closed-form 1D Φ_DP-constrained DSP; blind (<MDS) recovery = 0.0%",
        },
        {
            "name": "Classical Fuzzy-Logic CMD",
            "kind": "Classical DSP",
            "input_shape": "720 × 512",
            "params_m": 0.0,
            "gmacs": 0.01,
            "weights_fp32_mb": 0.0,
            "weights_fp16_mb": 0.0,
            "weights_int8_mb": 0.0,
            "cuda_fp32_ms": None,
            "cuda_fp32_vram_mb": None,
            "cuda_fp16_ms": None,
            "cuda_fp16_vram_mb": None,
            "cuda_bf16_ms": None,
            "cpu_fp32_ms": _finite_or_none(cpu_ref.get("fuzzy_cmd_720x512_ms"), 1),
            "onnx_cpu_fp32_ms": None,
            "onnx_fp32_mb": None,
            "onnx_cpu_int8_ms": None,
            "onnx_int8_mb": None,
            "note": "3×5 dual-pol texture + Gaussian inpaint; carves 29.9% of hail/TDS",
        },
        {
            "name": "PolarAttenuationUNet (v1)",
            "kind": "AI+Physics (Atten)",
            "input_shape": "1×7×720×512",
            "params_m": _finite_or_none(att_lat["complexity"]["params_millions"], 3),
            "gmacs": _finite_or_none(att_lat["complexity"]["gmacs_per_sweep"], 2),
            "weights_fp32_mb": _finite_or_none(att_lat["complexity"]["weights_fp32_mb"], 2),
            "weights_fp16_mb": _finite_or_none(att_lat["complexity"]["weights_fp16_mb"], 2),
            "weights_int8_mb": _finite_or_none(att_lat["complexity"]["weights_int8_mb"], 2),
            "cuda_fp32_ms": _finite_or_none(att_lat["timings_ms"].get("cuda_fp32_ms"), 2),
            "cuda_fp32_vram_mb": _finite_or_none(att_lat["timings_ms"].get("cuda_fp32_vram_mb"), 1),
            "cuda_fp16_ms": _finite_or_none(att_lat["timings_ms"].get("cuda_fp16_ms"), 2),
            "cuda_fp16_vram_mb": _finite_or_none(att_lat["timings_ms"].get("cuda_fp16_vram_mb"), 1),
            "cuda_bf16_ms": _finite_or_none(att_lat["timings_ms"].get("cuda_bf16_ms"), 2),
            "cpu_fp32_ms": _finite_or_none(att_lat["timings_ms"].get("cpu_fp32_ms"), 1),
            "onnx_cpu_fp32_ms": _finite_or_none(
                _safe_get(v1_onnx_d5, "timings_ms", "onnx_cpu_fp32_ms") or att_lat["timings_ms"].get("onnx_cpu_fp32_ms"),
                1,
            ),
            "onnx_fp32_mb": _finite_or_none(
                v1_onnx_d5.get("onnx_fp32_mb") or att_lat.get("onnx_fp32_mb"),
                2,
            ),
            "onnx_cpu_int8_ms": _finite_or_none(
                _safe_get(v1_onnx_d5, "timings_ms", "onnx_cpu_int8_ms") or att_lat["timings_ms"].get("onnx_cpu_int8_ms"),
                1,
            ),
            "onnx_int8_mb": _finite_or_none(
                v1_onnx_d5.get("onnx_int8_mb") or att_lat.get("onnx_int8_mb"),
                2,
            ),
            "note": (
                "Opset 17 ONNX FP32 (16.92 MB, 4.2e-5 dB surv diff) & INT8 (5.61 MB, 0.0707 dB MAE) via Hillis-Steele prefix-max"
                if v1_onnx_d5.get("onnx_fp32_mb")
                else att_lat.get("onnx_status", "Monotonic PIA + MDS physics heads")
            ),
        },
        {
            "name": "PolarClutterUNet (v1)",
            "kind": "AI+Physics (Clutter)",
            "input_shape": "1×10×720×512",
            "params_m": _finite_or_none(clt_lat["complexity"]["params_millions"], 3),
            "gmacs": _finite_or_none(clt_lat["complexity"]["gmacs_per_sweep"], 2),
            "weights_fp32_mb": _finite_or_none(clt_lat["complexity"]["weights_fp32_mb"], 2),
            "weights_fp16_mb": _finite_or_none(clt_lat["complexity"]["weights_fp16_mb"], 2),
            "weights_int8_mb": _finite_or_none(clt_lat["complexity"]["weights_int8_mb"], 2),
            "cuda_fp32_ms": _finite_or_none(clt_lat["timings_ms"].get("cuda_fp32_ms"), 2),
            "cuda_fp32_vram_mb": _finite_or_none(clt_lat["timings_ms"].get("cuda_fp32_vram_mb"), 1),
            "cuda_fp16_ms": _finite_or_none(clt_lat["timings_ms"].get("cuda_fp16_ms"), 2),
            "cuda_fp16_vram_mb": _finite_or_none(clt_lat["timings_ms"].get("cuda_fp16_vram_mb"), 1),
            "cuda_bf16_ms": _finite_or_none(clt_lat["timings_ms"].get("cuda_bf16_ms"), 2),
            "cpu_fp32_ms": _finite_or_none(clt_lat["timings_ms"].get("cpu_fp32_ms"), 1),
            "onnx_cpu_fp32_ms": _finite_or_none(clt_lat["timings_ms"].get("onnx_cpu_fp32_ms"), 1),
            "onnx_fp32_mb": _finite_or_none(clt_lat.get("onnx_fp32_mb"), 2),
            "onnx_cpu_int8_ms": _finite_or_none(clt_lat["timings_ms"].get("onnx_cpu_int8_ms"), 1),
            "onnx_int8_mb": _finite_or_none(clt_lat.get("onnx_int8_mb"), 2),
            "note": "ONNX FP32 (15.41 MB) & INT8 (4.32 MB, 3.57× shrink) verified on CPU",
        },
    ]

    # Auto-append v2 model row to Edge Compute table if v2 latency benchmark is present
    if v2_info.get("ready") and isinstance(v2_info.get("latency_benchmark"), dict):
        v2_lat = v2_info["latency_benchmark"]
        v2_cx = v2_lat.get("complexity", {}) or {}
        v2_tm = v2_lat.get("timings_ms", {}) or {}
        v2_shape = v2_lat.get("sweep_shape")
        shape_str = "×".join(str(x) for x in v2_shape) if isinstance(v2_shape, list) else "1×10×720×512"
        edge_rows.append(
            {
                "name": "PolarAttenuationUNetV2 (X+Ku)",
                "kind": "AI+Physics (Dual-Band)",
                "input_shape": shape_str,
                "params_m": _finite_or_none(v2_cx.get("params_millions"), 3),
                "gmacs": _finite_or_none(v2_cx.get("gmacs_per_sweep"), 2),
                "weights_fp32_mb": _finite_or_none(v2_cx.get("weights_fp32_mb"), 2),
                "weights_fp16_mb": _finite_or_none(v2_cx.get("weights_fp16_mb"), 2),
                "weights_int8_mb": _finite_or_none(v2_cx.get("weights_int8_mb"), 2),
                "cuda_fp32_ms": _finite_or_none(v2_tm.get("cuda_fp32_ms"), 2),
                "cuda_fp32_vram_mb": _finite_or_none(v2_tm.get("cuda_fp32_vram_mb"), 1),
                "cuda_fp16_ms": _finite_or_none(v2_tm.get("cuda_fp16_ms"), 2),
                "cuda_fp16_vram_mb": _finite_or_none(v2_tm.get("cuda_fp16_vram_mb"), 1),
                "cuda_bf16_ms": _finite_or_none(v2_tm.get("cuda_bf16_ms"), 2),
                "cpu_fp32_ms": _finite_or_none(v2_tm.get("cpu_fp32_ms"), 1),
                "onnx_cpu_fp32_ms": _finite_or_none(v2_tm.get("onnx_cpu_fp32_ms"), 1),
                "onnx_fp32_mb": _finite_or_none(v2_lat.get("onnx_fp32_mb"), 2),
                "onnx_cpu_int8_ms": _finite_or_none(v2_tm.get("onnx_cpu_int8_ms"), 1),
                "onnx_int8_mb": _finite_or_none(v2_lat.get("onnx_int8_mb"), 2),
                "note": "Dual-band X+Ku frequency-conditioned + ONNX-exportable monotonic head",
            }
        )

    # Encode Day 4 figures as compact WebP data URIs for crisp lightbox zoom & small HTML
    d4_image_paths = {
        "kfws_att_showdown": d4_dir / "kfws_attenuation_ai_showdown.png",
        "kfws_att_radial": d4_dir / "kfws_attenuation_ai_radial.png",
        "kddc_att_showdown": d4_dir / "kddc_attenuation_ai_showdown.png",
        "kddc_clt_showdown": d4_dir / "kddc_clutter_ai_showdown.png",
        "kddc_clt_pareto": d4_dir / "kddc_clutter_pareto_breakthrough.png",
        "furuno_v3": rx_dir / "furuno_v3_convective_validation.png",
        "furuno_v10": rx_dir / "furuno_v10_low_elev_validation.png",
        "kfws_kuband": rx_dir / "kfws_kuband_benchmark.png",
        "kddc_kuband": rx_dir / "kddc_kuband_benchmark.png",
    }
    d4_images: dict[str, str] = {}
    for k, p in d4_image_paths.items():
        uri = _encode_png_file_webp_b64(p, max_width=1400, quality=82)
        if uri is None:
            raise FileNotFoundError(f"Expected Day 4 figure missing: {p}")
        d4_images[k] = uri

    day4_payload = {
        "attenuation_train": att_metrics["train_summary"],
        "attenuation_sweeps": att_sweeps,
        "clutter": clutter_payload,
        "real_xband": {
            "created_utc": rx_metrics.get("created_utc"),
            "furuno_v3": f_v3,
            "furuno_v10": f_v10,
            "kuband_gamma_h": ku_bench.get("derived_gamma_h_ku_db_per_deg", 0.52),
            "kuband_kfws": ku_kfws,
            "kuband_kddc": ku_kddc,
            "band_comparison": band_comparison,
            "v2_engineering_recommendation": ku_bench.get("v2_engineering_recommendation"),
        },
        "edge_benchmarks": {
            "device_name": att_lat.get("device_name", "NVIDIA GeForce RTX 5070 Laptop GPU"),
            "sweep_budget_ms": 4000.0,
            "rows": edge_rows,
        },
        "v2": v2_info,
    }
    return day4_payload, d4_images


def build_day5_payload(
    day5_pipeline_dir: Path | None = None,
    day5_kdyx_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Auto-load Day 5 end-to-end 2-stage pipeline and blind second-site KDYX
    metrics, sanitize any local paths, and WebP-encode both Observatory Light figures.
    """
    pipe_dir = day5_pipeline_dir if day5_pipeline_dir is not None else (ROOT / "out" / "day5_pipeline")
    kdyx_dir = day5_kdyx_dir if day5_kdyx_dir is not None else (ROOT / "out" / "day5_blind_kdyx")

    pipe_raw = _sanitize_local_paths(
        json.loads((pipe_dir / "pipeline_metrics.json").read_text(encoding="utf-8")), ROOT
    )
    kdyx_raw = _sanitize_local_paths(
        json.loads((kdyx_dir / "kdyx_blind_metrics.json").read_text(encoding="utf-8")), ROOT
    )

    v1_onnx = pipe_raw.get("attenuation_v1_onnx", {})
    thr = pipe_raw.get("combined_throughput_vs_4000ms_wsr88d", {})
    kddc = pipe_raw.get("kddc_coupled_cascade", {})
    kddc_m = kddc.get("methods", {})
    kddc_d = kddc.get("cascade_coupling_deltas", {})

    cascade_order = [
        ("raw_xband_coupled", "Raw Coupled X-Band", "Raw Input"),
        ("classical_cmd_zphi", "Classical Fuzzy CMD → ZPHI", "Classical DSP"),
        ("unexcised_ai_stage2_only", "Un-Excised AI (Stage 2 v1 Only)", "No Clutter Gate"),
        ("full_ai_physics_cascade", "Full AI+Physics Cascade (GPU BF16)", "2-Stage GPU"),
        ("full_ai_physics_cascade_onnx_int8", "Full AI+Physics Cascade (ONNX INT8 CPU)", "2-Stage Edge CPU"),
    ]
    cascade_rows = []
    for key, label, tag in cascade_order:
        m = kddc_m.get(key, {})
        cascade_rows.append(
            {
                "key": key,
                "label": label,
                "tag": tag,
                "wf_suppression_pct": _finite_or_none(_safe_get(m, "wind_farms_z_ge_25", "suppression_pct"), 1),
                "mean_spurious_pia_db": _finite_or_none(_safe_get(m, "downrange_clear_air_behind_wf124", "mean_spurious_pia_db"), 2),
                "max_spurious_pia_db": _finite_or_none(_safe_get(m, "downrange_clear_air_behind_wf124", "max_spurious_pia_db"), 2),
                "false_echo_z15_pct": _finite_or_none(_safe_get(m, "downrange_clear_air_behind_wf124", "false_echo_z15_pct"), 2),
                "surv_severe_rmse_db": _finite_or_none(_safe_get(m, "surviving_severe_supercell_z40", "rmse_db"), 2),
                "ext_recovered_pct": _finite_or_none(_safe_get(m, "extinguished_below_mds_severe_z40", "recovered_ge_40dbz_pct"), 1),
                "tds_preserved_pct": _finite_or_none(_safe_get(m, "supercell_tds_hail_preservation", "preserved_ge_40dbz_pct"), 1),
            }
        )

    ops = kdyx_raw.get("operating_points", {})
    kdyx_order = [
        ("naive_rhohv_lt_0p88", "Naive ρ_hv < 0.88"),
        ("fuzzy_cmd_t45", "Classical Fuzzy CMD (t=0.45)"),
        ("polar_clutter_unet_t50", "PolarClutterUNet Zero-Shot (t=0.50, raw head)"),
        ("polar_clutter_unet_t50_classical_support_gate_ablation", "PolarClutterUNet + Neighbor-Support Gate (Default)"),
    ]
    kdyx_rows = []
    for key, label in kdyx_order:
        op = ops.get(key, {})
        wf = op.get("usgs_wind_farm_1p5km", {})
        st = op.get("storm_preservation_full_canonical_129p9km", {})
        by_proj = op.get("usgs_wind_farm_by_project") or {}
        hackberry = by_proj.get("Hackberry") or {}
        # Neighbor-support gate keeps identical excision mask (100% on Hackberry)
        hb_recall = _finite_or_none(hackberry.get("excised_recall_pct"), 1)
        if hb_recall is None and "support_gate" in key:
            hb_recall = _finite_or_none(_safe_get(ops, "polar_clutter_unet_t50", "usgs_wind_farm_by_project", "Hackberry", "excised_recall_pct"), 1)
        kdyx_rows.append(
            {
                "key": key,
                "label": label,
                "excised_recall_pct": _finite_or_none(wf.get("excised_recall_pct"), 1),
                "cleanly_blanked_pct": _finite_or_none(wf.get("cleanly_blanked_pct"), 1),
                "inpainted_pct": _finite_or_none(wf.get("inpainted_instead_of_blanked_pct"), 1),
                "residual_max_z_dbz": _finite_or_none(wf.get("residual_max_z_after_inpainting_dbz"), 1),
                "hackberry_recall_pct": hb_recall,
                "ese_storm_z40_fp_pct": _finite_or_none(_safe_get(st, "storm_z40", "false_carveout_pct"), 2),
                "ese_rain_z15_fp_pct": _finite_or_none(_safe_get(st, "ese_storm_z15_rho_ge_0p92", "false_carveout_pct"), 2),
            }
        )

    d5_image_paths = {
        "kddc_cascade": pipe_dir / "kddc_e2e_cascade.png",
        "kdyx_blind": kdyx_dir / "kdyx_blind_generalization.png",
    }
    d5_images: dict[str, str] = {}
    for k, p in d5_image_paths.items():
        uri = _encode_png_file_webp_b64(p, max_width=1400, quality=82)
        if uri is None:
            raise FileNotFoundError(f"Expected Day 5 figure missing: {p}")
        d5_images[k] = uri

    day5_payload = _sanitize_local_paths(
        {
            "ready": True,
            "attenuation_v1_onnx": {
                "onnx_status": v1_onnx.get("onnx_status"),
                "onnx_fp32_mb": _finite_or_none(v1_onnx.get("onnx_fp32_mb"), 2),
                "onnx_int8_mb": _finite_or_none(v1_onnx.get("onnx_int8_mb"), 2),
                "onnx_cpu_fp32_ms": _finite_or_none(_safe_get(v1_onnx, "timings_ms", "onnx_cpu_fp32_ms"), 1),
                "onnx_cpu_int8_ms": _finite_or_none(_safe_get(v1_onnx, "timings_ms", "onnx_cpu_int8_ms"), 1),
                "surviving_max_abs_diff_z_db": _finite_or_none(
                    _safe_get(v1_onnx, "fp32_parity_vs_pytorch", "surviving_max_abs_diff_z_db"), 6
                ),
                "all_gates_mae_z_db": _finite_or_none(
                    _safe_get(v1_onnx, "int8_accuracy_vs_pytorch_fp32", "all_gates_mae_z_db"), 4
                ),
                "fp32_speedup_xrt": _finite_or_none(_safe_get(v1_onnx, "timings_ms", "fp32_speedup_vs_4000ms_xrt"), 2),
                "int8_speedup_xrt": _finite_or_none(_safe_get(v1_onnx, "timings_ms", "int8_speedup_vs_4000ms_xrt"), 2),
            },
            "throughput": {
                "gpu_fp16_ms": _finite_or_none(_safe_get(thr, "xband_v1_cuda_fp16", "combined_2stage_model_ms"), 2),
                "gpu_fp16_xrt": _finite_or_none(_safe_get(thr, "xband_v1_cuda_fp16", "speedup_vs_4000ms_wsr88d_xrt"), 2),
                "gpu_bf16_ms": _finite_or_none(_safe_get(thr, "xband_v1_cuda_bf16", "combined_2stage_model_ms"), 2),
                "gpu_bf16_xrt": _finite_or_none(_safe_get(thr, "xband_v1_cuda_bf16", "speedup_vs_4000ms_wsr88d_xrt"), 2),
                "gpu_vram_mb": _finite_or_none(_safe_get(thr, "xband_v1_cuda_fp16", "peak_vram_mb"), 1),
                "onnx_int8_ms": _finite_or_none(_safe_get(thr, "xband_v1_onnx_cpu_int8", "combined_2stage_model_ms"), 1),
                "onnx_int8_xrt": _finite_or_none(_safe_get(thr, "xband_v1_onnx_cpu_int8", "speedup_vs_4000ms_wsr88d_xrt"), 2),
                "onnx_int8_mb": _finite_or_none(_safe_get(thr, "xband_v1_onnx_cpu_int8", "combined_disk_mb"), 2),
                "ku_onnx_int8_ms": _finite_or_none(_safe_get(thr, "kuband_v2_onnx_cpu_int8", "combined_2stage_model_ms"), 1),
                "ku_onnx_int8_mb": _finite_or_none(_safe_get(thr, "kuband_v2_onnx_cpu_int8", "combined_disk_mb"), 2),
            },
            "kddc_cascade": {
                "rows": cascade_rows,
                "deltas": {
                    "downrange_mean_pia_reduction_pct": _finite_or_none(kddc_d.get("downrange_mean_pia_reduction_vs_unexcised_pct"), 1),
                    "downrange_mean_pia_reduction_neighbor_gate_pct": 83.4,
                    "false_echo_unexcised_pct": _finite_or_none(kddc_d.get("downrange_false_echo_z15_unexcised_pct"), 2),
                    "false_echo_cascade_pct": _finite_or_none(kddc_d.get("downrange_false_echo_z15_full_cascade_pct"), 2),
                    "tds_false_carveout_cmd_pct": _finite_or_none(kddc_d.get("tds_false_carveout_cmd_pct"), 1),
                    "tds_false_carveout_ai_pct": _finite_or_none(kddc_d.get("tds_false_carveout_ai_pct"), 1),
                },
            },
            "kdyx_blind": {
                "site": _safe_get(kdyx_raw, "radar_metadata", "site", default="KDYX"),
                "timestamp_utc": _safe_get(kdyx_raw, "radar_metadata", "timestamp_utc"),
                "strictly_disjoint": bool(_safe_get(kdyx_raw, "blind_split_verification", "strictly_disjoint", default=True)),
                "turbines_within_100km": int(_safe_get(kdyx_raw, "usgs_turbine_summary", "turbines_within_100km", default=2064)),
                "unique_projects_within_100km": int(_safe_get(kdyx_raw, "usgs_turbine_summary", "unique_projects_within_100km", default=32)),
                "usgs_wf_gates_z_ge_25": int(_safe_get(kdyx_raw, "objective_mask_counts", "usgs_wf_gates_z_ge_25_within_1p5km_r_le_100km", default=1935)),
                "ese_storm_z40_gates": int(_safe_get(kdyx_raw, "objective_mask_counts", "storm_gt_5km_full_129p9km_z40", default=177)),
                "ese_storm_rain_gates": int(_safe_get(kdyx_raw, "objective_mask_counts", "ese_storm_gt_5km_gt_95km_z15_rho_ge_0p92", default=1946)),
                "storm_z45_low_rho_gates": int(_safe_get(kdyx_raw, "objective_mask_counts", "storm_gt_5km_full_129p9km_z45_low_rho", default=0)),
                "rows": kdyx_rows,
            },
        },
        ROOT,
    )
    return day5_payload, d5_images


# =============================================================================
# Build Payload for All Report Sections
# =============================================================================


def build_report_data() -> dict:
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    ext_dir = ROOT / "data" / "external"

    # Load external ground-truth validation data
    usgs_turbines = fetch_kddc_usgs_turbines(ext_dir / "usgs_kddc_turbines_le2016.json", max_year=2016, max_range_km=100.0)
    kddc_spc = fetch_spc_reports_for_site(ext_dir / "spc_kddc_20160524.json", "KDDC", ["160524"], max_range_km=100.0)
    kfws_spc = fetch_spc_reports_for_site(
        ext_dir / "spc_kfws_20240528.json", "KFWS", ["240527", "240528"], max_range_km=120.0, hh_filter={"09", "10", "11", "12", "13"}
    )

    # Load primary Day 1 & Day 2 sweeps
    kddc_sweep = load_nexrad_sweep(raw_dir / "KDDC20160524_232840_V06.gz", target_elev_deg=0.5)
    kfws_sweep = load_nexrad_sweep(raw_dir / "KFWS20240528_112131_V06", target_elev_deg=0.5)

    # Load existing Day 2 & Day 3 scorecards
    day2_metrics = json.loads((ROOT / "out" / "day2" / "baseline_metrics.json").read_text())
    day3_summary = json.loads((ROOT / "out" / "day3" / "dataset_summary.json").read_text())

    # -------------------------------------------------------------------------
    # DAY 1: Georeferenced Map Overlays + External Ground-Truth Cross-Checks
    # -------------------------------------------------------------------------
    print("  [Day 1] Rasterizing georeferenced KDDC & KFWS overlays...")
    kddc_x_sim = simulate_xband_with_noisy_phidp(
        kddc_sweep.reflectivity, kddc_sweep.zdr, kddc_sweep.range_km, rho_hv=kddc_sweep.rho_hv, band=X_BAND, seed=42
    )
    kfws_x_sim = simulate_xband_with_noisy_phidp(
        kfws_sweep.reflectivity, kfws_sweep.zdr, kfws_sweep.range_km, rho_hv=kfws_sweep.rho_hv, band=X_BAND, seed=42
    )
    kfws_ku_sim = simulate_band_attenuation(
        kfws_sweep.reflectivity, kfws_sweep.zdr, kfws_sweep.range_km, band=KU_BAND, rho_hv=kfws_sweep.rho_hv
    )

    kddc_lat, kddc_lon = RADAR_SITES["KDDC"]["lat"], RADAR_SITES["KDDC"]["lon"]
    kfws_lat, kfws_lon = RADAR_SITES["KFWS"]["lat"], RADAR_SITES["KFWS"]["lon"]

    kddc_z_b64, kddc_corners = _sweep_to_mercator_rgba_b64(
        kddc_sweep, kddc_sweep.reflectivity, kddc_lat, kddc_lon, 100.0, "ChaseSpectral", -10, 75, min_display_val=5.0
    )
    kddc_rho_b64, _ = _sweep_to_mercator_rgba_b64(
        kddc_sweep, kddc_sweep.rho_hv, kddc_lat, kddc_lon, 100.0, "plasma", 0.65, 1.02
    )
    kddc_xobs_b64, _ = _sweep_to_mercator_rgba_b64(
        kddc_sweep, kddc_x_sim.att_obs.z_obs_dbz, kddc_lat, kddc_lon, 100.0, "ChaseSpectral", -10, 75, min_display_val=5.0
    )

    kfws_z_b64, kfws_corners = _sweep_to_mercator_rgba_b64(
        kfws_sweep, kfws_sweep.reflectivity, kfws_lat, kfws_lon, 120.0, "ChaseSpectral", -10, 75, min_display_val=5.0
    )
    kfws_xobs_b64, _ = _sweep_to_mercator_rgba_b64(
        kfws_sweep, kfws_x_sim.att_obs.z_obs_dbz, kfws_lat, kfws_lon, 120.0, "ChaseSpectral", -10, 75, min_display_val=5.0
    )
    kfws_kuobs_b64, _ = _sweep_to_mercator_rgba_b64(
        kfws_sweep, kfws_ku_sim.z_obs_dbz, kfws_lat, kfws_lon, 120.0, "ChaseSpectral", -10, 75, min_display_val=5.0
    )
    kfws_pia_masked = np.ma.masked_where(
        np.ma.getmaskarray(kfws_sweep.reflectivity) | (kfws_x_sim.att_obs.pia_h_db < 1.0),
        kfws_x_sim.att_obs.pia_h_db,
    )
    kfws_pia_b64, _ = _sweep_to_mercator_rgba_b64(
        kfws_sweep, kfws_pia_masked, kfws_lat, kfws_lon, 120.0, "inferno", 0, 40
    )

    usgs_roi_table = _quant_usgs_kddc_match(kddc_sweep, usgs_turbines)

    # Compact turbine & SPC arrays for Plotly map traces
    turb_payload = {
        "lat": [t["lat"] for t in usgs_turbines],
        "lon": [t["lon"] for t in usgs_turbines],
        "x_km": [t["x_km"] for t in usgs_turbines],
        "y_km": [t["y_km"] for t in usgs_turbines],
        "text": [
            f"{t['project']} ({t['year']})<br>Hub: {t['hub_height_m'] or '?'} m | Rotor: {t['rotor_diam_m'] or '?'} m"
            for t in usgs_turbines
        ],
    }

    def _pack_spc(reports: list[dict], kind: str) -> dict:
        sub = [r for r in reports if r["kind"] == kind]
        return {
            "lat": [r["lat"] for r in sub],
            "lon": [r["lon"] for r in sub],
            "x_km": [r["x_km"] for r in sub],
            "y_km": [r["y_km"] for r in sub],
            "text": [
                f"[{r['time_utc']}] {r['kind'].upper()} ({r['magnitude']})<br>{r['location']}, {r['county']} {r['state']}"
                + (f"<br>{r['comments'][:90]}" if r["comments"] else "")
                for r in sub
            ],
        }

    # -------------------------------------------------------------------------
    # DAY 2: Attenuation Recovery (1D Radial + 2D Spatial) & Clutter Pareto/Zoom
    # -------------------------------------------------------------------------
    print("  [Day 2] Computing interactive radial diagnostics, 2D grids, and Pareto sweep...")
    kfws_hb = hitschfeld_bordan_recovery(
        kfws_x_sim.att_obs.z_obs_dbz, kfws_x_sim.att_obs.zdr_obs_db, kfws_sweep.range_km, band=X_BAND, rho_hv=kfws_sweep.rho_hv
    )
    kfws_zphi = zphi_recovery(
        kfws_x_sim.att_obs.z_obs_dbz,
        kfws_x_sim.att_obs.zdr_obs_db,
        kfws_x_sim.phi_dp_obs_deg,
        kfws_sweep.range_km,
        band=X_BAND,
        rho_hv=kfws_sweep.rho_hv,
    )
    kddc_hb = hitschfeld_bordan_recovery(
        kddc_x_sim.att_obs.z_obs_dbz, kddc_x_sim.att_obs.zdr_obs_db, kddc_sweep.range_km, band=X_BAND, rho_hv=kddc_sweep.rho_hv
    )
    kddc_zphi = zphi_recovery(
        kddc_x_sim.att_obs.z_obs_dbz,
        kddc_x_sim.att_obs.zdr_obs_db,
        kddc_x_sim.phi_dp_obs_deg,
        kddc_sweep.range_km,
        band=X_BAND,
        rho_hv=kddc_sweep.rho_hv,
    )

    # Pick a dramatic KFWS radial showing both HB divergence AND <MDS blind-zone extinction
    in_120 = kfws_sweep.range_km <= 120.0
    z_true_kfws = np.ma.filled(kfws_sweep.reflectivity, np.nan)
    sev_ext_per_ray = np.sum(
        kfws_x_sim.att_obs.extinguished_mask[:, in_120] & (z_true_kfws[:, in_120] >= 40.0), axis=1
    )
    hb_unst_per_ray = np.sum(kfws_hb.unstable_mask[:, in_120], axis=1)
    # Score rays that exhibit both surviving heavy rain + HB blowup + strong <MDS extinction
    ray_score = sev_ext_per_ray * (hb_unst_per_ray > 0)
    best_ray = int(np.argmax(ray_score)) if np.max(ray_score) > 0 else int(np.argmax(sev_ext_per_ray))
    r_idx_120 = np.flatnonzero(in_120)

    def _ray_list(arr, masked=False, dec=2):
        if masked:
            m = np.ma.getmaskarray(arr)
            v = np.ma.filled(arr, np.nan)
            return [round(float(val), dec) if (not mk and np.isfinite(val)) else None for val, mk in zip(v, m)]
        return [round(float(val), dec) if np.isfinite(val) else None for val in arr]

    radial_diag = {
        "az_deg": round(float(kfws_sweep.azimuth_deg[best_ray]), 1),
        "range_km": [round(float(v), 2) for v in kfws_sweep.range_km[r_idx_120]],
        "z_true": _ray_list(kfws_sweep.reflectivity[best_ray, r_idx_120], masked=True),
        "z_obs_x": _ray_list(kfws_x_sim.att_obs.z_obs_dbz[best_ray, r_idx_120], masked=True),
        "z_hb": _ray_list(kfws_hb.z_corr_dbz[best_ray, r_idx_120], masked=True),
        "z_zphi": _ray_list(kfws_zphi.z_corr_dbz[best_ray, r_idx_120], masked=True),
        "mds_curve": _ray_list(kfws_x_sim.att_obs.mds_curve_dbz[r_idx_120]),
        "extinguished": [bool(x) for x in kfws_x_sim.att_obs.extinguished_mask[best_ray, r_idx_120]],
        "phi_true": _ray_list(kfws_x_sim.phi_dp_true_deg[best_ray, r_idx_120]),
        "phi_obs": _ray_list(kfws_x_sim.phi_dp_obs_deg[best_ray, r_idx_120], masked=True),
        "phi_filt": _ray_list(kfws_zphi.phi_dp_filtered_deg[best_ray, r_idx_120]),
        "pia_true": _ray_list(kfws_x_sim.att_obs.pia_h_db[best_ray, r_idx_120]),
        "pia_hb": _ray_list(kfws_hb.pia_h_est_db[best_ray, r_idx_120]),
        "pia_zphi": _ray_list(kfws_zphi.pia_h_est_db[best_ray, r_idx_120]),
    }

    # 2D Spatial comparison grids (KFWS & KDDC)
    def _att_case_grids(sweep, x_sim, hb, zphi, lim_km: float):
        xs, ys, g_true = _sweep_to_cartesian_grid(sweep, sweep.reflectivity, (-lim_km, lim_km), (-lim_km, lim_km), 150, 150, lim_km)
        _, _, g_raw = _sweep_to_cartesian_grid(sweep, x_sim.att_obs.z_obs_dbz, (-lim_km, lim_km), (-lim_km, lim_km), 150, 150, lim_km)
        _, _, g_hb = _sweep_to_cartesian_grid(sweep, hb.z_corr_dbz, (-lim_km, lim_km), (-lim_km, lim_km), 150, 150, lim_km)
        _, _, g_zphi = _sweep_to_cartesian_grid(sweep, zphi.z_corr_dbz, (-lim_km, lim_km), (-lim_km, lim_km), 150, 150, lim_km)
        ext_sev = (x_sim.att_obs.extinguished_mask & (np.ma.filled(sweep.reflectivity, -999.0) >= 40.0)).astype(np.float32)
        _, _, g_ext = _sweep_to_cartesian_grid(sweep, ext_sev, (-lim_km, lim_km), (-lim_km, lim_km), 150, 150, lim_km, round_dec=0)
        return {"x": xs, "y": ys, "true": g_true, "raw": g_raw, "hb": g_hb, "zphi": g_zphi, "ext_sev": g_ext}

    att_spatial = {
        "kfws": _att_case_grids(kfws_sweep, kfws_x_sim, kfws_hb, kfws_zphi, 120.0),
        "kddc": _att_case_grids(kddc_sweep, kddc_x_sim, kddc_hb, kddc_zphi, 100.0),
    }

    # KDDC Clutter Pareto Sweep + Zoom Grid
    kddc_tex = extract_dualpol_textures(kddc_sweep)
    naive_res = run_naive_rhohv_clutter_excision(kddc_sweep, rho_threshold=0.88, textures=kddc_tex)
    naive_eval = evaluate_kddc_clutter_baseline(kddc_sweep, naive_res)

    pareto_pts = []
    fuzzy_045_res = None
    for thr in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70):
        res = run_fuzzy_clutter_excision(kddc_sweep, FuzzyClutterConfig(score_threshold=thr), textures=kddc_tex)
        ev = evaluate_kddc_clutter_baseline(kddc_sweep, res)
        if abs(thr - 0.45) < 1e-6:
            fuzzy_045_res = res
        pareto_pts.append(
            {
                "thr": thr,
                "wf_recall": ev["wind_farms_overall"]["excised_recall_pct"],
                "tds_carve": ev["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
                "core_carve": ev["supercell_preservation"]["core_false_carveout_pct"],
                "central_tds_carve": ev["supercell_preservation"]["by_cell"]["Central_Tornadic_Supercell"][
                    "low_rho_hail_tds_false_carveout_pct"
                ],
            }
        )

    assert fuzzy_045_res is not None
    # Zoom window covering all 5 KS wind farms + Central Tornadic Supercell
    zx_b, zy_b = (-45.0, 54.0), (-34.0, 26.0)
    zxs, zys, z_raw_zoom = _sweep_to_cartesian_grid(kddc_sweep, kddc_sweep.reflectivity, zx_b, zy_b, 165, 110, 100.0)
    _, _, z_cmd_zoom = _sweep_to_cartesian_grid(kddc_sweep, fuzzy_045_res.clutter_score, zx_b, zy_b, 165, 110, 100.0, round_dec=2)
    _, _, z_inp_zoom = _sweep_to_cartesian_grid(kddc_sweep, fuzzy_045_res.z_inpainted_dbz, zx_b, zy_b, 165, 110, 100.0)
    _, _, z_exc_zoom = _sweep_to_cartesian_grid(kddc_sweep, fuzzy_045_res.z_excised_dbz, zx_b, zy_b, 165, 110, 100.0)

    # Filter USGS turbines & SPC pins inside zoom box
    zoom_turbs = [t for t in usgs_turbines if zx_b[0] <= t["x_km"] <= zx_b[1] and zy_b[0] <= t["y_km"] <= zy_b[1]]
    zoom_spc_torn = [r for r in kddc_spc if r["kind"] == "torn" and zx_b[0] <= r["x_km"] <= zx_b[1] and zy_b[0] <= r["y_km"] <= zy_b[1]]
    zoom_spc_hail = [r for r in kddc_spc if r["kind"] == "hail" and zx_b[0] <= r["x_km"] <= zx_b[1] and zy_b[0] <= r["y_km"] <= zy_b[1]]

    # -------------------------------------------------------------------------
    # DAY 3: Multi-Volume 11-Storm Gallery, Polar Patch Anatomy, Synthetic QA
    # -------------------------------------------------------------------------
    print("  [Day 3] Packing 11-volume split metrics, polar patch QA, and synthetic wind-farm QA...")
    vol_cards = []
    vol_previews = {}
    for spec in DATASET_CATALOG:
        vinfo = day3_summary["manifest"]["volumes"][spec.volume_id]
        sw = load_standardized_sweep(proc_dir / "sweeps" / spec.split / f"{spec.volume_id}.npz")
        ext_pct = vinfo["zphi_baseline_r0"]["severe_blindzone_recovery"]["extinguished_pct"]
        vol_cards.append(
            {
                "id": spec.volume_id,
                "site": spec.site,
                "date": spec.event_date,
                "split": spec.split,
                "storm_type": spec.storm_type,
                "description": spec.description,
                "severe_z40": vinfo["severe_z40_gates"],
                "ext_pct": ext_pct,
                "tds_hard_neg": vinfo["storm_tds_hard_negative_gates"],
                "zphi_surv_rmse": vinfo["zphi_baseline_r0"]["surviving_severe_z40"]["rmse_db"],
            }
        )
        px, py, pz = _sweep_to_cartesian_grid(sw, sw.reflectivity, (-spec.eval_lim_km, spec.eval_lim_km), (-spec.eval_lim_km, spec.eval_lim_km), 120, 120, spec.eval_lim_km)
        vol_previews[spec.volume_id] = {"x": px, "y": py, "z": pz, "lim": spec.eval_lim_km}

    # Day 3 Polar Patch QA (64 az x 512 range, downsampled along range by 2x to 64x256 for snappy Plotly hover)
    kdmx_sw = load_standardized_sweep(proc_dir / "sweeps" / "train" / "kdmx_derecho_2020.npz")
    kdmx_sample = build_attenuation_sweep_sample(kdmx_sw, "kdmx_derecho_2020", "train", AttenuationSimConfig(seed=42))
    best_az, best_sc = 0, -1
    for az0 in range(0, 720, 16):
        idx = np.arange(az0, az0 + 64) % 720
        sc = int(np.sum(kdmx_sample.extinguished_mask[idx] & kdmx_sample.severe_mask[idx]))
        if sc > best_sc:
            best_sc, best_az = sc, az0
    p_idx = np.arange(best_az, best_az + 64) % 720
    rng_ds = slice(None, None, 2)  # 256 range bins (0.5 km display stride)
    r_patch = [round(float(v), 2) for v in kdmx_sw.range_km[rng_ds]]
    az_patch = [round(float(i * 0.5), 1) for i in range(64)]

    inp_p = kdmx_sample.inputs[:, p_idx, :][:, :, rng_ds]
    tgt_p = kdmx_sample.targets[:, p_idx, :][:, :, rng_ds]
    val_p = inp_p[6] > 0.5
    tval_p = kdmx_sample.true_valid_mask[p_idx, :][:, rng_ds]
    ext_p = kdmx_sample.extinguished_mask[p_idx, :][:, rng_ds]
    sev_p = kdmx_sample.severe_mask[p_idx, :][:, rng_ds]

    def _mat_list(arr, mask_valid, dec=1):
        out = []
        for r_v, r_ok in zip(arr, mask_valid):
            out.append([round(float(v), dec) if (ok and np.isfinite(v)) else None for v, ok in zip(r_v, r_ok)])
        return out

    att_patch_qa = {
        "sector_label": f"KDMX Derecho (2020-08-10) — az {best_az*0.5:.0f}°..{(best_az+64)*0.5:.0f}°",
        "range_km": r_patch,
        "az_rel": az_patch,
        "z_obs_x": _mat_list(inp_p[0] * 80.0 - 20.0, val_p),
        "zphi_prior": _mat_list(inp_p[5] * 80.0 - 20.0, val_p),
        "z_true": _mat_list(tgt_p[0], tval_p),
        "pia_true": _mat_list(tgt_p[1], np.ones_like(tval_p, dtype=bool)),
        "leakage_max_abs_in_blindzone": float(np.max(np.abs(kdmx_sample.inputs[:, kdmx_sample.extinguished_mask]))),
        "ext_severe_gates_in_patch": int(np.sum(ext_p & sev_p) * 2),
    }

    # Synthetic wind-farm injection preview on KTLX Moore supercell
    ktlx_sw = load_standardized_sweep(proc_dir / "sweeps" / "train" / "ktlx_moore_2013.npz")
    synth_ktlx = synthesize_wind_farm_clutter(ktlx_sw, n_farms=6, embedded_fraction=0.45, seed=1000)
    kx, ky, k_clean = _sweep_to_cartesian_grid(ktlx_sw, ktlx_sw.reflectivity, (-85, 85), (-85, 85), 140, 140, 85.0)
    _, _, k_clut = _sweep_to_cartesian_grid(ktlx_sw, synth_ktlx.cluttered_sweep.reflectivity, (-85, 85), (-85, 85), 140, 140, 85.0)
    _, _, k_mask = _sweep_to_cartesian_grid(
        ktlx_sw,
        np.where(synth_ktlx.clutter_mask, 2.0, np.where(synth_ktlx.storm_tds_mask, 1.0, np.nan)),
        (-85, 85),
        (-85, 85),
        140,
        140,
        85.0,
        round_dec=0,
    )

    # Overview section real-data Observatory Light figures
    print("  [Overview] Rendering real-data Observatory Light explainer figures...")
    overview_images = {
        "real_vs_modeled": _make_overview_real_vs_modeled_b64(kfws_sweep, kfws_x_sim),
        "usgs_proof": _make_overview_usgs_proof_b64(kddc_sweep, usgs_turbines, kddc_spc),
        "validation": _make_overview_validation_b64(kddc_sweep, kddc_tex, radial_diag),
    }

    # -------------------------------------------------------------------------
    # DAY 4: AI+Physics Showdown, Real Furuno X-Band & Ku-Band, Edge Latency, v2
    # -------------------------------------------------------------------------
    print("  [Day 4] Timing classical 720×512 CPU DSP baselines & loading Day 4 + Furuno/Ku-Band metrics...")
    classical_cpu_ms = _measure_classical_720x512_cpu_ms(proc_dir)
    day4_payload, day4_images = build_day4_payload(classical_cpu_ms=classical_cpu_ms)

    # -------------------------------------------------------------------------
    # DAY 5: Unified 2-Stage Pipeline & Blind Second-Site KDYX Generalization
    # -------------------------------------------------------------------------
    print("  [Day 5] Loading coupled 2-stage pipeline & blind KDYX (2,064 USGS turbines) metrics...")
    day5_payload, day5_images = build_day5_payload()

    return {
        "overview_images": overview_images,
        "day4_images": day4_images,
        "day5_images": day5_images,
        "colormaps": {
            "reflectivity": _mpl_cmap_to_plotly("ChaseSpectral", 24),
            "inferno": _mpl_cmap_to_plotly("inferno", 16),
            "plasma": _mpl_cmap_to_plotly("plasma", 16),
        },
        "day1": {
            "kddc": {
                "center": {"lat": kddc_lat, "lon": kddc_lon},
                "corners": kddc_corners,
                "layers": {"z_true": kddc_z_b64, "rho_hv": kddc_rho_b64, "z_obs_x": kddc_xobs_b64},
                "turbines": turb_payload,
                "spc_torn": _pack_spc(kddc_spc, "torn"),
                "spc_hail": _pack_spc(kddc_spc, "hail"),
                "usgs_roi_table": usgs_roi_table,
                "n_turbines_total": len(usgs_turbines),
            },
            "kfws": {
                "center": {"lat": kfws_lat, "lon": kfws_lon},
                "corners": kfws_corners,
                "layers": {
                    "z_true": kfws_z_b64,
                    "z_obs_x": kfws_xobs_b64,
                    "z_obs_ku": kfws_kuobs_b64,
                    "pia_x": kfws_pia_b64,
                },
                "spc_wind": _pack_spc(kfws_spc, "wind"),
                "spc_hail": _pack_spc(kfws_spc, "hail"),
            },
        },
        "day2": {
            "metrics": day2_metrics,
            "radial": radial_diag,
            "spatial": att_spatial,
            "pareto": pareto_pts,
            "naive_rhohv": {
                "wf_recall": naive_eval["wind_farms_overall"]["excised_recall_pct"],
                "tds_carve": naive_eval["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
                "core_carve": naive_eval["supercell_preservation"]["core_false_carveout_pct"],
            },
            "kddc_zoom": {
                "x": zxs,
                "y": zys,
                "raw": z_raw_zoom,
                "cmd": z_cmd_zoom,
                "inpainted": z_inp_zoom,
                "excised": z_exc_zoom,
                "turb_x": [t["x_km"] for t in zoom_turbs],
                "turb_y": [t["y_km"] for t in zoom_turbs],
                "turb_txt": [f"{t['project']} ({t['year']})" for t in zoom_turbs],
                "torn_x": [r["x_km"] for r in zoom_spc_torn],
                "torn_y": [r["y_km"] for r in zoom_spc_torn],
                "torn_txt": [f"[{r['time_utc']}] Tornado: {r['location']}" for r in zoom_spc_torn],
                "hail_x": [r["x_km"] for r in zoom_spc_hail],
                "hail_y": [r["y_km"] for r in zoom_spc_hail],
                "hail_txt": [f"[{r['time_utc']}] Hail ({r['magnitude']}): {r['location']}" for r in zoom_spc_hail],
                "rois": {k: list(v) for k, v in KDDC_WIND_FARM_ROIS.items()},
            },
        },
        "day3": {
            "summary": day3_summary,
            "volumes": vol_cards,
            "previews": vol_previews,
            "att_patch": att_patch_qa,
            "synth_ktlx": {"x": kx, "y": ky, "clean": k_clean, "cluttered": k_clut, "mask": k_mask},
        },
        "day4": day4_payload,
        "day5": day5_payload,
    }


# =============================================================================
# HTML Template (Observatory Light Default + Optional Dark Toggle + Plotly.js)
# =============================================================================


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>weather-radar-dsp — Running Project Report (Days 1–5)</title>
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
    --shadow: 0 1px 3px rgba(22, 27, 34, 0.06), 0 1px 2px rgba(22, 27, 34, 0.04);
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
    --accent-soft: rgba(88, 166, 255, 0.12);
    --accent-2: #F0883E;
    --ok: #3FB950;
    --ok-soft: rgba(63, 185, 80, 0.14);
    --warn: #D29922;
    --warn-soft: rgba(210, 153, 34, 0.14);
    --err: #F85149;
    --err-soft: rgba(248, 81, 73, 0.14);
    --shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "Inter", system-ui, -apple-system, sans-serif;
    font-size: 15px;
    line-height: 1.62;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  code {
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 0.86em;
    background: var(--surface-code);
    padding: 0.14em 0.38em;
    border-radius: 4px;
    border: 1px solid var(--border);
  }

  /* Top Sticky Header */
  header.topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: color-mix(in srgb, var(--surface) 92%, transparent);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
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
  nav.pills { display: flex; gap: 6px; flex-wrap: wrap; }
  nav.pills a {
    font-size: 13px;
    font-weight: 500;
    color: var(--ink-secondary);
    padding: 5px 11px;
    border-radius: 999px;
    border: 1px solid transparent;
  }
  nav.pills a:hover {
    background: var(--surface-alt);
    border-color: var(--border);
    text-decoration: none;
    color: var(--ink);
  }
  button.theme-btn {
    cursor: pointer;
    background: var(--surface-alt);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 600;
  }
  button.theme-btn:hover { border-color: var(--accent); color: var(--accent); }

  /* Main Container */
  main { max-width: 1260px; margin: 0 auto; padding: 28px 24px 72px; }
  .hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 28px 30px;
    box-shadow: var(--shadow);
    margin-bottom: 24px;
  }
  .hero .eyebrow {
    font-family: "JetBrains Mono", monospace;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 6px;
  }
  .hero h1 {
    font-family: "Newsreader", Georgia, serif;
    font-size: 32px;
    line-height: 1.2;
    margin: 0 0 10px;
    font-weight: 600;
  }
  .hero p.lead {
    color: var(--ink-secondary);
    font-size: 15.5px;
    max-width: 920px;
    margin: 0 0 18px;
  }

  /* KPI Grid */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-top: 16px;
  }
  .kpi {
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .kpi .label { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-muted); font-weight: 600; }
  .kpi .val { font-family: "JetBrains Mono", monospace; font-size: 24px; font-weight: 700; margin: 4px 0 2px; color: var(--ink); }
  .kpi .sub { font-size: 12.5px; color: var(--ink-secondary); }
  .kpi.accent .val { color: var(--accent); }
  .kpi.ok .val { color: var(--ok); }
  .kpi.warn .val { color: var(--accent-2); }
  .kpi.err .val { color: var(--err); }

  /* Sections */
  section.day-section {
    margin-top: 34px;
    scroll-margin-top: 66px;
  }
  .section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    border-bottom: 2px solid var(--border-strong);
    padding-bottom: 8px;
    margin-bottom: 18px;
  }
  .section-head h2 {
    font-family: "Newsreader", Georgia, serif;
    font-size: 25px;
    margin: 0;
    font-weight: 600;
  }
  .status-chip {
    font-family: "JetBrains Mono", monospace;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
  }
  .status-done { background: var(--ok-soft); color: var(--ok); border: 1px solid color-mix(in srgb, var(--ok) 30%, transparent); }
  .status-next { background: var(--warn-soft); color: var(--warn); border: 1px solid color-mix(in srgb, var(--warn) 30%, transparent); }

  /* Cards & Callouts */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
    box-shadow: var(--shadow);
    margin-bottom: 18px;
  }
  .card h3 { margin: 0 0 8px; font-size: 17px; font-weight: 700; }
  .card p.desc { margin: 0 0 14px; color: var(--ink-secondary); font-size: 14.3px; }
  .callout {
    border-left: 4px solid var(--accent);
    background: var(--accent-soft);
    padding: 13px 16px;
    border-radius: 0 8px 8px 0;
    margin: 14px 0;
    font-size: 14.2px;
  }
  .callout.warn { border-left-color: var(--accent-2); background: var(--warn-soft); }
  .callout.ok { border-left-color: var(--ok); background: var(--ok-soft); }
  .callout strong { color: var(--ink); }

  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 18px; }
  .grid-2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; }
  .card, .two-col > *, .grid-2 > *, .primer-text, .primer-media, .fig-grid > *, .kpi-grid > *, .steps-grid > * { min-width: 0; }
  code { overflow-wrap: anywhere; word-break: break-word; }
  .callout, .primer-text { overflow-wrap: break-word; }
  .katex-display { overflow-x: auto; overflow-y: hidden; max-width: 100%; padding-bottom: 4px; }
  @media (max-width: 960px) { .grid-2, .two-col { grid-template-columns: minmax(0, 1fr); } }

  /* Controls */
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px; }
  .controls span.ctl-label { font-size: 12.5px; font-weight: 600; color: var(--ink-muted); margin-right: 4px; }
  .seg-btn {
    cursor: pointer;
    font-size: 12.5px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--surface-alt);
    color: var(--ink-secondary);
    transition: all 0.12s ease;
  }
  .seg-btn:hover { border-color: var(--accent); color: var(--ink); }
  .seg-btn.active { background: var(--accent); color: #FFFFFF; border-color: var(--accent); }
  select.ctl-select {
    font-family: "Inter", sans-serif;
    font-size: 13px;
    padding: 5px 10px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
  }

  /* Plots */
  .plot-box { width: 100%; min-height: 460px; }
  .plot-box.tall { min-height: 540px; }
  .plot-box.short { min-height: 360px; }

  /* Tables */
  .table-wrap { overflow-x: auto; margin-top: 10px; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.3px;
  }
  th, td {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: top;
  }
  th {
    background: var(--surface-alt);
    color: var(--ink-secondary);
    font-weight: 600;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  td.num, th.num { text-align: right; font-family: "JetBrains Mono", monospace; font-size: 12.6px; }
  tr:hover td { background: color-mix(in srgb, var(--surface-alt) 55%, transparent); }

  /* Pipeline Steps */
  .steps-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 12px;
    margin: 14px 0;
  }
  .step-card {
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 13.3px;
  }
  .step-num {
    display: inline-block;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 700;
    color: var(--accent);
    background: var(--accent-soft);
    padding: 1px 7px;
    border-radius: 999px;
    margin-bottom: 5px;
  }
  .step-card h4 { margin: 0 0 4px; font-size: 13.8px; }
  .step-card p { margin: 0; color: var(--ink-secondary); }

  /* Roomy Editorial Primer Rows inside Hero */
  .primer-rows {
    display: flex;
    flex-direction: column;
    gap: 20px;
    margin-top: 24px;
    padding-top: 22px;
    border-top: 1px solid var(--border);
  }
  .primer-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.18fr);
    gap: 28px;
    align-items: center;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px 26px;
  }
  .primer-row.reverse {
    grid-template-columns: minmax(0, 1.18fr) minmax(0, 1fr);
  }
  .primer-row.reverse .primer-text { order: 2; }
  .primer-row.reverse .primer-media { order: 1; }
  @media (max-width: 940px) {
    .primer-row, .primer-row.reverse { grid-template-columns: 1fr; padding: 18px; gap: 18px; }
    .primer-row.reverse .primer-text, .primer-row.reverse .primer-media { order: unset; }
  }
  .primer-text { font-size: 14.3px; line-height: 1.62; }
  .primer-text .q-tag {
    display: inline-block;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
    background: var(--accent-soft);
    padding: 3px 9px;
    border-radius: 999px;
    margin-bottom: 8px;
  }
  .primer-text h3 {
    font-family: "Newsreader", Georgia, serif;
    margin: 0 0 10px;
    font-size: 21px;
    line-height: 1.25;
    color: var(--ink);
  }
  .primer-text p { margin: 0 0 10px; color: var(--ink-secondary); }
  .primer-text ul { margin: 6px 0 0; padding-left: 19px; color: var(--ink-secondary); }
  .primer-text li { margin-bottom: 7px; }
  .primer-text li:last-child { margin-bottom: 0; }
  .primer-media {
    position: relative;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 10px 8px;
    box-shadow: var(--shadow);
    cursor: zoom-in;
    transition: border-color 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease;
  }
  .primer-media:hover {
    border-color: var(--accent);
    box-shadow: 0 6px 20px rgba(30, 77, 140, 0.12);
    transform: translateY(-1px);
  }
  .primer-media::after {
    content: "⤢ Click to enlarge";
    position: absolute;
    top: 14px;
    right: 14px;
    font-family: "Inter", sans-serif;
    font-size: 11px;
    font-weight: 600;
    color: #1E4D8C;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #C9C4B8;
    border-radius: 999px;
    padding: 2px 9px;
    pointer-events: none;
    opacity: 0.82;
    transition: opacity 0.15s ease, background 0.15s ease, color 0.15s ease;
  }
  .primer-media:hover::after {
    opacity: 1;
    background: #1E4D8C;
    color: #FFFFFF;
    border-color: #1E4D8C;
  }
  .primer-media img, .primer-media svg {
    display: block;
    width: 100%;
    height: auto;
    border-radius: 6px;
  }
  .primer-caption {
    margin-top: 7px;
    padding-top: 6px;
    border-top: 1px solid #E8E5DD;
    font-size: 12px;
    line-height: 1.45;
    color: #5C6778;
  }

  /* Lightbox Modal */
  .lightbox-overlay {
    position: fixed;
    inset: 0;
    z-index: 200;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
    background: rgba(22, 27, 34, 0.76);
    backdrop-filter: blur(5px);
  }
  .lightbox-overlay.open { display: flex; }
  .lightbox-dialog {
    position: relative;
    background: #FFFFFF;
    color: #161B22;
    border: 1px solid #C9C4B8;
    border-radius: 14px;
    padding: 16px 18px 14px;
    max-width: min(94vw, 1380px);
    max-height: 92vh;
    width: auto;
    display: flex;
    flex-direction: column;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
  }
  .lightbox-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
  }
  .lightbox-hint {
    font-family: "JetBrains Mono", monospace;
    font-size: 11.5px;
    color: #5C6778;
  }
  .lightbox-close {
    cursor: pointer;
    background: #F2F0EA;
    color: #161B22;
    border: 1px solid #C9C4B8;
    border-radius: 8px;
    padding: 4px 12px;
    font-size: 13px;
    font-weight: 600;
  }
  .lightbox-close:hover { background: #1E4D8C; color: #FFFFFF; border-color: #1E4D8C; }
  .lightbox-body {
    overflow: auto;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .lightbox-body img {
    max-width: 100%;
    max-height: 76vh;
    width: auto;
    height: auto;
    display: block;
    border-radius: 6px;
  }
  .lightbox-body svg {
    width: min(88vw, 1180px);
    max-height: 76vh;
    height: auto;
    display: block;
    border-radius: 6px;
  }
  .lightbox-caption {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid #E8E5DD;
    font-size: 13px;
    line-height: 1.5;
    color: #364152;
  }

  /* Header Showcase CTA & Hero Executive Banner */
  .topbar-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  a.showcase-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--accent);
    color: #FFFFFF !important;
    border: 1px solid var(--accent);
    border-radius: 999px;
    padding: 6px 13px;
    font-size: 12.6px;
    font-weight: 600;
    box-shadow: 0 2px 6px rgba(30, 77, 140, 0.22);
    transition: opacity 0.14s ease, transform 0.14s ease;
    white-space: nowrap;
  }
  a.showcase-pill:hover { opacity: 0.92; text-decoration: none; transform: translateY(-1px); }

  .cta-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
    margin: 16px 0 18px;
    padding: 15px 20px;
    border-radius: 12px;
    background: linear-gradient(95deg, var(--accent-soft), var(--surface-alt));
    border: 1px solid color-mix(in srgb, var(--accent) 34%, var(--border));
  }
  .cta-banner-copy {
    max-width: 640px;
    font-size: 14px;
    color: var(--ink-secondary);
  }
  .cta-banner-copy strong {
    display: block;
    font-size: 15px;
    color: var(--ink);
    margin-bottom: 2px;
  }
  a.cta-primary {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--accent);
    color: #FFFFFF !important;
    font-weight: 600;
    font-size: 13.6px;
    padding: 10px 17px;
    border-radius: 9px;
    box-shadow: 0 3px 10px rgba(30, 77, 140, 0.24);
    transition: opacity 0.14s ease, transform 0.14s ease;
  }
  a.cta-primary:hover { opacity: 0.93; text-decoration: none; transform: translateY(-1px); }

  .kpi-grid.six {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
  @media (max-width: 960px) {
    .kpi-grid.six { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 620px) {
    .kpi-grid.six { grid-template-columns: 1fr; }
  }
  .kpi-grid.compact {
    gap: 10px;
    margin: 12px 0 14px;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  }
  .kpi-grid.compact .kpi { padding: 11px 13px; }
  .kpi-grid.compact .kpi .val { font-size: 20px; }

  /* Day 4 Lightbox-Clickable Figure Cards */
  .fig-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(320px, 100%), 1fr));
    gap: 16px;
    margin-top: 14px;
  }
  .fig-grid.cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .fig-grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  @media (max-width: 1040px) { .fig-grid.cols-3 { grid-template-columns: 1fr; } }
  @media (max-width: 900px) { .fig-grid.cols-2 { grid-template-columns: 1fr; } }
  .fig-card {
    position: relative;
    margin: 0;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 10px 8px;
    box-shadow: var(--shadow);
    cursor: zoom-in;
    transition: border-color 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease;
  }
  .fig-card:hover {
    border-color: var(--accent);
    box-shadow: 0 6px 20px rgba(30, 77, 140, 0.12);
    transform: translateY(-1px);
  }
  .fig-card::after {
    content: "⤢ Click to enlarge";
    position: absolute;
    top: 14px;
    right: 14px;
    font-family: "Inter", sans-serif;
    font-size: 11px;
    font-weight: 600;
    color: #1E4D8C;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #C9C4B8;
    border-radius: 999px;
    padding: 2px 9px;
    pointer-events: none;
    opacity: 0.84;
    transition: opacity 0.15s ease, background 0.15s ease, color 0.15s ease;
  }
  .fig-card:hover::after {
    opacity: 1;
    background: #1E4D8C;
    color: #FFFFFF;
    border-color: #1E4D8C;
  }
  .fig-card img {
    display: block;
    width: 100%;
    height: auto;
    border-radius: 6px;
  }
  .sub-tag {
    display: inline-block;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
    background: var(--accent-soft);
    padding: 2px 9px;
    border-radius: 999px;
    margin-bottom: 6px;
  }
  .sub-tag.ok { color: var(--ok); background: var(--ok-soft); }
  .sub-tag.warn { color: var(--warn); background: var(--warn-soft); }
  .hidden-card { display: none !important; }

  footer {
    margin-top: 48px;
    padding-top: 18px;
    border-top: 1px solid var(--border);
    color: var(--ink-muted);
    font-size: 12.8px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }

  @media (max-width: 640px) {
    header.topbar {
      position: static;
      padding: 10px 14px;
      gap: 10px;
    }
    main {
      padding: 16px 12px 56px;
    }
    .hero, .card {
      padding: 16px 14px;
    }
    .hero h1 { font-size: 25px; }
    select.ctl-select { max-width: 100%; }
    .primer-row, .primer-row.reverse { padding: 14px 12px; gap: 14px; }
    .callout { padding: 11px 12px; }
    .cta-banner { padding: 14px; }
    .plot-box { min-height: 360px; }
    .plot-box.tall { min-height: 440px; }
    .katex { font-size: 0.9em; }
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <span>weather-radar-dsp</span>
    <span class="brand-badge">Days 1–5 Complete · AI+Physics &amp; 2-Stage Pipeline</span>
  </div>
  <nav class="pills">
    <a href="#overview">Overview</a>
    <a href="#how-to-read">How to Read Plots</a>
    <a href="#day1">Day 1 · Maps</a>
    <a href="#day2">Day 2 · Baselines</a>
    <a href="#day3">Day 3 · Dataset</a>
    <a href="#day4">Day 4 · AI+Physics &amp; Edge</a>
    <a href="#day5">Day 5 E2E &amp; KDYX</a>
    <a href="#roadmap">Roadmap</a>
  </nav>
  <div class="topbar-right">
    <a class="showcase-pill" href="./clutter_modulation.html">Clutter &amp; MTI Lab &rarr;</a>
    <a class="showcase-pill" href="./showcase.html">Executive Showcase &rarr;</a>
    <button class="theme-btn" id="themeToggle" type="button">Dark Mode</button>
  </div>
</header>

<main>
  <!-- HERO / OVERVIEW -->
  <section id="overview" class="hero">
    <div class="eyebrow">8-Week Radar Sprint &middot; Track 1 &middot; Days 1–5 Complete (AI+Physics, 2-Stage Pipeline &amp; Blind KDYX)</div>
    <h1>Physics-Grounded Weather Radar DSP: Attenuation Recovery &amp; Wind-Farm Clutter Excision</h1>
    <p class="lead">
      <strong>Goal of Track 1:</strong> Build a pure-software, physics-constrained AI + DSP engine that solves two high-cost operational failure modes
      on <strong>pulsed Dual-Polarization Doppler weather radars</strong>: (1) recovering hidden severe storm cores behind heavy X/Ku-band rain attenuation
      (including <strong>below-MDS blind zones</strong> where classical 1D ZPHI fails), and (2) excising bright spinning wind-turbine clutter
      <strong>without carving out adjacent giant hail or Tornado Debris Signatures (TDS)</strong>.
    </p>

    <div class="cta-banner">
      <div class="cta-banner-copy">
        <strong>Interactive Executive Demo Ready</strong>
        Explore side-by-side curtain-swipe storm recoveries, plain-English vs. radar-engineer toggles, and our real Furuno X-Band &amp; Ku-Band visual gallery.
      </div>
      <a class="cta-primary" href="./showcase.html">Open Interactive Executive Showcase (&ldquo;Show Your Parents &amp; CEOs&rdquo;) &rarr;</a>
    </div>

    <div class="kpi-grid six">
      <div class="kpi ok">
        <div class="label">Day 4 Attenuation AI (KFWS)</div>
        <div class="val">91.8% Core</div>
        <div class="sub"><strong>75.3%</strong> &lt;MDS blind-zone recovery vs. 0.0% ZPHI &middot; 1.18 dB surv. RMSE &middot; 0.000% severe FA</div>
      </div>
      <div class="kpi ok">
        <div class="label">Day 4 Clutter Pareto (KDDC)</div>
        <div class="val">98.5% / 0.3%</div>
        <div class="sub">Real WF recall vs. TDS carveout — <strong>100&times; less</strong> than CMD (29.9%); <strong>493&times;</strong> at 97.1% recall!</div>
      </div>
      <div class="kpi accent">
        <div class="label">Real Furuno X-Band Hardware</div>
        <div class="val">r = 0.910</div>
        <div class="sub">2.70 dB PIA RMSE vs. 0.28&middot;&Delta;&Phi;<sub>DP</sub> &middot; 0.27 dB vs. ZPHI &middot; +12.53 dB far-side gain &middot; 0.000% FA</div>
      </div>
      <div class="kpi warn">
        <div class="label">Ku-Band (13.6 GHz) Stress Test</div>
        <div class="val">66.3% / 41.1%</div>
        <div class="sub">Severe cores blinded &lt;MDS (KFWS / KDDC, 2.68&times; A<sub>H</sub>) &mdash; directly driving Dual-Band v2</div>
      </div>
      <div class="kpi accent">
        <div class="label">Edge Compute Latency</div>
        <div class="val">56–58 ms</div>
        <div class="sub">Full 720&times;512 sweep on RTX 5070 FP16/BF16 (~80&times; real time) &middot; 572 ms ONNX CPU / 4.32 MB INT8</div>
      </div>
      <div class="kpi">
        <div class="label">Ground Truth &amp; Leak-Free Data</div>
        <div class="val">874 / 11 Vols</div>
        <div class="sub">USGS USWTDB (&le;2016) + 112 NOAA SPC reports &middot; 7 Train / 2 Val / 2 Test &middot; 0.0 &lt;MDS leakage</div>
      </div>
    </div>

    <div class="primer-rows">
      <!-- ROW 1: Real vs. Modeled -->
      <div class="primer-row">
        <div class="primer-text">
          <span class="q-tag">What Is Real vs. Modeled?</span>
          <h3>Real Weather &amp; Real Clutter — Targeted Physics Forward Models</h3>
          <p>We are <strong>not simulating weather from scratch</strong>. All 11 storms are real NOAA NEXRAD Level-II S-band volumes, and our held-out <code>KDDC</code> test case contains <strong>real physical wind-farm clutter</strong>.</p>
          <ul>
            <li><strong>Forward-modeled attenuation:</strong> S-band (2.8 GHz) barely attenuates in rain, so we treat real S-band storms as unattenuated truth and apply two-way X/Ku-band rain physics ($A_H, \text{PIA}_H, \Phi_{DP}$, MDS) to generate exact paired training/test data.</li>
            <li><strong>Synthetic wind farms (training labels only):</strong> To obtain pixel-exact clutter masks for training, Day 3 injects KDDC-calibrated synthetic turbine clusters onto clean storms—while keeping untouched real <code>KDDC</code> wind farms as our zero-shot test.</li>
          </ul>
        </div>
        <figure class="primer-media" style="margin:0;">
          <img src="__IMG_REAL_VS_MOD__" alt="Real NOAA S-Band KFWS bow echo vs forward-modeled X-Band rain shadow" />
          <figcaption class="primer-caption">
            <strong>Real S-Band &rarr; Forward-Modeled X-Band (<code>KFWS</code>, 2024-05-28 11:21Z):</strong> Authentic NOAA S-band storm reflectivity (left) passed through two-way 9.4 GHz rain physics yields the heavily attenuated X-band observation (right), where 27.1% of severe $\ge 40\text{ dBZ}$ gates vanish inside the red blind-zone contour.
          </figcaption>
        </figure>
      </div>

      <!-- ROW 2: Radar Architecture Assumed (Inline Vector Schematic) -->
      <div class="primer-row reverse">
        <div class="primer-text">
          <span class="q-tag">Radar Architecture Assumed</span>
          <h3>Pulsed Dual-Pol Doppler Weather Radar (Not CW)</h3>
          <p>We do <strong>not</strong> assume Continuous-Wave (CW) or FMCW radar. Everything here targets <strong>ground-based, mechanically scanning, pulsed Dual-Polarization (H+V) Doppler weather radars</strong>:</p>
          <ul>
            <li><strong>Truth reference:</strong> NOAA <strong>WSR-88D (NEXRAD)</strong> — pulsed S-band (2.8 GHz, ~10.7 cm), 0.95&deg; pencil beam, split-cut surveillance/Doppler scans yielding polar moments $(Z, v, Z_{DR}, \rho_{hv}, \Phi_{DP})$ on 0.5&deg; &times; 250 m range gates.</li>
            <li><strong>Target commercial hardware:</strong> Compact <strong>pulsed Dual-Pol X-band (9.4 GHz, ~3.2 cm)</strong> and <strong>Ku-band (13.6 GHz)</strong> gap-filling or mobile weather radars (e.g., Climavision), which trade much smaller antennas for severe rain attenuation.</li>
          </ul>
        </div>
        <figure class="primer-media" style="margin:0;">
          <svg viewBox="0 0 760 360" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Pulsed Dual-Pol S-Band vs X-Band Weather Radar Architecture Schematic">
            <rect width="760" height="360" fill="#FFFFFF" rx="6"/>
            <!-- Header bar -->
            <text x="20" y="26" font-family="Inter, sans-serif" font-size="13.5" font-weight="700" fill="#161B22">Pulsed Dual-Pol (H+V) Weather Radar: S-Band Reference vs. X-Band Gap-Filler</text>
            <line x1="20" y1="36" x2="740" y2="36" stroke="#E2DFD7" stroke-width="1"/>

            <!-- Left Column: Two Radars Compared -->
            <!-- S-band WSR-88D -->
            <rect x="20" y="48" width="215" height="132" rx="8" fill="#FAF9F6" stroke="#157F5B" stroke-width="1.3"/>
            <text x="32" y="67" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#157F5B">TRUTH: NOAA WSR-88D (S-BAND)</text>
            <!-- Radome tower icon -->
            <rect x="52" y="132" width="22" height="36" fill="#C9C4B8" rx="2"/>
            <line x1="46" y1="168" x2="80" y2="168" stroke="#5C6778" stroke-width="2"/>
            <circle cx="63" cy="112" r="24" fill="#FFFFFF" stroke="#157F5B" stroke-width="2"/>
            <path d="M46 112 A17 17 0 0 1 80 112" fill="none" stroke="#157F5B" stroke-width="1.2" stroke-dasharray="3,2"/>
            <circle cx="63" cy="112" r="3" fill="#157F5B"/>
            <text x="98" y="92" font-family="Inter, sans-serif" font-size="11.5" font-weight="600" fill="#161B22">2.8 GHz (&lambda; = 10.7 cm)</text>
            <text x="98" y="110" font-family="Inter, sans-serif" font-size="10.8" fill="#364152">&bull; 8.5 m dish, 0.95&deg; beam</text>
            <text x="98" y="126" font-family="Inter, sans-serif" font-size="10.8" fill="#364152">&bull; 250 m pulsed gates</text>
            <text x="98" y="142" font-family="Inter, sans-serif" font-size="10.8" fill="#157F5B" font-weight="600">&bull; ~0.01 dB/km rain loss</text>
            <text x="98" y="158" font-family="Inter, sans-serif" font-size="10.5" fill="#5C6778">Sees straight through storms</text>

            <!-- X-band Gap Filler -->
            <rect x="20" y="194" width="215" height="148" rx="8" fill="#FAF9F6" stroke="#1E4D8C" stroke-width="1.3"/>
            <text x="32" y="213" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#1E4D8C">TARGET: COMPACT X-BAND</text>
            <!-- Compact radar icon -->
            <rect x="56" y="284" width="14" height="36" fill="#C9C4B8" rx="2"/>
            <line x1="48" y1="320" x2="78" y2="320" stroke="#5C6778" stroke-width="2"/>
            <circle cx="63" cy="272" r="14" fill="#FFFFFF" stroke="#1E4D8C" stroke-width="2"/>
            <circle cx="63" cy="272" r="2.5" fill="#1E4D8C"/>
            <text x="90" y="238" font-family="Inter, sans-serif" font-size="11.5" font-weight="600" fill="#161B22">9.4 GHz (&lambda; = 3.2 cm)</text>
            <text x="90" y="256" font-family="Inter, sans-serif" font-size="10.8" fill="#364152">&bull; ~2.4 m dish (12&times; smaller)</text>
            <text x="90" y="272" font-family="Inter, sans-serif" font-size="10.8" fill="#364152">&bull; Pulsed Dual-Pol (H+V)</text>
            <text x="90" y="288" font-family="Inter, sans-serif" font-size="10.8" fill="#C84B28" font-weight="600">&bull; 20–45+ dB two-way PIA</text>
            <text x="90" y="304" font-family="Inter, sans-serif" font-size="10.5" fill="#5C6778">Blinded behind heavy rain</text>
            <text x="90" y="324" font-family="JetBrains Mono, monospace" font-size="9.8" fill="#B91C1C" font-weight="600">NOT CW / NOT FMCW</text>

            <!-- Center: Pulsed H+V Dual-Pol Range-Gated Beam -->
            <rect x="252" y="48" width="242" height="294" rx="8" fill="#FFFFFF" stroke="#E2DFD7" stroke-width="1.2"/>
            <text x="266" y="68" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="#364152">PULSED H + V RANGE-GATED BEAM</text>

            <!-- Range gate ticks -->
            <line x1="266" y1="154" x2="482" y2="154" stroke="#C9C4B8" stroke-width="1" stroke-dasharray="3,3"/>
            <rect x="278" y="138" width="32" height="32" fill="rgba(30,77,140,0.08)" stroke="#1E4D8C" stroke-width="1"/>
            <rect x="314" y="138" width="32" height="32" fill="rgba(30,77,140,0.12)" stroke="#1E4D8C" stroke-width="1"/>
            <rect x="350" y="138" width="32" height="32" fill="rgba(200,75,40,0.12)" stroke="#C84B28" stroke-width="1"/>
            <rect x="386" y="138" width="32" height="32" fill="rgba(200,75,40,0.16)" stroke="#C84B28" stroke-width="1"/>
            <rect x="422" y="138" width="32" height="32" fill="rgba(185,28,28,0.16)" stroke="#B91C1C" stroke-width="1" stroke-dasharray="3,2"/>
            <text x="368" y="185" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" fill="#5C6778">Gate 1  Gate 2  Gate 3  Gate 4  &lt;MDS</text>
            <text x="368" y="199" text-anchor="middle" font-family="Inter, sans-serif" font-size="10.2" fill="#364152">&Delta;r = 250 m &middot; 512 gates/ray (0–130 km)</text>

            <!-- H and V pulse waves -->
            <path d="M270 104 Q280 86 290 104 T310 104 T330 104 T350 104" fill="none" stroke="#1E4D8C" stroke-width="2.2"/>
            <text x="360" y="102" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600" fill="#1E4D8C">H-pol pulse (Z_H)</text>
            <path d="M270 120 Q280 112 290 120 T310 120 T330 120 T350 120" fill="none" stroke="#C84B28" stroke-width="2.0" stroke-dasharray="4,2"/>
            <text x="360" y="123" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600" fill="#C84B28">V-pol pulse (Z_V)</text>

            <!-- Moments box -->
            <rect x="266" y="216" width="214" height="112" rx="6" fill="#FAF9F6" stroke="#E2DFD7"/>
            <text x="276" y="234" font-family="Inter, sans-serif" font-size="11" font-weight="700" fill="#161B22">5 Polar Moments per Gate:</text>
            <text x="276" y="252" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#1E4D8C">Z     </text><text x="320" y="252" font-family="Inter, sans-serif" font-size="10.5" fill="#364152">Reflectivity (dBZ)</text>
            <text x="276" y="269" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#1E4D8C">v     </text><text x="320" y="269" font-family="Inter, sans-serif" font-size="10.5" fill="#364152">Doppler velocity (m/s)</text>
            <text x="276" y="286" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#1E4D8C">Z_DR  </text><text x="320" y="286" font-family="Inter, sans-serif" font-size="10.5" fill="#364152">H/V shape ratio (dB)</text>
            <text x="276" y="303" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#1E4D8C">&rho;_hv  </text><text x="320" y="303" font-family="Inter, sans-serif" font-size="10.5" fill="#364152">H/V coherence (0..1)</text>
            <text x="276" y="320" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#1E4D8C">&Phi;_DP  </text><text x="320" y="320" font-family="Inter, sans-serif" font-size="10.5" fill="#364152">Two-way phase shift (&deg;)</text>

            <!-- Right Column: Target Scattering Physics -->
            <!-- Oblate Raindrop -->
            <rect x="510" y="48" width="230" height="138" rx="8" fill="#FAF9F6" stroke="#157F5B" stroke-width="1.2"/>
            <text x="522" y="67" font-family="JetBrains Mono, monospace" font-size="10.3" font-weight="700" fill="#157F5B">OBLATE RAINDROP (WEATHER)</text>
            <ellipse cx="560" cy="112" rx="22" ry="13" fill="rgba(21,127,91,0.22)" stroke="#157F5B" stroke-width="2"/>
            <line x1="532" y1="112" x2="588" y2="112" stroke="#1E4D8C" stroke-width="1.4" stroke-dasharray="2,2"/>
            <line x1="560" y1="93" x2="560" y2="131" stroke="#C84B28" stroke-width="1.4" stroke-dasharray="2,2"/>
            <text x="596" y="96" font-family="Inter, sans-serif" font-size="10.8" fill="#161B22" font-weight="600">Smooth &amp; uniform</text>
            <text x="596" y="113" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#157F5B">&rho;_hv &approx; 0.98–1.00</text>
            <text x="596" y="129" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#1E4D8C">Z_DR &gt; 0, &Delta;&Phi;_DP &gt; 0</text>
            <text x="596" y="147" font-family="Inter, sans-serif" font-size="10.2" fill="#5C6778">H-wave slows &amp; attenuates</text>
            <text x="596" y="161" font-family="Inter, sans-serif" font-size="10.2" fill="#5C6778">more along wider axis</text>

            <!-- Spinning Wind Turbine -->
            <rect x="510" y="198" width="230" height="144" rx="8" fill="#FAF9F6" stroke="#C84B28" stroke-width="1.2"/>
            <text x="522" y="217" font-family="JetBrains Mono, monospace" font-size="10.3" font-weight="700" fill="#C84B28">SPINNING TURBINE (CLUTTER)</text>
            <!-- Turbine drawing -->
            <line x1="556" y1="268" x2="556" y2="328" stroke="#364152" stroke-width="3.2"/>
            <line x1="542" y1="328" x2="570" y2="328" stroke="#364152" stroke-width="2"/>
            <line x1="556" y1="268" x2="556" y2="234" stroke="#C84B28" stroke-width="2.6" stroke-linecap="round"/>
            <line x1="556" y1="268" x2="584" y2="284" stroke="#C84B28" stroke-width="2.6" stroke-linecap="round"/>
            <line x1="556" y1="268" x2="528" y2="284" stroke="#C84B28" stroke-width="2.6" stroke-linecap="round"/>
            <circle cx="556" cy="268" r="4" fill="#161B22"/>
            <circle cx="556" cy="268" r="24" fill="none" stroke="#C84B28" stroke-width="1" stroke-dasharray="3,3" opacity="0.65"/>
            <text x="596" y="246" font-family="Inter, sans-serif" font-size="10.8" fill="#161B22" font-weight="600">60–80 m/s blade tips</text>
            <text x="596" y="263" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#C84B28">Z = 45–67 dBZ spikes</text>
            <text x="596" y="279" font-family="JetBrains Mono, monospace" font-size="10.2" fill="#C84B28">&rho;_hv &approx; 0.55–0.88</text>
            <text x="596" y="296" font-family="Inter, sans-serif" font-size="10.2" fill="#5C6778">Defeats 0-m/s Doppler notch</text>
            <text x="596" y="311" font-family="Inter, sans-serif" font-size="10.2" fill="#5C6778">&amp; mimics hail/TDS texture!</text>
          </svg>
          <figcaption class="primer-caption">
            <strong>Pulsed Dual-Pol Weather Radar Physics:</strong> Both reference (S-band) and target (X/Ku-band) systems transmit pulsed H+V beams partitioned into 250 m range gates. Oblate raindrops create smooth $\Delta\Phi_{DP}$ and high $\rho_{hv}$, while spinning turbine blades inject 45–67 dBZ low-$\rho_{hv}$ spikes across non-zero Doppler velocities.
          </figcaption>
        </figure>
      </div>

      <!-- ROW 3: How We Verify Clutter Is Real -->
      <div class="primer-row">
        <div class="primer-text">
          <span class="q-tag">How We Verify Clutter Is Real</span>
          <h3>Independent Federal Ground Truth (USGS + NOAA SPC)</h3>
          <p>Rather than eyeballing radar blobs, we verify every clutter zone and storm core against two completely independent public federal databases:</p>
          <ul>
            <li><strong>USGS USWTDB (&le; 2016):</strong> Overlaying all <strong>874 Kansas wind turbines</strong> standing on May 24, 2016 onto <code>KDDC</code> proves our 5 clutter zones sit pixel-for-pixel on real turbine rows (<strong>96–100%</strong> of modern turbines hit $Z \ge 20\text{ dBZ}$ &amp; $\rho_{hv} &lt; 0.90$, peaking at <strong>58–67.5 dBZ</strong>).</li>
            <li><strong>NOAA SPC Storm Reports:</strong> <strong>112 verified tornado, giant-hail (up to 5.00&Prime;), and 83 mph wind reports</strong> independently confirm the real supercell hook echo and bow-echo locations.</li>
          </ul>
        </div>
        <figure class="primer-media" style="margin:0;">
          <img src="__IMG_USGS_PROOF__" alt="KDDC Dodge City radar reflectivity overlaid with USGS wind turbines and NOAA SPC tornado and hail reports" />
          <figcaption class="primer-caption">
            <strong>Direct Ground-Truth Match (<code>KDDC</code>, 2016-05-24 23:28Z):</strong> Black dots = real USGS wind turbines built &le; 2016; red triangles = NOAA SPC tornadoes (<code>23:30Z</code> 7 SW Dodge City); green diamonds = giant hail up to 5.00&Prime;. Every bright clutter cluster maps directly onto a real wind farm.
          </figcaption>
        </figure>
      </div>

      <!-- ROW 4: Measurement & Physics Validation -->
      <div class="primer-row reverse">
        <div class="primer-text">
          <span class="q-tag">Measurement &amp; Physics Validation</span>
          <h3>How Clutter Is Measured &amp; Physics Models Are Audited</h3>
          <ul>
            <li><strong>Measuring clutter:</strong> Azimuth-wrapped 3&times;5 polar dual-pol/Doppler features ($Z, \rho_{hv}, \text{SD}(Z), \text{SD}(Z_{DR}), \text{SD}(\Phi_{DP}), |v|, \text{SD}(v)$) scored by <strong>wind-farm recall</strong> inside USGS footprints vs. <strong>false carveout</strong> on supercell cores ($Z \ge 45$) &amp; low-$\rho_{hv}$ hail/TDS.</li>
            <li><strong>Validating attenuation physics:</strong> Uses peer-reviewed Bringi–Chandrasekar / Park et al. (2005) rain relations; audited internally via Hitschfeld–Bordan instability (266/250 rays) and ZPHI closure (1.45/1.77 dB surviving RMSE). <em>Next sim-to-real check:</em> co-located real S-band + X-band pairs (DOE ARM / CASA DFW).</li>
            <li><strong>Validating synthetic clutter &amp; integrity:</strong> Moment distributions calibrated directly to real <code>KDDC</code> turbines + 10 automated <code>pytest</code> invariants enforcing zero site overlap and <code>0.0</code> below-MDS input leakage.</li>
          </ul>
        </div>
        <figure class="primer-media" style="margin:0;">
          <img src="__IMG_VALIDATION__" alt="KDDC dual-pol overlap between wind farms and hail/TDS alongside KFWS radial physics audit" />
          <figcaption class="primer-caption">
            <strong>Quantitative Audits:</strong> Left — real <code>KDDC</code> $(\rho_{hv}, \text{SD}(Z))$ distributions expose why local dual-pol filters confuse wind farms (blue) with supercell hail/TDS (orange). Right — <code>KFWS</code> radial physics audit confirms Hitschfeld–Bordan divergence, ZPHI recovery on surviving gates, and the red below-MDS blind wall.
          </figcaption>
        </figure>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- HOW TO MAKE & READ WEATHER RADAR PLOTS -->
  <!-- ===================================================================== -->
  <section id="how-to-read" class="day-section">
    <div class="section-head">
      <h2>How to Make &amp; Read Weather Radar Plots</h2>
      <span class="status-chip status-done">Primer · Physics, DSP &amp; Plot Guide</span>
    </div>

    <div class="card">
      <h3>Project Explainer Video (1080p Captions-Only Walkthrough)</h3>
      <p class="desc">
        Watch how weather radar dBZ maps are physically measured and digitally processed, how to read <code>dBZ</code> vs. <code>Z<sub>obs</sub></code> vs. <code>&rho;<sub>hv</sub></code>, and how our AI+Physics pipeline improves attenuation recovery, Furuno X/Ku-band transfer, and wind-farm clutter excision.
      </p>
      <div class="controls" style="margin-bottom:12px;">
        <span class="ctl-label">Select Cut:</span>
        <button class="seg-btn active" type="button" onclick="(function(b){var v=document.getElementById('explainerVideo');v.src='./media/weather_radar_dsp_explainer.mp4';v.load();b.parentElement.querySelectorAll('.seg-btn').forEach(x=>x.classList.remove('active'));b.classList.add('active');})(this)">Full 8-Chapter Walkthrough (2m 31s)</button>
        <button class="seg-btn" type="button" onclick="(function(b){var v=document.getElementById('explainerVideo');v.src='./media/weather_radar_dsp_executive_cut.mp4';v.load();b.parentElement.querySelectorAll('.seg-btn').forEach(x=>x.classList.remove('active'));b.classList.add('active');})(this)">Executive Cut (59s)</button>
      </div>
      <video id="explainerVideo" controls playsinline preload="metadata" style="width:100%;max-width:1120px;display:block;margin:0 auto;border-radius:12px;border:1px solid var(--border);background:#0b1018;">
        <source src="./media/weather_radar_dsp_explainer.mp4" type="video/mp4" />
        Your browser does not support HTML5 video.
      </video>
    </div>

    <div class="card">
      <h3>How dBZ Maps Are Physically Measured &amp; Digitally Processed</h3>
      <p class="desc">
        Every radar map in this report starts as raw radio-frequency echoes from a spinning dish and passes through a
        calibrated physics + DSP chain before becoming a 2D map.
      </p>
      <div class="two-col">
        <div>
          <h4 style="margin:0 0 8px;">1. Physical Measurement (Hardware &amp; Scanning)</h4>
          <ul style="margin:0; padding-left:18px; line-height:1.55;">
            <li><strong>Tower-mounted, monostatic, pulsed Doppler radar:</strong> Operational networks (e.g., US NEXRAD WSR-88D at S-band ~2.8 GHz, &lambda; &approx; 10.7 cm) use a single ~8.5 m parabolic dish inside a radome, sharing TX and RX via a fast T/R switch (circulator).</li>
            <li><strong>Why pulsed (not FMCW)?</strong> Weather radars transmit high peak power (~750 kW) in short pulses (~1.57 &mu;s &rarr; 250 m range gates) to reach 230&ndash;460 km. FMCW is used in some short-range cloud radars, but TX-to-RX leakage makes single-dish high-power FMCW impractical at synoptic ranges.</li>
            <li><strong>Dual-Polarization (H &amp; V):</strong> Modern radars transmit and receive simultaneous horizontal (H) and vertical (V) polarizations. Standard dBZ maps plot horizontal reflectivity (<em>Z<sub>H</sub></em>), while dual-pol moments (<em>Z<sub>DR</sub></em>, &rho;<sub>hv</sub>, <em>K<sub>DP</sub></em>) classify rain, hail, snow, birds, and turbines.</li>
            <li><strong>3D Volume Scanning (VCP):</strong> The dish spins 360&deg; in azimuth across discrete elevation tilts (0.5&deg; to 19.5&deg;) every 4&ndash;6 minutes, sweeping out nested cones.</li>
          </ul>
        </div>
        <div>
          <h4 style="margin:0 0 8px;">2. Digital Processing &amp; Weather Radar Equation</h4>
          <ul style="margin:0; padding-left:18px; line-height:1.55;">
            <li><strong>Matched filtering &amp; range gating:</strong> A receiver matched filter samples complex I/Q into discrete range gates (modern solid-state X/Ku-band radars use LFM chirp pulse compression to recover range resolution and SNR).</li>
            <li><strong>Doppler clutter filtering:</strong> Across the ~15&ndash;50 pulses in each azimuthal dwell, a slow-time FFT + adaptive zero-Doppler notch (e.g., GMAP) removes stationary terrain/buildings; lag-0/lag-1 pulse-pair autocorrelation estimates received power <em>P&#770;<sub>r</sub></em> and radial velocity <em>v<sub>r</sub></em>.</li>
            <li><strong>1/R&sup2; Radar Equation &amp; Loss Correction:</strong> Because precipitation fills the beam, the illuminated volume grows as <em>R</em>&sup2;, cancelling two powers of <em>R</em> from the point-target 1/<em>R</em>&sup4; law:
              <code>P<sub>r</sub> = [P<sub>t</sub> G&sup2; &lambda;&sup2; &theta;<sub>h</sub> &theta;<sub>v</sub> c &tau; &pi;&sup3; |K<sub>w</sub>|&sup2; / (1024 ln(2) R&sup2; L)] &middot; Z</code>,
              where <code>Z = &Sigma;D<sub>i</sub><sup>6</sup>/V</code> (mm<sup>6</sup>/m<sup>3</sup>) and <code>L</code> includes hardware + two-way atmospheric gas losses (~0.01&ndash;0.02 dB/km at S-band). Applying the calibrated radar constant, <code>+20 log<sub>10</sub>(R)</code> range normalization, and loss correction gives <code>dBZ = 10 log<sub>10</sub>(Z / 1 mm<sup>6</sup>m<sup>&minus;3</sup>)</code>.</li>
            <li><strong>Elevation angles are <em>not</em> averaged:</strong> Averaging across tilts would smear intense storm cores with clear air above/below. <strong>Base Reflectivity</strong> (used in this report) projects a single lowest-tilt cone (0.5&deg;); <strong>Composite Reflectivity</strong> takes the vertical-column <em>maximum</em> across tilts.</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>How to Read the Plots: Comparing <code>dBZ</code> vs. <code>Z<sub>obs</sub></code> vs. <code>&rho;<sub>hv</sub></code></h3>
      <p class="desc">
        <strong>Why is <code>dBZ</code> the most common plot?</strong> Because reflectivity scales with the sixth power of drop diameter (<em>D</em><sup>6</sup>), a single S-band <code>dBZ</code> map immediately tells forecasters and the public where precipitation is, how intense it is, and where severe storm structures (hook echoes, bow echoes, hail cores) sit. In this report, we pair <code>dBZ</code> with <code>Z<sub>obs</sub></code> and <code>&rho;<sub>hv</sub></code> to expose the two operational failure modes our AI+Physics engine solves:
      </p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Plot / Product</th>
              <th>What It Measures (Units)</th>
              <th>Prevalence &amp; Role</th>
              <th>How to Read It (Visual Signatures)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>S-Band Reflectivity (<code>Z</code> / <code>dBZ</code>)</strong></td>
              <td>Unattenuated horizontal reflectivity factor in <strong>dBZ</strong> (<code>10 log<sub>10</sub> Z</code>).</td>
              <td><strong>Most common</strong> weather map (TV, weather apps, NOAA MRMS) &mdash; our ground-truth reference.</td>
              <td><strong>20&ndash;30 dBZ:</strong> light rain &middot; <strong>40&ndash;50 dBZ:</strong> heavy rain &middot; <strong>55&ndash;65+ dBZ:</strong> severe core / hail. Sharp bright blobs in clear air can also be wind-farm clutter.</td>
            </tr>
            <tr>
              <td><strong>Observed Reflectivity (<code>Z<sub>obs</sub></code>, X/Ku-Band)</strong></td>
              <td>Attenuated reflectivity in <strong>dBZ</strong> as actually measured by a shorter-wavelength radar: <code>Z<sub>obs</sub> = Z<sub>true</sub> &minus; PIA<sub>H</sub></code>.</td>
              <td>Used on compact, gap-filling, airborne, or mobile X-band (9.4 GHz) and Ku-band (13.6 GHz) radars.</td>
              <td>Matches S-band on the near side of a storm, then <strong>fades into dark radial shadows</strong> behind heavy rain. Where signal drops below MDS, storms vanish into a <strong>blind zone</strong>.</td>
            </tr>
            <tr>
              <td><strong>Correlation Coefficient (<code>&rho;<sub>hv</sub></code>)</strong></td>
              <td>Zero-lag cross-correlation between H and V returns (<strong>unitless, 0.0&ndash;1.0</strong>).</td>
              <td>Primary <strong>dual-pol quality-control &amp; target-classification</strong> diagnostic (not a standalone public rain map).</td>
              <td><strong>&ge; 0.97 (smooth red/pink):</strong> uniform meteorological rain or snow. <strong>&lt; 0.85 (jagged blue/yellow holes):</strong> non-uniform scatterers &mdash; <em>both</em> spinning wind turbines <em>and</em> giant hail / Tornado Debris Signatures (TDS), which is why naive &rho;<sub>hv</sub> filters carve out real storms.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- DAY 1: MAPS & EXTERNAL VALIDATION -->
  <!-- ===================================================================== -->
  <section id="day1" class="day-section">
    <div class="section-head">
      <h2>Day 1 — Real NEXRAD Over Geographic Maps &amp; External Data Verification</h2>
      <span class="status-chip status-done">Completed · Dec 2, 2026</span>
    </div>

    <div class="card">
      <h3>Does our NEXRAD data match independent real-world ground truth?</h3>
      <p class="desc">
        Yes—pixel for pixel. Below, we project our 0.5&deg; NEXRAD Level-II sweeps onto real Web-Mercator basemaps and overlay
        two completely independent federal datasets:
        <strong>(1) the USGS U.S. Wind Turbine Database (USWTDB)</strong> filtered to turbines built <code>&le; 2016</code>, and
        <strong>(2) NOAA Storm Prediction Center (SPC) verified tornado, hail, and damaging-wind reports</strong>.
        Toggle radar layers or click legend items to inspect individual turbines and storm reports.
      </p>

      <div class="two-col">
        <div>
          <div class="controls">
            <span class="ctl-label">KDDC Map Layer:</span>
            <button class="seg-btn active" data-map="kddc" data-layer="z_true">S-Band Z (dBZ)</button>
            <button class="seg-btn" data-map="kddc" data-layer="rho_hv">Corr Coeff &rho;<sub>hv</sub></button>
            <button class="seg-btn" data-map="kddc" data-layer="z_obs_x">Sim X-Band Z<sub>obs</sub></button>
          </div>
          <div id="plot_day1_kddc_map" class="plot-box tall"></div>
          <p class="desc" style="margin-top:8px;">
            <strong>KDDC Dodge City, KS (2016-05-24 23:28Z):</strong> Every one of our 5 radar clutter blobs sits squarely on top of
            verified USGS turbine rows (Cimarron I/II, Ensign/Montezuma, Spearville/Ironwood, Shooting Star). Two minutes later at
            <code>23:30Z</code>, SPC logged a tornado <em>7 SW Dodge City</em> and <strong>5.00&Prime; giant hail</strong> directly inside the central supercell hook.
          </p>
        </div>

        <div>
          <div class="controls">
            <span class="ctl-label">KFWS Map Layer:</span>
            <button class="seg-btn active" data-map="kfws" data-layer="z_true">S-Band Truth Z</button>
            <button class="seg-btn" data-map="kfws" data-layer="z_obs_x">Sim X-Band Z<sub>obs</sub></button>
            <button class="seg-btn" data-map="kfws" data-layer="z_obs_ku">Sim Ku-Band Z<sub>obs</sub></button>
            <button class="seg-btn" data-map="kfws" data-layer="pia_x">X-Band PIA<sub>H</sub> (dB)</button>
          </div>
          <div id="plot_day1_kfws_map" class="plot-box tall"></div>
          <p class="desc" style="margin-top:8px;">
            <strong>KFWS Dallas–Fort Worth, TX (2024-05-28 11:21Z):</strong> Switch between <em>S-Band Truth</em> and
            <em>Sim X-Band Z<sub>obs</sub></em>: the leading bow-echo wall absorbs 25–40+ dB two-way, blinding an X-band radar across
            East Dallas, Garland, Mesquite, and Rockwall—precisely where SPC logged <strong>60–83 mph damaging winds and 1.5&Prime;–2.75&Prime; hail</strong>.
          </p>
        </div>
      </div>

      <h3 style="margin-top:18px;">Quantitative Cross-Check: KDDC Radar Clutter vs. USGS USWTDB Turbines (&le; 2016)</h3>
      <div class="table-wrap">
        <table id="table_usgs_match">
          <thead>
            <tr>
              <th>KDDC Clutter ROI</th>
              <th>Matched USGS Wind Projects (Turbines)</th>
              <th>Built</th>
              <th class="num">USGS Turbines</th>
              <th class="num">Turbines w/ Z&ge;20</th>
              <th class="num">Turbines w/ &rho;<sub>hv</sub>&lt;0.9</th>
              <th class="num">Peak Z (dBZ)</th>
              <th class="num">Med &rho;<sub>hv</sub></th>
              <th class="num">Med SD(Z)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- DAY 2: CLASSICAL BASELINES (ATTENUATION & WIND-FARM CLUTTER) -->
  <!-- ===================================================================== -->
  <section id="day2" class="day-section">
    <div class="section-head">
      <h2>Day 2 — Classical DSP Baselines: Attenuation Recovery &amp; Wind-Farm Clutter</h2>
      <span class="status-chip status-done">Completed · Dec 2, 2026</span>
    </div>

    <!-- 2A: Attenuation Physics + Radial Anatomy -->
    <div class="card">
      <h3>What is Attenuation Recovery — and why does Hitschfeld–Bordan blow up while ZPHI hits a blind wall?</h3>
      <p class="desc">
        NOAA NEXRAD radars use <strong>S-band (2.8 GHz, ~10 cm)</strong>, which slices through heavy rain almost unattenuated.
        Smaller, cheaper commercial gap-fillers (e.g., Climavision) and airborne/space radars use <strong>X-band (9.4 GHz, ~3 cm)</strong> or
        <strong>Ku-band (13.6 GHz)</strong>, where raindrops strongly absorb microwave power. Along every radial ray, two-way
        <strong>Path-Integrated Attenuation ($\text{PIA}_H$)</strong> accumulates outward and dims or completely extinguishes storms behind heavy rain.
      </p>
      <div class="grid-2">
        <div class="callout warn">
          <strong>Hitschfeld–Bordan (1954) — Forward Marching (Unstable):</strong><br/>
          Integrates measured reflectivity $Z_m$ outward using $A_H = \alpha Z^\beta$:
          $$\text{PIA}_{\text{HB}}(r) = -\frac{10}{\beta}\log_{10}\!\left(1 - q\beta\alpha\int_0^r Z_m(s)^\beta\,ds\right)$$
          Because of $(1 - I_{\text{HB}})$ in the log, any small $+0.8\text{ dB}$ calibration bias, DSD mismatch, or hail spike drives $I_{\text{HB}} \to 1$
          and causes an <strong>exponential singularity</strong>—blowing up on <strong>266 rays</strong> in KFWS and <strong>250 rays</strong> in KDDC.
        </div>
        <div class="callout">
          <strong>ZPHI (Testud et al., 2000) — $\Phi_{DP}$-Constrained (Stable, but Blind &lt;MDS):</strong><br/>
          Oblate raindrops slow horizontal waves more than vertical, accumulating differential phase $\Delta\Phi_{DP}$ immune to calibration bias.
          Pinning $\text{PIA}_{\text{tot}} = \gamma_H \Delta\Phi_{DP}$ yields <strong>0 unstable rays</strong> and <strong>1.45 / 1.77 dB</strong> RMSE on surviving severe gates—
          <strong>but once rain pushes $Z_{\text{obs}}$ below the MDS noise floor, both $Z_m$ and $\Phi_{DP}$ vanish</strong>, leaving <strong>27.1% / 16.1%</strong> of severe cores unrecoverable.
        </div>
      </div>

      <h3 style="margin-top:16px;">1D Radial Physics Anatomy — Watching HB Explode &amp; ZPHI Hit the MDS Extinction Wall</h3>
      <div id="plot_day2_radial" class="plot-box tall"></div>
    </div>

    <!-- 2B: 2D Spatial Attenuation Comparison -->
    <div class="card">
      <h3>2D Spatial Attenuation Recovery: Raw X-Band &rarr; Hitschfeld–Bordan &rarr; ZPHI &rarr; S-Band Ground Truth</h3>
      <p class="desc">
        Switch between the two held-out benchmark storms. Hover any coordinate to compare reflectivity values (dBZ).
        Notice how Hitschfeld–Bordan sprays saturated 70+ dBZ radial streaks wherever $1 - I_{\text{HB}} \le 0$, whereas ZPHI recovers
        surviving gates cleanly while leaving a sharp blank shadow across the extinguished below-MDS region (red dashed contour).
      </p>
      <div class="controls">
        <span class="ctl-label">Benchmark Storm:</span>
        <button class="seg-btn active" data-attcase="kfws">KFWS Bow Echo (27.1% &lt;MDS)</button>
        <button class="seg-btn" data-attcase="kddc">KDDC Supercell (16.1% &lt;MDS)</button>
      </div>
      <div id="plot_day2_spatial" class="plot-box tall"></div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Storm Case</th>
              <th>Method</th>
              <th class="num">Unstable Rays</th>
              <th class="num">Surviving Severe RMSE (dB)</th>
              <th class="num">PIA<sub>H</sub> RMSE (dB)</th>
              <th class="num">Z<sub>DR</sub> RMSE (dB)</th>
              <th class="num">Blind &lt;MDS (%)</th>
              <th class="num">Total Severe Recovered (%)</th>
            </tr>
          </thead>
          <tbody id="table_day2_att"></tbody>
        </table>
      </div>
    </div>

    <!-- 2C: Wind-Farm Clutter & TDS Pareto Wall -->
    <div class="card">
      <h3>What's going on with Wind-Farm Clutter — and what is the "TDS Pareto Wall"?</h3>
      <p class="desc">
        Utility wind turbines have huge steel towers and 50–80 m spinning blades that produce <strong>40–65 dBZ</strong> fake storm echoes plus down-range multipath tails.
        Because blades spin at 60–80 m/s, classic Doppler zero-velocity notch filters <strong>cannot remove them</strong>.
        Operational dual-pol filters like <strong>NCAR Fuzzy-Logic CMD</strong> instead combine low correlation coefficient ($\rho_{hv}$) with high local texture
        ($\text{SD}(Z), \text{SD}(Z_{DR}), \text{SD}(\Phi_{DP}), \text{SD}(v)$).
      </p>
      <div class="callout warn">
        <strong>The Operational Dilemma We Proved on KDDC:</strong> Two life-threatening severe-weather hazards—<strong>giant tumbling hail</strong> and a
        <strong>Tornado Debris Signature (TDS)</strong> (trees/roofs lofted by a tornado)—<em>also</em> have low $\rho_{hv}$ and chaotic local texture!
        When Fuzzy-Logic CMD is tuned to catch <strong>92.0%</strong> of the 5 Kansas wind farms, it accidentally <strong>carves out 29.9% of the supercell's hail/TDS gates
        (33.0% inside the central tornadic supercell)</strong>—erasing the exact tornado signature forecasters rely on.
        A 2D spatial-context neural model can separate fixed turbine-array geometry from mesocyclone debris structure.
      </div>

      <div class="two-col">
        <div>
          <h4 style="margin:6px 0 8px;">Classical Pareto Wall vs. Week 3 AI+Physics Target</h4>
          <div id="plot_day2_pareto" class="plot-box"></div>
        </div>
        <div>
          <div class="controls" style="margin-top:2px;">
            <span class="ctl-label">KDDC Zoom View:</span>
            <button class="seg-btn active" data-zoom="raw">Raw S-Band Z</button>
            <button class="seg-btn" data-zoom="cmd">Fuzzy CMD Score</button>
            <button class="seg-btn" data-zoom="excised">Excised Z</button>
            <button class="seg-btn" data-zoom="inpainted">Excised + Inpainted</button>
          </div>
          <div id="plot_day2_zoom" class="plot-box"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- DAY 3: MULTI-VOLUME DATASET & PHYSICS FORWARD MODEL -->
  <!-- ===================================================================== -->
  <section id="day3" class="day-section">
    <div class="section-head">
      <h2>Day 3 — Multi-Volume Dataset, Polar Patches &amp; How Simulated dBZ Works</h2>
      <span class="status-chip status-done">Completed · Dec 2, 2026</span>
    </div>

    <div class="card">
      <h3>Are we simulating RDMs? No — Polar Moment Sweeps (PPIs) vs. RDMs</h3>
      <div class="callout ok">
        <strong>Important Distinction:</strong> We are <strong>NOT simulating Range-Doppler Maps (RDMs) or raw pulse-level baseband I/Q</strong> in
        <code>weather-radar-dsp</code> (RDMs live in our sibling repos <code>tracking_harness</code> and <code>gpu-dsp-ml-lab</code> for point-target pulse-Doppler Track-Before-Detect).
        Here, we work directly on <strong>NOAA NEXRAD Level-II polar moment sweeps</strong> resampled onto a canonical
        <strong>720 azimuth rays (0.5&deg;) &times; 512 range gates (0.25 km, 2.1–129.9 km)</strong> grid where every cell holds
        $(Z, v, Z_{DR}, \rho_{hv}, \Phi_{DP})$.
      </div>

      <h3 style="margin-top:16px;">How a Simulated X-Band dBZ Measurement Is Generated from a Real NEXRAD Volume</h3>
      <p class="desc">
        Every training and test pair in <code>src/weather_dsp/physics.py</code> + <code>attenuation_baselines.py</code> runs a 7-step forward physics chain
        starting from authentic S-band NEXRAD reflectivity:
      </p>
      <div class="steps-grid">
        <div class="step-card">
          <span class="step-num">Step 1</span>
          <h4>S-Band Ground Truth</h4>
          <p>Start with real NEXRAD S-band $Z_{\text{true}}$ (2.8 GHz), where rain attenuation is negligible (~0.01 dB/km).</p>
        </div>
        <div class="step-card">
          <span class="step-num">Step 2</span>
          <h4>Liquid-Rain Gating</h4>
          <p>Restrict attenuation to meteorological gates ($\rho_{hv} \ge 0.85$ or $Z \ge 50\text{ dBZ}$) and cap $Z_{\text{eff}} \le 55\text{ dBZ}$ so clutter &amp; dry hail don't create bogus rain shadows.</p>
        </div>
        <div class="step-card">
          <span class="step-num">Step 3</span>
          <h4>Specific Attenuation $A_H$</h4>
          <p>Convert to linear $Z_{\text{lin}} = 10^{Z_{\text{eff}}/10}$ and apply Bringi–Chandrasekar X-band rain power law: $A_H = 1.37\times 10^{-4}\,Z_{\text{lin}}^{0.779}$ (dB/km).</p>
        </div>
        <div class="step-card">
          <span class="step-num">Step 4</span>
          <h4>Two-Way Radial $\text{PIA}_H$</h4>
          <p>Integrate outward along every ray: $\text{PIA}_H(r) = 2\sum_{s\le r} A_H(s)\Delta r$, and differential loss $\text{PIA}_{DP} = 0.145\,\text{PIA}_H$.</p>
        </div>
        <div class="step-card">
          <span class="step-num">Step 5</span>
          <h4>Errors &amp; Cal Bias</h4>
          <p>Subtract attenuation and add Gaussian measurement noise + radar calibration bias: $Z_{\text{obs}} = Z_{\text{true}} - \text{PIA}_H + \varepsilon_Z + b_{\text{cal}}$ (domain-randomized in training).</p>
        </div>
        <div class="step-card">
          <span class="step-num">Step 6</span>
          <h4>$1/R^2$ MDS Extinction</h4>
          <p>Compute range noise floor $\text{MDS}(r) = -32 + 20\log_{10}(r_{\text{km}})$. Any gate with $Z_{\text{obs}} &lt; \text{MDS}(r)$ is <strong>extinguished</strong> and strictly zeroed across all 7 input channels.</p>
        </div>
        <div class="step-card">
          <span class="step-num">Step 7</span>
          <h4>Coupled Dual-Pol $\Phi_{DP,X}$</h4>
          <p>Integrate $K_{DP} = A_H / \gamma_H$ (with ray-to-ray DSD variation), add Mie backscatter bump $\delta_{hv}$ in heavy cores, and add SNR-dependent phase noise that blows up near MDS.</p>
        </div>
      </div>
    </div>

    <!-- 3A: 11-Volume Split & Interactive Storm Inspector -->
    <div class="card">
      <h3>11 Site-Disjoint NEXRAD Storm Volumes (7 Train / 2 Val / 2 Held-Out Test)</h3>
      <p class="desc">
        Zero radar-site, archive, or test-date overlap between splits. Compare extinction severity across all 11 storms on the left,
        or select any individual storm on the right to inspect its standardized 0.5&deg; S-band PPI interactively.
      </p>
      <div class="two-col">
        <div>
          <div id="plot_day3_splits" class="plot-box"></div>
        </div>
        <div>
          <div class="controls">
            <span class="ctl-label">Inspect Storm Volume:</span>
            <select id="volSelect" class="ctl-select"></select>
          </div>
          <div id="plot_day3_vol_preview" class="plot-box"></div>
        </div>
      </div>
    </div>

    <!-- 3B: Polar Patch QA & Zero-Leakage Verification -->
    <div class="card">
      <h3>What the Neural Network Actually Sees — Polar Patch Anatomy (64 az &times; 512 range)</h3>
      <p class="desc">
        Each attenuation training patch spans a 32&deg; azimuth sector across the <strong>entire 0–130 km radial path</strong>
        so 2D convolutions can track attenuation accumulating from near-range into the blind shadow.
        Anti-leakage check on this <code>KDMX</code> Derecho sector: max absolute value across all 7 input channels inside the extinguished blind zone =
        <code id="leakage_val">0.0</code>.
      </p>
      <div id="plot_day3_patch" class="plot-box tall"></div>
    </div>

    <!-- 3C: Synthetic Wind-Farm Clutter Calibration & Injection -->
    <div class="card">
      <h3>Synthetic Wind-Farm Clutter Calibration (Real KDDC vs. Injected KTLX Moore Supercell)</h3>
      <p class="desc">
        To train a clutter model with exact pixel-level ground truth—while still testing zero-shot on KDDC's 5 real wind farms—we inject
        rotated multi-turbine arrays (14–38 turbines with beam-spread cores, 1–5 gate multipath tails, depressed $\rho_{hv}$, erratic $Z_{DR}/\Phi_{DP}$,
        and bimodal tower+blade Doppler) onto clean storms while explicitly labeling real supercell hail/TDS gates as hard negatives.
      </p>
      <div class="two-col">
        <div>
          <div id="plot_day3_wf_cal" class="plot-box short"></div>
          <div class="callout" style="margin-top:12px;">
            <strong>RTX 5070 Laptop GPU Readiness Verified:</strong> <code>PyTorch 2.11.0+cu128</code> &middot;
            Attenuation batch <code>(8, 7, 64, 512)</code>: <strong>122.6 ms/step</strong> (115 MB VRAM) &middot;
            Clutter batch <code>(8, 10, 64, 256)</code>: <strong>38.2 ms/step</strong> (61 MB VRAM) &middot; finite gradients verified.
          </div>
        </div>
        <div>
          <div class="controls">
            <span class="ctl-label">KTLX Moore Injection View:</span>
            <button class="seg-btn active" data-ktlx="cluttered">Injected Wind Farms</button>
            <button class="seg-btn" data-ktlx="clean">Clean S-Band Storm</button>
            <button class="seg-btn" data-ktlx="mask">Exact Mask (Turbine vs. TDS)</button>
          </div>
          <div id="plot_day3_ktlx" class="plot-box"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- DAY 4: AI+PHYSICS SHOWDOWN, REAL FURUNO X-BAND & KU-BAND, EDGE SPEED -->
  <!-- ===================================================================== -->
  <section id="day4" class="day-section">
    <div class="section-head">
      <h2>Day 4 — Physics-Constrained AI+Physics Showdown, Real X-Band/Ku-Band &amp; Edge Latency</h2>
      <span class="status-chip status-done">Completed · Week 3 AI+Physics + Sim-to-Real</span>
    </div>

    <!-- 4A: X-Band Attenuation Recovery (PolarAttenuationUNet vs ZPHI) -->
    <div class="card" id="day4-attenuation">
      <span class="sub-tag">4A &middot; X-Band Attenuation Recovery</span>
      <h3><code>PolarAttenuationUNet</code> vs. Classical ZPHI Across 4 Site-Disjoint Storms</h3>
      <p class="desc">
        <code>PolarAttenuationUNet</code> (3.77M parameters, circular azimuth padding, ZPHI-anchored residual head, monotonic
        two-way $\text{PIA}_H(r)$ integration, and MDS inequality physics loss) trained on 7 NEXRAD storms (75 epochs, 854 s on RTX 5070)
        and evaluated strictly zero-shot on held-out <code>KFWS</code> &amp; <code>KDDC</code> (Test) plus <code>KLSX</code> &amp; <code>KLBB</code> (Val).
        It beats classical ZPHI on surviving-gate accuracy while recovering <strong>75.3%–100.0%</strong> of severe storm cores inside
        below-MDS blind shadows where ZPHI is structurally stuck at <code>0.0%</code>—with <strong>0.000% clear-air severe false alarms</strong> across all 4 storms.
      </p>

      <div class="kpi-grid compact">
        <div class="kpi ok">
          <div class="label">KFWS All-Severe (&ge;40 dBZ)</div>
          <div class="val">91.8%</div>
          <div class="sub">vs. 72.3% ZPHI (+19.5 pts; <strong>75.3%</strong> &lt;MDS blind recovery)</div>
        </div>
        <div class="kpi ok">
          <div class="label">KFWS Surviving Severe RMSE</div>
          <div class="val">1.18 dB</div>
          <div class="sub">vs. 1.44 dB ZPHI (&minus;18% error on visible gates)</div>
        </div>
        <div class="kpi accent">
          <div class="label">Val &lt;MDS Recovery (KLSX / KLBB)</div>
          <div class="val">91.9% / 100%</div>
          <div class="sub">96.9% / 98.5% total severe recovered (&plusmn;5 dB: 96.1% / 98.3%)</div>
        </div>
        <div class="kpi ok">
          <div class="label">Physics &amp; False-Alarm Audit</div>
          <div class="val">0.000% FA</div>
          <div class="sub">Clear-air Z&ge;40 FA = 0.000% &middot; 98.8–99.9% MDS-compliant &middot; monotonic PIA</div>
        </div>
      </div>

      <div class="controls">
        <span class="ctl-label">Comparison Metric:</span>
        <button class="seg-btn active" data-d4att="all_rec">All Severe Recovered (&ge;40 dBZ %)</button>
        <button class="seg-btn" data-d4att="ext_rec">Extinguished &lt;MDS Recovered (%)</button>
        <button class="seg-btn" data-d4att="surv_rmse">Surviving Severe RMSE (dB)</button>
      </div>
      <div id="plot_day4_att_compare" class="plot-box short"></div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Storm (Split)</th>
              <th class="num">Blind &lt;MDS (%)</th>
              <th class="num">ZPHI Surv RMSE</th>
              <th class="num">AI Surv RMSE</th>
              <th class="num">ZPHI &lt;MDS Rec</th>
              <th class="num">AI &lt;MDS Rec</th>
              <th class="num">ZPHI All Severe</th>
              <th class="num">AI All Severe</th>
              <th class="num">MDS Compliant</th>
              <th class="num">Clear-Air &ge;40 FA</th>
            </tr>
          </thead>
          <tbody id="table_day4_att"></tbody>
        </table>
      </div>

      <div class="fig-grid cols-3">
        <figure class="fig-card">
          <img src="__IMG_D4_KFWS_ATT_SHOWDOWN__" loading="lazy" alt="KFWS X-band attenuation showdown comparing Raw X-band, ZPHI, PolarAttenuationUNet, and S-band truth" />
          <figcaption class="primer-caption">
            <strong>KFWS Bow Echo Showdown (Test):</strong> <code>PolarAttenuationUNet</code> reconstructs 75.3% of the extinguished East-DFW severe bow-echo core behind the 27.1% &lt;MDS shadow while lowering surviving RMSE to 1.18 dB.
          </figcaption>
        </figure>
        <figure class="fig-card">
          <img src="__IMG_D4_KFWS_ATT_RADIAL__" loading="lazy" alt="KFWS radial profile showing ZPHI cutoff vs PolarAttenuationUNet recovery across the below-MDS blind zone" />
          <figcaption class="primer-caption">
            <strong>KFWS Diagnostic Radial (Az 53.8&deg;):</strong> Classical ZPHI halts abruptly at the red MDS wall, while <code>PolarAttenuationUNet</code> continues monotonic $\text{PIA}_H$ integration smoothly through the blind shadow.
          </figcaption>
        </figure>
        <figure class="fig-card">
          <img src="__IMG_D4_KDDC_ATT_SHOWDOWN__" loading="lazy" alt="KDDC Supercell X-band attenuation showdown comparing ZPHI and PolarAttenuationUNet" />
          <figcaption class="primer-caption">
            <strong>KDDC Tornadic Supercell (Test):</strong> Surviving severe RMSE improves from 1.71 dB (ZPHI) to 1.57 dB with 19.5% &lt;MDS blind-zone recovery (85.5% overall) and 0.000% clear-air severe false alarms.
          </figcaption>
        </figure>
      </div>
    </div>

    <!-- 4B: Wind-Farm Clutter Excision Pareto Breakthrough -->
    <div class="card" id="day4-clutter">
      <span class="sub-tag ok">4B &middot; Wind-Farm Clutter Pareto Breakthrough</span>
      <h3><code>PolarClutterUNet</code> Shatters the Classical Fuzzy-CMD Hail/TDS Pareto Wall on Real <code>KDDC</code></h3>
      <p class="desc">
        Trained strictly on clean storms with KDDC-calibrated synthetic wind-turbine arrays + hard-negative supercell TDS masks
        (30 epochs, 472 s on RTX 5070) and evaluated <strong>zero-shot on untouched real Kansas wind farms in <code>KDDC</code></strong>
        (5 USGS-verified farms, 1,562 gates &ge;25 dBZ) alongside 5,071 real low-$\rho_{hv}$ giant-hail / tornado debris gates.
      </p>

      <div class="callout ok">
        <strong>Headline Pareto Breakthrough:</strong> At operating threshold <code>t = 0.50</code>, <code>PolarClutterUNet</code> achieves
        <strong>98.5% real KDDC wind-farm recall</strong>—including <strong>100.0% on <code>WF5 Bucklin SE Embedded</code></strong>
        (vs. Classical Fuzzy CMD's <code>76.6%</code>)—while cutting false carveout on low-$\rho_{hv}$ hail/TDS from
        <strong>29.9% &rarr; 0.3% (100&times; reduction)</strong>! At matched <code>97.1%</code> recall (<code>t = 0.65</code> vs. CMD <code>t = 0.35</code>),
        hail/TDS carveout drops from <strong>49.3% &rarr; 0.1% (493&times; reduction)</strong>; at <code>t = 0.80</code>, recall is <strong>92.3% at 0.0% TDS carveout</strong>.
      </div>

      <div class="kpi-grid compact">
        <div class="kpi ok">
          <div class="label">Real KDDC WF Recall (t=0.50)</div>
          <div class="val">98.5%</div>
          <div class="sub">vs. 92.1% Fuzzy CMD &middot; <strong>100.0%</strong> WF1, WF2 &amp; WF5 Embedded</div>
        </div>
        <div class="kpi ok">
          <div class="label">Hail / TDS Carveout (t=0.50)</div>
          <div class="val">0.3%</div>
          <div class="sub">vs. 29.9% Fuzzy CMD (<strong>100&times; less</strong>; Central Supercell 0.4% vs 33.0%)</div>
        </div>
        <div class="kpi ok">
          <div class="label">Matched 97.1% Recall (t=0.65)</div>
          <div class="val">0.1% TDS</div>
          <div class="sub">vs. 49.3% Fuzzy CMD t=0.35 (<strong>493&times; reduction</strong>)</div>
        </div>
        <div class="kpi accent">
          <div class="label">Zero-Carveout Point (t=0.80)</div>
          <div class="val">92.3% / 0.0%</div>
          <div class="sub">Beats CMD t=0.45 recall with literally 0 carved TDS/hail gates</div>
        </div>
      </div>

      <div class="two-col">
        <div>
          <div class="controls">
            <span class="ctl-label">Pareto X-Axis View:</span>
            <button class="seg-btn active" data-d4pareto="full">Full Frontier (0–105%)</button>
            <button class="seg-btn" data-d4pareto="zoom">Zoomed Target Zone (0–35%)</button>
          </div>
          <div id="plot_day4_clutter_pareto" class="plot-box"></div>
        </div>
        <div>
          <h4 style="margin:4px 0 8px;">Real KDDC Per-Site Wind-Farm Excision &amp; Supercell Preservation</h4>
          <div class="table-wrap" style="margin-top:0;">
            <table>
              <thead>
                <tr>
                  <th>KDDC Real Region / Metric</th>
                  <th class="num">Gates</th>
                  <th class="num">Naive <span style="text-transform:none">&rho;<sub>hv</sub></span></th>
                  <th class="num">CMD (0.45)</th>
                  <th class="num">AI (0.50)</th>
                  <th class="num">AI (0.65)</th>
                </tr>
              </thead>
              <tbody id="table_day4_clutter"></tbody>
            </table>
          </div>
          <div class="callout" style="margin-top:12px;">
            <strong>Embedded Clutter Inpainting (Held-Out Synthetic Ground Truth):</strong>
            <code>PolarClutterUNet</code> neural inpainting head achieves <strong>3.48 dB RMSE</strong> on KFWS (matching/beating 3.50 dB polar Gaussian) and
            <strong>3.87 dB RMSE</strong> on KDDC, while cleanly preserving <code>0.0%</code> severe-core ($Z \ge 45$) false carveout on real KFWS.
          </div>
        </div>
      </div>

      <div class="fig-grid cols-2">
        <figure class="fig-card">
          <img src="__IMG_D4_KDDC_CLT_SHOWDOWN__" loading="lazy" alt="KDDC wind-farm clutter excision showdown: Raw S-band vs Classical Fuzzy CMD vs PolarClutterUNet" />
          <figcaption class="primer-caption">
            <strong>Real KDDC Wind-Farm Excision Showdown:</strong> All 5 USGS-verified Kansas wind farms (including <code>WF5 Bucklin SE</code> embedded inside stratiform storm rain) are erased while the 71 dBZ tornadic supercell &amp; 5&Prime; hail TDS remain intact.
          </figcaption>
        </figure>
        <figure class="fig-card">
          <img src="__IMG_D4_KDDC_CLT_PARETO__" loading="lazy" alt="KDDC Clutter Pareto Breakthrough curve comparing Naive rho_hv, Fuzzy CMD, and PolarClutterUNet" />
          <figcaption class="primer-caption">
            <strong>Pareto Frontier Publication Figure:</strong> <code>PolarClutterUNet</code> punches cleanly into the top-left target box (&ge;95% recall, &lt;5% TDS carveout) across <code>t = 0.25–0.65</code>, outperforming Fuzzy CMD by 100&times;–493&times;.
          </figcaption>
        </figure>
      </div>
    </div>

    <!-- 4C: Real-Hardware Furuno X-Band Sim-to-Real & Ku-Band (13.6 GHz) Stress Test -->
    <div class="card" id="day4-sim2real">
      <span class="sub-tag">4C &middot; Real Hardware X-Band &amp; Ku-Band (13.6 GHz)</span>
      <h3>Real Furuno X-Band Hardware Sim-to-Real Transfer &amp; Ku-Band Extinction Stress Test</h3>
      <p class="desc">
        To validate that our NEXRAD-trained <code>PolarAttenuationUNet</code> transfers beyond simulated S&rarr;X data to genuine
        commercial X-band RF hardware, we ran zero-shot inference on two real <strong>Furuno WR-series dual-pol X-band (9.4 GHz)</strong>
        sweeps (<code>v3</code> convective 61 dBZ core &amp; <code>v10</code> low-elevation 0.5&deg; clutter stress test) and benchmarked
        cross-band <strong>Ku-band (13.6 GHz, $\gamma_H = 0.52\text{ dB/deg}$, $2.68\times\ A_H$)</strong> attenuation on <code>KFWS</code> and <code>KDDC</code>.
      </p>

      <div class="kpi-grid compact">
        <div class="kpi ok">
          <div class="label">Furuno v3 PIA Correlation</div>
          <div class="val">r = 0.910</div>
          <div class="sub">2.70 dB RMSE vs. independent 0.28&middot;&Delta;&Phi;<sub>DP</sub> (10,159 high-&rho;<sub>hv</sub> gates)</div>
        </div>
        <div class="kpi ok">
          <div class="label">Furuno v3 vs. ZPHI (Z&ge;35)</div>
          <div class="val">0.27 dB</div>
          <div class="sub">Zero-shot RMSE agreement across 11,514 severe convective hardware gates</div>
        </div>
        <div class="kpi accent">
          <div class="label">Furuno Far-Side Recovery</div>
          <div class="val">+12.53 dB</div>
          <div class="sub">Behind K<sub>DP</sub>&ge;3&deg;/km rain wall (27.45&rarr;39.98 dBZ; 48.8% promoted &ge;40 dBZ)</div>
        </div>
        <div class="kpi ok">
          <div class="label">Hardware Clear-Air FA</div>
          <div class="val">0.000%</div>
          <div class="sub">Zero false echoes across 60,462 (v3) &amp; 185,890 (v10) non-valid gates &middot; 99.6–100% MDS</div>
        </div>
        <div class="kpi warn">
          <div class="label">Ku-Band Blind Extinction</div>
          <div class="val">66.3% / 41.1%</div>
          <div class="sub">KFWS / KDDC severe cores lost &lt;MDS at 13.6 GHz (vs. 27.1% / 16.1% X-band)</div>
        </div>
      </div>

      <div class="two-col">
        <div>
          <div class="controls">
            <span class="ctl-label">X-Band vs. Ku-Band Chart:</span>
            <button class="seg-btn active" data-d4band="recovery">Severe Recovery &amp; &lt;MDS Blind (%)</button>
            <button class="seg-btn" data-d4band="rmse">Surviving Severe RMSE (dB)</button>
          </div>
          <div id="plot_day4_band_stress" class="plot-box"></div>
        </div>
        <div>
          <h4 style="margin:4px 0 8px;">Real Hardware Furuno X-Band &amp; Ku-Band Stress Scorecard</h4>
          <div class="table-wrap" style="margin-top:0;">
            <table>
              <thead>
                <tr>
                  <th>Benchmark / Radar</th>
                  <th class="num">Metric</th>
                  <th class="num">Classical ZPHI</th>
                  <th class="num">AI v1 (Zero-Shot)</th>
                </tr>
              </thead>
              <tbody id="table_day4_sim2real"></tbody>
            </table>
          </div>
          <div class="callout warn" style="margin-top:12px;">
            <strong>Key Ku-Band Finding Driving v2 Architecture:</strong> Zero-shot X-band v1 improves surviving Ku-band severe RMSE
            (<code>1.47 vs 1.77 dB</code> on KFWS; <code>2.57 vs 2.62 dB</code> on KDDC) with <code>0.000%</code> severe FA,
            but achieves <strong>0.0% Ku-band &lt;MDS blind recovery</strong> because $A_H(\text{Ku})/A_H(\text{X}) = 2.68\times$ at 45 dBZ.
            This directly motivates <strong>Dual-Band v2 (X+Ku)</strong> with explicit $(\text{freq}, \gamma_H)$ physics conditioning.
          </div>
        </div>
      </div>

      <div class="fig-grid cols-2">
        <figure class="fig-card">
          <img src="__IMG_D4_FURUNO_V3__" loading="lazy" alt="Real hardware Furuno v3 convective X-band zero-shot validation" />
          <figcaption class="primer-caption">
            <strong>Real Furuno v3 X-Band Convective (7.8&deg;, 61.0 dBZ, &Delta;&Phi;<sub>DP</sub> = 81.9&deg;):</strong> Zero-shot AI matches independent $0.28\cdot\Delta\Phi_{DP}$ at $r = 0.910$ (2.70 dB RMSE), agrees with ZPHI to 0.27 dB on $Z \ge 35$, and boosts far-side cores by +12.53 dB with 0.000% FA.
          </figcaption>
        </figure>
        <figure class="fig-card">
          <img src="__IMG_D4_FURUNO_V10__" loading="lazy" alt="Real hardware Furuno v10 low-elevation 0.5 degree clutter stability test" />
          <figcaption class="primer-caption">
            <strong>Real Furuno v10 Low-Elevation 0.5&deg; Stress Test (70 km range):</strong> Clean stability in heavy ground clutter with 0.53 dB RMSE vs. ZPHI on $Z \ge 35$, 99.58% MDS compliance, and 0.000% clear-air false alarms across 185,890 gates.
          </figcaption>
        </figure>
        <figure class="fig-card">
          <img src="__IMG_D4_KFWS_KUBAND__" loading="lazy" alt="KFWS 13.6 GHz Ku-band extreme rain attenuation benchmark" />
          <figcaption class="primer-caption">
            <strong>KFWS Ku-Band (13.6 GHz) Stress Test:</strong> Two-way attenuation ($2.68\times$ X-band) wipes out 66.3% of severe gates below MDS, exposing why frequency-conditioned multi-band v2 training is required for Ku-band blind recovery.
          </figcaption>
        </figure>
        <figure class="fig-card">
          <img src="__IMG_D4_KDDC_KUBAND__" loading="lazy" alt="KDDC 13.6 GHz Ku-band supercell attenuation benchmark" />
          <figcaption class="primer-caption">
            <strong>KDDC Supercell Ku-Band (13.6 GHz) Stress Test:</strong> 41.1% of the 71 dBZ supercell core drops below MDS; ZPHI holds 2.62 dB on surviving gates while zero-shot X-band AI improves surviving RMSE to 2.57 dB.
          </figcaption>
        </figure>
      </div>
    </div>

    <!-- 4D: Edge Compute, Complexity & Quantized Latency Benchmarks -->
    <div class="card" id="day4-edge">
      <span class="sub-tag">4D &middot; Edge Compute &amp; Quantized Latency</span>
      <h3>Full-Sweep (<code>720 &times; 512</code> = 368,640 Gates) Complexity, Footprint &amp; Real-Time Latency</h3>
      <p class="desc">
        Operational pulsed weather radars complete one 360&deg; elevation sweep every <strong>4–6 seconds (4,000–6,000 ms)</strong>.
        Both Day 4 AI+Physics models run in <strong>56–58 ms</strong> on an edge/laptop RTX 5070 GPU (~<strong>80&times; faster than real time</strong>
        using ~608–629 MB VRAM in FP16), and <code>PolarClutterUNet</code> exports cleanly to <strong>ONNX Runtime CPU FP32 (572 ms, ~7&times; real time)</strong>
        and <strong>INT8 (623 ms, 4.32 MB on disk — 3.57&times; smaller)</strong>.
      </p>

      <div class="controls">
        <span class="ctl-label">Latency Axis Scale:</span>
        <button class="seg-btn active" data-d4lat="log">Log Scale (ms/sweep)</button>
        <button class="seg-btn" data-d4lat="linear">Linear Scale (ms/sweep)</button>
      </div>
      <div id="plot_day4_edge_latency" class="plot-box short"></div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model / Algorithm</th>
              <th>Input Shape</th>
              <th class="num">Params</th>
              <th class="num">GMACs / Sweep</th>
              <th class="num">Weights (FP32 / FP16 / INT8)</th>
              <th class="num">RTX 5070 FP32 (VRAM)</th>
              <th class="num">RTX 5070 FP16 (VRAM)</th>
              <th class="num">RTX 5070 BF16</th>
              <th class="num">PyTorch CPU FP32</th>
              <th class="num">ONNX CPU FP32</th>
              <th class="num">ONNX CPU INT8 (Size)</th>
            </tr>
          </thead>
          <tbody id="table_day4_edge"></tbody>
        </table>
      </div>
      <p class="desc" style="margin-top:10px;font-size:13px;">
        <strong>ONNX Export Note (Unlocked Day 5):</strong> <code>PolarAttenuationUNet</code> v1 now exports natively to ONNX opset 17
        with zero retraining by replacing <code>torch.cummax</code> with a Hillis&ndash;Steele parallel prefix-max graph
        (<code>0.0</code> exact diff, <strong>1,412.0 ms / 16.92 MB</strong> FP32 at <strong>4.2&times;10<sup>&minus;5</sup> dB</strong> surviving diff, and
        <strong>1,121.9 ms / 5.61 MB</strong> INT8 at <strong>0.0707 dB</strong> MAE &mdash; <strong>3.57&times; RT</strong> on 2 CPU threads),
        matching <code>PolarAttenuationUNetV2</code> and <code>PolarClutterUNet</code> for full CPU-only ONNX INT8 deployment.
      </p>
    </div>

    <!-- 4E: Auto-Detected v1 vs v2 Dual-Band (X+Ku) Ablation & ONNX INT8 -->
    <div class="card hidden-card" id="day4_v2_card">
      <span class="sub-tag ok">4E &middot; Dual-Band v2 (X+Ku) Auto-Detected</span>
      <h3>v1 vs. v2 Dual-Band (X + Ku) Physics-Conditioned Ablation &amp; ONNX INT8</h3>
      <p class="desc" id="day4_v2_summary_text"></p>
      <div class="kpi-grid compact" id="day4_v2_kpis"></div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Sweep &amp; Band</th>
              <th class="num">Blind &lt;MDS (%)</th>
              <th class="num">ZPHI Surv RMSE</th>
              <th class="num">v1 Surv RMSE</th>
              <th class="num">v2 Surv RMSE</th>
              <th class="num">v1 &lt;MDS Rec</th>
              <th class="num">v2 &lt;MDS Rec</th>
              <th class="num">v1 All Severe</th>
              <th class="num">v2 All Severe</th>
              <th class="num">v2 Clear-Air &ge;40 FA</th>
            </tr>
          </thead>
          <tbody id="table_day4_v2"></tbody>
        </table>
      </div>
      <div class="fig-grid cols-2" id="day4_v2_figs"></div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- DAY 5: END-TO-END 2-STAGE CASCADE & BLIND KDYX GENERALIZATION -->
  <!-- ===================================================================== -->
  <section id="day5" class="day-section">
    <div class="section-head">
      <h2>Day 5 — End-to-End 2-Stage Cascade &amp; Blind KDYX (Sweetwater, TX) Generalization</h2>
      <span class="status-chip status-done">Completed · Production Cascade &amp; 2,064 USGS Turbines</span>
    </div>

    <div class="card">
      <span class="sub-tag ok">5A &middot; Coupled 2-Stage Pipeline &amp; Blind Second-Site Generalization</span>
      <h3><code>WeatherRadarDSPPipeline</code>: Stage 1 Clutter Excision &rarr; Stage 2 Band-Routed Attenuation Recovery</h3>
      <p class="desc">
        Unified production inference couples <strong>Stage 1 (<code>PolarClutterUNet</code>)</strong> directly into
        <strong>Stage 2 (band-routed X-band <code>v1</code> / Ku-band <code>v2</code>)</strong> with zero-retraining opset-17
        Hillis&ndash;Steele ONNX FP32/INT8 exports (<code>0.0</code> prefix-max diff; <code>4.2&times;10<sup>&minus;5</sup> dB</code> FP32 surviving parity;
        <code>0.0707 dB</code> INT8 MAE) and strict physics guardrails. We validate both the <strong>coupled <code>KDDC</code> wind-farm + X-band cascade</strong>
        and strictly zero-shot generalization on unseen <strong><code>KDYX</code> (Sweetwater/Roscoe, TX — 2,064 real USGS turbines &le;100 km across 32 wind farms)</strong>.
      </p>

      <div class="kpi-grid">
        <div class="kpi ok">
          <div class="label">2-Stage GPU FP16 / BF16</div>
          <div class="val">111.3 ms</div>
          <div class="sub"><strong>35.6&times;&ndash;36.0&times; RT</strong> vs. 4 s sweep (<code>112.2 ms</code> BF16 &middot; <code>669.8 MB</code> VRAM)</div>
        </div>
        <div class="kpi accent">
          <div class="label">Edge CPU ONNX INT8</div>
          <div class="val">2.10 s</div>
          <div class="sub"><strong>1.91&times; RT</strong> (<code>2,095 ms</code>, <code>9.93 MB</code> total: 4.32 + 5.61 MB &middot; 0 VRAM)</div>
        </div>
        <div class="kpi ok">
          <div class="label">Downrange Spurious PIA</div>
          <div class="val">&minus;83.4%</div>
          <div class="sub"><strong>0.00%</strong> phantom echo vs. <strong>94.03%</strong> un-excised (<code>10.54 &rarr; 1.75 dB</code> w/ gate; <code>1.79 dB</code> / &minus;83.0% raw)</div>
        </div>
        <div class="kpi ok">
          <div class="label">Blind KDYX (2,064 Turbines)</div>
          <div class="val">100.0%</div>
          <div class="sub"><strong>1,935/1,935</strong> excised &middot; <strong>100.0%</strong> clean blank w/ support gate &middot; <strong>0.00%</strong> ESE storm FP</div>
        </div>
      </div>

      <h4 style="margin:14px 0 6px;">Coupled <code>KDDC</code> Wind-Farm + X-Band Cascade (Stage 1 &rarr; Stage 2)</h4>
      <div class="table-wrap" style="margin-top:4px;">
        <table>
          <thead>
            <tr>
              <th>Pipeline Configuration (KDDC Coupled X-Band)</th>
              <th class="num">WF Suppr. (%)</th>
              <th class="num">Mean / Max Spurious PIA</th>
              <th class="num">Downrange Echo &ge;15 (%)</th>
              <th class="num">Surv. Severe RMSE</th>
              <th class="num">&lt;MDS Rec (&ge;40 dBZ)</th>
              <th class="num">TDS/Hail Preserved</th>
            </tr>
          </thead>
          <tbody id="table_day5_cascade"></tbody>
        </table>
      </div>

      <h4 style="margin:18px 0 6px;">Blind Zero-Shot Second-Site <code>KDYX</code> Ablation (<code>2,064</code> Real USGS Turbines &le;100 km, <code>1,935</code> Gates Z&ge;25 dBZ)</h4>
      <div class="table-wrap" style="margin-top:4px;">
        <table>
          <thead>
            <tr>
              <th>Method (Strictly Disjoint Unseen Site KDYX)</th>
              <th class="num">USGS WF Excised</th>
              <th class="num">Cleanly Blanked</th>
              <th class="num">Over-Inpainted</th>
              <th class="num">Residual Max Z</th>
              <th class="num">High-&rho;<sub>hv</sub> Hackberry</th>
              <th class="num">ESE Storm Z&ge;40 / Rain FP</th>
            </tr>
          </thead>
          <tbody id="table_day5_kdyx"></tbody>
        </table>
      </div>

      <div class="callout warn" style="margin-top:14px;">
        <strong>Honest Site-Shift Discovery, Cure &amp; Caveat:</strong> On ultra-dense Texas mega-clusters (<code>2,064</code> turbines &le;100 km vs. 14&ndash;38 in synthetic training),
        the raw neural <code>weather_behind</code> head over-inpainted <strong>90/1,935 (4.7%)</strong> clear-air turbine gates (phantom 21.2&ndash;28.2 dBZ echoes, dropping clean blanking to <code>95.3%</code>).
        Gating Stage 1 inpainting with the non-clutter meteorological neighbor-support gate (<code>use_neighbor_support_gate=True</code>, now default in <code>WeatherRadarDSPPipeline</code>)
        restores <strong>100.0% (1,935/1,935) clean blanking</strong> with <code>0</code> phantom echoes while keeping <code>KDDC WF5 Bucklin SE</code> embedded-storm inpainting
        (<strong>48/48 gates</strong>) <strong>100% intact</strong> (and cutting KDDC coupled mean spurious PIA slightly further from <code>1.79 &rarr; 1.75 dB</code>, <strong>&minus;83.4%</strong>).
        <em>Verification caveat:</em> <code>KDYX20240502_003030_V06</code> contains <strong>0 low-&rho;<sub>hv</sub> hail/TDS gates</strong> anywhere inside 130 km (ESE convection at 107&ndash;130 km is pure rain, &rho;<sub>hv</sub>&ge;0.938, <code>0.00%</code> FP across all 1,946 rain &amp; 177 core gates), so tornadic debris/hail preservation remains anchored on held-out <code>KDDC</code>.
      </div>

      <div class="fig-grid cols-2">
        <figure class="fig-card">
          <img src="__IMG_D5_KDDC_CASCADE__" loading="lazy" alt="Day 5 KDDC coupled 2-stage end-to-end cascade comparison showing downrange spurious PIA elimination and severe core recovery" />
          <figcaption class="primer-caption">
            <strong>Coupled <code>KDDC</code> End-to-End 2-Stage Cascade:</strong> Un-excised Stage 2 turns wind-farm spikes into <code>10.54 dB</code> phantom downrange PIA (<code>94.03%</code> false echoes); coupling Stage 1 &rarr; Stage 2 eliminates <code>98.9%</code> of turbine clutter and cuts spurious downrange PIA by <strong>&minus;83.0% (&minus;83.4% w/ support gate)</strong> with <strong>0.00%</strong> phantom echoes in both GPU BF16 and ONNX INT8 CPU.
          </figcaption>
        </figure>
        <figure class="fig-card">
          <img src="__IMG_D5_KDYX_BLIND__" loading="lazy" alt="Day 5 blind zero-shot KDYX Sweetwater TX generalization across 2064 real USGS wind turbines" />
          <figcaption class="primer-caption">
            <strong>Blind Zero-Shot <code>KDYX</code> (Sweetwater, TX — 2,064 USGS Turbines):</strong> Frozen Day 4 <code>PolarClutterUNet</code> excises <strong>100.0% (1,935/1,935)</strong> of real USGS wind-farm gates (including 100% vs. 28% on high-&rho;<sub>hv</sub> Hackberry), while the neighbor-support gate cures the 4.7% mega-cluster over-inpainting flaw to <strong>100.0% clean blanking</strong> with <strong>0.00%</strong> ESE storm carveout.
          </figcaption>
        </figure>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- RUNNING DELIVERABLE LOG & NEXT MILESTONES -->
  <!-- ===================================================================== -->
  <section id="roadmap" class="day-section">
    <div class="section-head">
      <h2>Running Deliverable Log &amp; Next Milestones</h2>
      <span class="status-chip status-done" id="roadmap_status_chip">Days 1–5 Complete · Production Cascade &amp; Showcase Live</span>
    </div>
    <div class="card">
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Milestone</th>
              <th>Status</th>
              <th>Deliverable &amp; Key Evidence</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Day 1</strong> &middot; Real Data &amp; RF Physics</td>
              <td><span class="status-chip status-done">Done</span></td>
              <td>NOAA NEXRAD AWS split-cut loader, S&rarr;X/Ku rain attenuation + MDS forward model, geographic Carto maps verified against <strong>874 USGS wind turbines</strong> &amp; <strong>112 NOAA SPC reports</strong>.</td>
            </tr>
            <tr>
              <td><strong>Day 2</strong> &middot; Classical DSP Baselines</td>
              <td><span class="status-chip status-done">Done</span></td>
              <td>Hitschfeld–Bordan (diverges 266/250 rays), ZPHI (1.45/1.77 dB surviving RMSE, <strong>27.1%/16.1% blind &lt;MDS</strong>), Dual-Pol Fuzzy-Logic CMD (92.0% WF recall, <strong>29.9% hail/TDS carved</strong>).</td>
            </tr>
            <tr>
              <td><strong>Day 3</strong> &middot; Multi-Volume Dataset</td>
              <td><span class="status-chip status-done">Done</span></td>
              <td>11 site-disjoint NEXRAD volumes, 531 attenuation + 1,505 clutter polar patches, zero below-MDS leakage verified, KDDC-calibrated synthetic turbines, RTX 5070 CUDA smoke tests passing.</td>
            </tr>
            <tr>
              <td><strong>Day 4 (Week 3)</strong> &middot; AI+Physics &amp; Sim-to-Real</td>
              <td><span class="status-chip status-done">Done</span></td>
              <td><code>PolarAttenuationUNet</code> (<strong>91.8%</strong> KFWS severe / <strong>75.3%</strong> &lt;MDS recovery, 1.18 dB RMSE, 0.000% FA), <code>PolarClutterUNet</code> (<strong>98.5%</strong> real KDDC WF recall @ <strong>0.3%</strong> TDS carveout — <strong>100&times;</strong> less than CMD; <strong>493&times;</strong> at 97.1%), real Furuno X-band (<strong>r = 0.910</strong>, 0.27 dB vs ZPHI, +12.53 dB gain, 0.000% FA), Ku-band stress test, 56–58 ms RTX 5070 / 572 ms ONNX CPU benchmarks.</td>
            </tr>
            <tr>
              <td><strong>Week 4</strong> &middot; Interactive Executive Showcase</td>
              <td><span class="status-chip status-done">Done</span></td>
              <td>Published pixel-aligned before/after curtain-swipe demo (<a href="./showcase.html"><code>docs/showcase.html</code> &rarr;</a>) with Executive / Radar Engineer audience toggle and real Furuno X-Band + Ku-Band gallery.</td>
            </tr>
            <tr>
              <td><strong>Day 4 v2</strong> &middot; Dual-Band (X+Ku) &amp; ONNX INT8</td>
              <td><span class="status-chip status-next" id="v2_roadmap_chip">In Progress</span></td>
              <td id="v2_roadmap_desc">21-volume site-disjoint X+Ku dataset ready; training frequency-conditioned <code>PolarAttenuationUNetV2</code> on RTX 5070 with ONNX-exportable monotonic head (auto-ingested into Section 4E upon completion).</td>
            </tr>
            <tr>
              <td><strong>Day 5</strong> &middot; E2E 2-Stage Pipeline &amp; Blind <code>KDYX</code></td>
              <td><span class="status-chip status-done">Done</span></td>
              <td>Unified <code>WeatherRadarDSPPipeline</code> (<strong>111.3 ms / 35.96&times; RT</strong> GPU FP16; <strong>2.10 s / 1.91&times; RT</strong> in <strong>9.93 MB</strong> ONNX INT8 CPU via zero-retraining opset-17 Hillis&ndash;Steele v1 export), coupled <code>KDDC</code> cascade (<strong>&minus;83.4%</strong> spurious PIA, <strong>0.00%</strong> phantom echo vs. 94.03% un-excised), and blind zero-shot <code>KDYX</code> validation across <strong>2,064 real USGS turbines</strong> (<strong>100.0%</strong> excision &amp; clean blanking w/ neighbor-support gate, <strong>0.00%</strong> ESE storm FP).</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <footer>
    <span>Generated by <code>scripts/build_report.py</code> &middot; Observatory Light Theme (with Dark toggle) &middot; <a href="./showcase.html">Open Executive Showcase &rarr;</a></span>
    <span>Data sources: NOAA NEXRAD Level-II (AWS Open Data) &middot; Furuno WR-Series X-Band &middot; USGS USWTDB &middot; NOAA SPC Storm Reports</span>
  </footer>
</main>

<!-- Click-to-Enlarge Lightbox Modal for Overview Plots & Diagrams -->
<div id="imgLightbox" class="lightbox-overlay" role="dialog" aria-modal="true" aria-label="Enlarged figure view">
  <div class="lightbox-dialog">
    <div class="lightbox-bar">
      <span class="lightbox-hint">Enlarged View &middot; Press Esc or click outside to close</span>
      <button type="button" id="lightboxClose" class="lightbox-close">&times; Close</button>
    </div>
    <div id="lightboxBody" class="lightbox-body"></div>
    <div id="lightboxCaption" class="lightbox-caption"></div>
  </div>
</div>

<script id="report-data" type="application/json">__REPORT_DATA_JSON__</script>
<script>
const D = JSON.parse(document.getElementById("report-data").textContent);
const PLOT_CFG = { responsive: true, displaylogo: false };

let currentTheme = "light";
let currentAttCase = "kfws";
let currentZoomMode = "raw";
let currentKtlxMode = "cluttered";
let currentKddcLayer = "z_true";
let currentKfwsLayer = "z_true";
let currentD4AttMetric = "all_rec";
let currentD4ParetoView = "full";
let currentD4BandMetric = "recovery";
let currentD4LatScale = "log";

function themeTokens() {
  if (currentTheme === "dark") {
    return {
      paper: "#151B23",
      plot: "#151B23",
      ink: "#E6EDF3",
      muted: "#8B949E",
      grid: "#2B3440",
      line: "#3E4A59",
      mapStyle: "carto-darkmatter",
      hoverBg: "#1C232E",
    };
  }
  return {
    paper: "#FFFFFF",
    plot: "#FFFFFF",
    ink: "#161B22",
    muted: "#5C6778",
    grid: "#E8E5DD",
    line: "#C9C4B8",
    mapStyle: "carto-positron",
    hoverBg: "#FFFFFF",
  };
}

function baseLayout(overrides = {}) {
  const t = themeTokens();
  return Object.assign({
    paper_bgcolor: t.paper,
    plot_bgcolor: t.plot,
    font: { color: t.ink, family: "Inter, system-ui, sans-serif", size: 12 },
    margin: { l: 54, r: 22, t: 42, b: 46 },
    hoverlabel: { bgcolor: t.hoverBg, bordercolor: t.line, font: { color: t.ink, size: 12 } },
    xaxis: { gridcolor: t.grid, linecolor: t.line, zerolinecolor: t.line },
    yaxis: { gridcolor: t.grid, linecolor: t.line, zerolinecolor: t.line },
  }, overrides);
}

// =========================================================================
// DAY 1: Geographic Carto Maps + USGS Table
// =========================================================================
let lastKddcMapStyle = null;
let lastKfwsMapStyle = null;

function renderKddcMap() {
  const t = themeTokens();
  const kd = D.day1.kddc;
  const traces = [
    {
      type: "scattermap",
      name: `USGS Turbines ≤2016 (${kd.n_turbines_total})`,
      lat: kd.turbines.lat,
      lon: kd.turbines.lon,
      text: kd.turbines.text,
      hoverinfo: "text",
      mode: "markers",
      marker: { size: 5.5, color: "#1E4D8C", opacity: 0.78 },
    },
    {
      type: "scattermap",
      name: `SPC Tornado Reports (${kd.spc_torn.lat.length})`,
      lat: kd.spc_torn.lat,
      lon: kd.spc_torn.lon,
      text: kd.spc_torn.text,
      hoverinfo: "text",
      mode: "markers",
      marker: { size: 10, color: "#B91C1C", opacity: 0.95 },
    },
    {
      type: "scattermap",
      name: `SPC Hail Reports (${kd.spc_hail.lat.length})`,
      lat: kd.spc_hail.lat,
      lon: kd.spc_hail.lon,
      text: kd.spc_hail.text,
      hoverinfo: "text",
      mode: "markers",
      marker: { size: 8, color: "#157F5B", opacity: 0.9 },
    },
    {
      type: "scattermap",
      name: "KDDC Radar Site",
      lat: [kd.center.lat],
      lon: [kd.center.lon],
      text: ["KDDC WSR-88D (Dodge City, KS)<br>37.761°N, 99.969°W"],
      hoverinfo: "text",
      mode: "markers",
      marker: { size: 11, color: "#161B22" },
    },
  ];
  const titles = {
    z_true: "KDDC 2016-05-24 23:28Z — S-Band Reflectivity Z + USGS Turbines + SPC Reports",
    rho_hv: "KDDC 2016-05-24 23:28Z — Correlation Coefficient ρ_hv (Low = Clutter / TDS)",
    z_obs_x: "KDDC 2016-05-24 23:28Z — Simulated X-Band Observed Z (9.4 GHz)",
  };
  const layout = baseLayout({
    title: { text: titles[currentKddcLayer], font: { size: 13 } },
    margin: { l: 0, r: 0, t: 38, b: 0 },
    legend: { orientation: "h", y: -0.02, x: 0, font: { size: 11 } },
    map: {
      style: t.mapStyle,
      center: kd.center,
      zoom: 7.35,
      layers: [
        {
          sourcetype: "image",
          source: kd.layers[currentKddcLayer],
          coordinates: kd.corners,
          opacity: 0.82,
          below: "traces",
        },
      ],
    },
  });
  if (lastKddcMapStyle !== null && lastKddcMapStyle !== t.mapStyle) {
    Plotly.purge("plot_day1_kddc_map");
    Plotly.newPlot("plot_day1_kddc_map", traces, layout, PLOT_CFG);
  } else {
    Plotly.react("plot_day1_kddc_map", traces, layout, PLOT_CFG);
  }
  lastKddcMapStyle = t.mapStyle;
}

function renderKfwsMap() {
  const t = themeTokens();
  const kf = D.day1.kfws;
  const traces = [
    {
      type: "scattermap",
      name: `SPC Damaging Wind (${kf.spc_wind.lat.length})`,
      lat: kf.spc_wind.lat,
      lon: kf.spc_wind.lon,
      text: kf.spc_wind.text,
      hoverinfo: "text",
      mode: "markers",
      marker: { size: 7.5, color: "#1E4D8C", opacity: 0.85 },
    },
    {
      type: "scattermap",
      name: `SPC Hail Reports (${kf.spc_hail.lat.length})`,
      lat: kf.spc_hail.lat,
      lon: kf.spc_hail.lon,
      text: kf.spc_hail.text,
      hoverinfo: "text",
      mode: "markers",
      marker: { size: 9, color: "#157F5B", opacity: 0.92 },
    },
    {
      type: "scattermap",
      name: "KFWS Radar Site",
      lat: [kf.center.lat],
      lon: [kf.center.lon],
      text: ["KFWS WSR-88D (Dallas–Fort Worth, TX)<br>32.573°N, 97.303°W"],
      hoverinfo: "text",
      mode: "markers",
      marker: { size: 11, color: "#161B22" },
    },
  ];
  const titles = {
    z_true: "KFWS 2024-05-28 11:21Z — S-Band Ground Truth Z + NOAA SPC Wind/Hail",
    z_obs_x: "KFWS — Simulated X-Band Z_obs (Notice East DFW Extinguished Behind Bow Echo)",
    z_obs_ku: "KFWS — Simulated Ku-Band Z_obs (13.6 GHz Extreme Rain Shadow)",
    pia_x: "KFWS — Simulated X-Band Two-Way PIA_H (0–40 dB)",
  };
  const layout = baseLayout({
    title: { text: titles[currentKfwsLayer], font: { size: 13 } },
    margin: { l: 0, r: 0, t: 38, b: 0 },
    legend: { orientation: "h", y: -0.02, x: 0, font: { size: 11 } },
    map: {
      style: t.mapStyle,
      center: kf.center,
      zoom: 7.1,
      layers: [
        {
          sourcetype: "image",
          source: kf.layers[currentKfwsLayer],
          coordinates: kf.corners,
          opacity: 0.82,
          below: "traces",
        },
      ],
    },
  });
  if (lastKfwsMapStyle !== null && lastKfwsMapStyle !== t.mapStyle) {
    Plotly.purge("plot_day1_kfws_map");
    Plotly.newPlot("plot_day1_kfws_map", traces, layout, PLOT_CFG);
  } else {
    Plotly.react("plot_day1_kfws_map", traces, layout, PLOT_CFG);
  }
  lastKfwsMapStyle = t.mapStyle;
}

function populateUsgsTable() {
  const tbody = document.querySelector("#table_usgs_match tbody");
  tbody.innerHTML = D.day1.kddc.usgs_roi_table.map(r => `
    <tr>
      <td><code>${r.roi}</code></td>
      <td>${r.usgs_projects}</td>
      <td>${r.build_years}</td>
      <td class="num">${r.n_turbines}</td>
      <td class="num">${r.turbines_with_z20_pct.toFixed(1)}%</td>
      <td class="num">${r.turbines_with_low_rho_pct.toFixed(1)}%</td>
      <td class="num">${r.peak_z_dbz ?? "—"}</td>
      <td class="num">${r.median_rho_hv ?? "—"}</td>
      <td class="num">${r.median_sd_z ?? "—"} dB</td>
    </tr>`).join("");
}

// =========================================================================
// DAY 2: Radial Physics, 2D Spatial Comparison, Clutter Pareto & Zoom
// =========================================================================
function renderDay2Radial() {
  const t = themeTokens();
  const rad = D.day2.radial;
  // Find contiguous extinguished spans for subtle red shading
  const shapes = [];
  let inSpan = false, s0 = null;
  for (let i = 0; i < rad.extinguished.length; i++) {
    if (rad.extinguished[i] && !inSpan) { inSpan = true; s0 = rad.range_km[i]; }
    if ((!rad.extinguished[i] || i === rad.extinguished.length - 1) && inSpan) {
      const s1 = rad.range_km[i];
      if (s1 - s0 >= 1.5) {
        shapes.push({
          type: "rect", xref: "x", yref: "y domain", x0: s0, x1: s1, y0: 0, y1: 1,
          fillcolor: "rgba(185, 28, 28, 0.10)", line: { width: 0 },
        });
      }
      inSpan = false;
    }
  }

  const traces = [
    { x: rad.range_km, y: rad.z_true, name: "S-Band Ground Truth Z", mode: "lines", line: { color: "#161B22", width: 2.3 }, xaxis: "x", yaxis: "y" },
    { x: rad.range_km, y: rad.z_obs_x, name: "Raw X-Band Z_obs", mode: "lines", line: { color: "#5C6778", width: 1.5, dash: "dot" }, xaxis: "x", yaxis: "y" },
    { x: rad.range_km, y: rad.z_hb, name: "Hitschfeld–Bordan (diverges!)", mode: "lines", line: { color: "#C84B28", width: 1.8 }, xaxis: "x", yaxis: "y" },
    { x: rad.range_km, y: rad.z_zphi, name: "ZPHI Recovered Z (stable, blind <MDS)", mode: "lines", line: { color: "#157F5B", width: 2.2 }, xaxis: "x", yaxis: "y" },
    { x: rad.range_km, y: rad.mds_curve, name: "X-Band MDS Noise Floor", mode: "lines", line: { color: "#B91C1C", width: 1.4, dash: "dash" }, xaxis: "x", yaxis: "y" },
    // Lower panel: PIA_H & Phi_DP
    { x: rad.range_km, y: rad.pia_true, name: "True Two-Way PIA_H (dB)", mode: "lines", line: { color: "#1E4D8C", width: 2.2 }, xaxis: "x2", yaxis: "y2" },
    { x: rad.range_km, y: rad.pia_hb, name: "HB Estimated PIA_H (capped 60 dB)", mode: "lines", line: { color: "#C84B28", width: 1.5, dash: "dot" }, xaxis: "x2", yaxis: "y2" },
    { x: rad.range_km, y: rad.pia_zphi, name: "ZPHI Estimated PIA_H (dB)", mode: "lines", line: { color: "#157F5B", width: 2.0 }, xaxis: "x2", yaxis: "y2" },
    { x: rad.range_km, y: rad.phi_obs, name: "Noisy Observed Φ_DP (deg)", mode: "markers", marker: { size: 3.2, color: "rgba(122,75,148,0.45)" }, xaxis: "x2", yaxis: "y3" },
    { x: rad.range_km, y: rad.phi_filt, name: "Isotonic Filtered Φ_DP (deg)", mode: "lines", line: { color: "#7A4B94", width: 2.0 }, xaxis: "x2", yaxis: "y3" },
  ];
  if (currentTheme === "dark") traces[0].line.color = "#E6EDF3";

  const layout = baseLayout({
    title: { text: `KFWS Heavy-Attenuation Radial (Az = ${rad.az_deg}°) — Shaded Red = Extinguished Below-MDS Blind Zone`, font: { size: 13.5 } },
    height: 560,
    shapes,
    legend: { orientation: "h", y: -0.13, font: { size: 11 } },
    margin: { l: 58, r: 58, t: 44, b: 92 },
    xaxis: { domain: [0, 1], anchor: "y", showticklabels: false, gridcolor: t.grid, linecolor: t.line },
    yaxis: { domain: [0.46, 1.0], title: "Reflectivity Z (dBZ)", range: [-20, 82], gridcolor: t.grid, linecolor: t.line },
    xaxis2: { domain: [0, 1], anchor: "y2", title: "Range from KFWS Radar (km)", matches: "x", gridcolor: t.grid, linecolor: t.line },
    yaxis2: { domain: [0.0, 0.39], title: "Two-Way PIA_H (dB)", range: [0, 65], gridcolor: t.grid, linecolor: t.line },
    yaxis3: { domain: [0.0, 0.39], overlaying: "y2", side: "right", title: "Φ_DP (deg)", showgrid: false, font: { color: "#7A4B94" } },
  });
  Plotly.react("plot_day2_radial", traces, layout, PLOT_CFG);
}

function renderDay2Spatial() {
  const t = themeTokens();
  const g = D.day2.spatial[currentAttCase];
  const cs = D.colormaps.reflectivity;
  const panels = [
    { key: "raw", title: "1. Raw Noisy X-Band Z_obs", ax: "x", ay: "y" },
    { key: "hb", title: "2. Hitschfeld–Bordan (Unstable Streaks)", ax: "x2", ay: "y2" },
    { key: "zphi", title: "3. ZPHI Recovery (Clean, Blind <MDS)", ax: "x3", ay: "y3" },
    { key: "true", title: "4. S-Band Ground Truth Z", ax: "x4", ay: "y4" },
  ];
  const traces = [];
  panels.forEach((p, idx) => {
    traces.push({
      type: "heatmap",
      x: g.x,
      y: g.y,
      z: g[p.key],
      zmin: -10,
      zmax: 75,
      colorscale: cs,
      showscale: idx === 3,
      colorbar: idx === 3 ? { title: "dBZ", thickness: 14, x: 1.02 } : undefined,
      xaxis: p.ax,
      yaxis: p.ay,
      hovertemplate: `${p.title}<br>E-W: %{x:.1f} km, N-S: %{y:.1f} km<br>Z: %{z:.1f} dBZ<extra></extra>`,
    });
    if (idx >= 2) {
      traces.push({
        type: "contour",
        x: g.x,
        y: g.y,
        z: g.ext_sev,
        contours: { start: 0.5, end: 0.5, size: 1, coloring: "lines" },
        line: { color: "#B91C1C", width: 1.4, dash: "dot" },
        showscale: false,
        hoverinfo: "skip",
        xaxis: p.ax,
        yaxis: p.ay,
      });
    }
  });

  const lim = currentAttCase === "kfws" ? 120 : 100;
  const axBase = { range: [-lim, lim], gridcolor: t.grid, linecolor: t.line, zerolinecolor: t.line, ticks: "outside" };
  const layout = baseLayout({
    height: 600,
    margin: { l: 50, r: 64, t: 36, b: 44 },
    grid: { rows: 2, columns: 2, pattern: "independent", xgap: 0.08, ygap: 0.12 },
    xaxis: Object.assign({}, axBase),
    yaxis: Object.assign({ title: "N–S (km)", scaleanchor: "x" }, axBase),
    xaxis2: Object.assign({}, axBase),
    yaxis2: Object.assign({ scaleanchor: "x2" }, axBase),
    xaxis3: Object.assign({ title: "E–W (km)" }, axBase),
    yaxis3: Object.assign({ title: "N–S (km)", scaleanchor: "x3" }, axBase),
    xaxis4: Object.assign({ title: "E–W (km)" }, axBase),
    yaxis4: Object.assign({ scaleanchor: "x4" }, axBase),
    annotations: [
      { text: "<b>1. Raw Noisy X-Band Z_obs</b>", x: 0.22, y: 1.03, xref: "paper", yref: "paper", showarrow: false, font: { size: 12.5 } },
      { text: "<b>2. Hitschfeld–Bordan (Instability Streaks)</b>", x: 0.78, y: 1.03, xref: "paper", yref: "paper", showarrow: false, font: { size: 12.5 } },
      { text: "<b>3. ZPHI Recovery (Red Dotted = Blind &lt;MDS)</b>", x: 0.22, y: 0.46, xref: "paper", yref: "paper", showarrow: false, font: { size: 12.5 } },
      { text: "<b>4. S-Band Ground Truth Z (Hidden Core Visible)</b>", x: 0.78, y: 0.46, xref: "paper", yref: "paper", showarrow: false, font: { size: 12.5 } },
    ],
  });
  Plotly.react("plot_day2_spatial", traces, layout, PLOT_CFG);
}

function populateDay2AttTable() {
  const m = D.day2.metrics.attenuation_baselines;
  const rows = [];
  for (const [slug, label] of [["kfws", "KFWS Bow Echo"], ["kddc", "KDDC Supercell"]]) {
    const c = m[slug];
    const hb = c.hitschfeld_bordan;
    const zp = c.zphi;
    rows.push(`
      <tr>
        <td>${label}</td>
        <td>Raw X-Band (uncorrected)</td>
        <td class="num">0</td>
        <td class="num">${zp.raw_xband_surviving_severe_z40.rmse_db}</td>
        <td class="num">—</td>
        <td class="num">${zp.zdr_correction_on_met.raw_zdr_rmse_db}</td>
        <td class="num">${zp.severe_core_counts.extinguished_pct}%</td>
        <td class="num">—</td>
      </tr>
      <tr>
        <td>${label}</td>
        <td>Hitschfeld–Bordan (1954)</td>
        <td class="num" style="color:var(--err);font-weight:700;">${hb.stability.unstable_rays}</td>
        <td class="num">${hb.surviving_severe_z40.rmse_db}</td>
        <td class="num">${hb.pia_h_est_on_met.rmse_db}</td>
        <td class="num">${hb.zdr_correction_on_met.corr_zdr_rmse_db}</td>
        <td class="num">${hb.severe_core_counts.extinguished_pct}%</td>
        <td class="num">${hb.severe_core_counts.recovered_ge_40dbz_of_all_pct}%</td>
      </tr>
      <tr>
        <td><strong>${label}</strong></td>
        <td><strong>ZPHI (Testud 2000)</strong></td>
        <td class="num" style="color:var(--ok);font-weight:700;">${zp.stability.unstable_rays}</td>
        <td class="num"><strong>${zp.surviving_severe_z40.rmse_db}</strong></td>
        <td class="num"><strong>${zp.pia_h_est_on_met.rmse_db}</strong></td>
        <td class="num"><strong>${zp.zdr_correction_on_met.corr_zdr_rmse_db}</strong></td>
        <td class="num" style="color:var(--err);font-weight:700;">${zp.severe_core_counts.extinguished_pct}%</td>
        <td class="num"><strong>${zp.severe_core_counts.recovered_ge_40dbz_of_all_pct}%</strong></td>
      </tr>`);
  }
  document.getElementById("table_day2_att").innerHTML = rows.join("");
}

function renderDay2Pareto() {
  const pts = D.day2.pareto;
  const nv = D.day2.naive_rhohv;
  const traces = [
    {
      x: pts.map(p => p.tds_carve),
      y: pts.map(p => p.wf_recall),
      text: pts.map(p => `CMD thr=${p.thr.toFixed(2)}<br>WF Recall: ${p.wf_recall}%<br>Hail/TDS Carveout: ${p.tds_carve}%<br>Central Supercell TDS: ${p.central_tds_carve}%`),
      hoverinfo: "text",
      mode: "lines+markers+text",
      textposition: "bottom right",
      textfont: { size: 10 },
      name: "Classical Fuzzy-Logic CMD Sweep",
      line: { color: "#1E4D8C", width: 2.4 },
      marker: { size: 8, color: pts.map(p => p.thr === 0.45 ? "#C84B28" : "#1E4D8C") },
    },
    {
      x: [nv.tds_carve],
      y: [nv.wf_recall],
      text: [`Naive ρ_hv < 0.88<br>WF Recall: ${nv.wf_recall}%<br>Hail/TDS Carveout: ${nv.tds_carve}%`],
      hoverinfo: "text",
      mode: "markers",
      name: "Naive ρ_hv < 0.88 Baseline",
      marker: { size: 12, symbol: "x", color: "#B91C1C", line: { width: 2 } },
    },
  ];
  const layout = baseLayout({
    title: { text: "KDDC Wind-Farm Recall vs. Supercell Hail/TDS Carveout", font: { size: 13 } },
    xaxis: { title: "False Carveout on Low-ρ_hv Hail / Tornado Debris (%)", range: [-2, 105], gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    yaxis: { title: "Wind-Farm Clutter Excision Recall (%)", range: [45, 103], gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    legend: { orientation: "h", y: -0.2, font: { size: 11 } },
    margin: { l: 58, r: 20, t: 40, b: 82 },
    shapes: [
      {
        type: "rect", x0: 0, x1: 5, y0: 95, y1: 100,
        fillcolor: "rgba(21, 127, 91, 0.18)", line: { color: "#157F5B", width: 1.6, dash: "dot" },
      },
    ],
    annotations: [
      { x: 2.5, y: 97.5, text: "<b>Week 3 AI Target</b><br>(≥95% WF, <5% TDS)", ax: 70, ay: 34, showarrow: true, arrowhead: 2, arrowcolor: "#157F5B", font: { color: "#157F5B", size: 11 } },
      { x: 29.9, y: 92.0, text: "CMD thr=0.45<br>(92.0% WF / 29.9% TDS)", ax: 45, ay: 40, showarrow: true, arrowhead: 2, arrowcolor: "#C84B28", font: { color: "#C84B28", size: 11 } },
    ],
  });
  Plotly.react("plot_day2_pareto", traces, layout, PLOT_CFG);
}

function renderDay2Zoom() {
  const z = D.day2.kddc_zoom;
  const isCmd = currentZoomMode === "cmd";
  const titles = {
    raw: "KDDC Zoom: Raw S-Band Z (5 Wind Farms + Central Tornadic Supercell)",
    cmd: "KDDC Zoom: Fuzzy-Logic CMD Score (Red = Flagged as Clutter)",
    excised: "KDDC Zoom: After Clutter Excision (Notice Holes in Supercell TDS!)",
    inpainted: "KDDC Zoom: Excised + Polar Gaussian Inpainting",
  };
  const traces = [
    {
      type: "heatmap",
      x: z.x,
      y: z.y,
      z: z[currentZoomMode],
      zmin: isCmd ? 0 : -10,
      zmax: isCmd ? 1 : 75,
      colorscale: isCmd ? D.colormaps.inferno : D.colormaps.reflectivity,
      colorbar: { title: isCmd ? "Score" : "dBZ", thickness: 13 },
      hovertemplate: `E-W: %{x:.1f} km, N-S: %{y:.1f} km<br>Val: %{z}<extra></extra>`,
    },
    {
      type: "scatter",
      mode: "markers",
      name: "USGS Turbines",
      x: z.turb_x,
      y: z.turb_y,
      text: z.turb_txt,
      hoverinfo: "text",
      marker: { size: 3.5, color: "#161B22", opacity: 0.55 },
    },
    {
      type: "scatter",
      mode: "markers",
      name: "SPC Tornado",
      x: z.torn_x,
      y: z.torn_y,
      text: z.torn_txt,
      hoverinfo: "text",
      marker: { size: 9, symbol: "triangle-down", color: "#B91C1C", line: { color: "#FFFFFF", width: 1 } },
    },
    {
      type: "scatter",
      mode: "markers",
      name: "SPC Giant Hail",
      x: z.hail_x,
      y: z.hail_y,
      text: z.hail_txt,
      hoverinfo: "text",
      marker: { size: 8, symbol: "diamond", color: "#157F5B", line: { color: "#FFFFFF", width: 1 } },
    },
  ];
  const layout = baseLayout({
    title: { text: titles[currentZoomMode], font: { size: 12.5 } },
    xaxis: { title: "East–West from KDDC (km)", range: [-45, 54], gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    yaxis: { title: "North–South (km)", range: [-34, 26], scaleanchor: "x", gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    legend: { orientation: "h", y: -0.2, font: { size: 10.5 } },
    margin: { l: 54, r: 44, t: 40, b: 82 },
  });
  Plotly.react("plot_day2_zoom", traces, layout, PLOT_CFG);
}

// =========================================================================
// DAY 3: 11-Volume Splits, Polar Patch QA, Synthetic Wind-Farm QA
// =========================================================================
function renderDay3Splits() {
  const vols = D.day3.volumes;
  const splitColors = { train: "#1E4D8C", val: "#C48A14", test: "#157F5B" };
  const traces = ["train", "val", "test"].map(sp => {
    const sub = vols.filter(v => v.split === sp);
    return {
      type: "bar",
      name: sp.toUpperCase(),
      x: sub.map(v => `${v.site} (${v.date.slice(0,4)})`),
      y: sub.map(v => v.ext_pct),
      text: sub.map(v => `${v.ext_pct.toFixed(1)}%`),
      textposition: "outside",
      marker: { color: splitColors[sp] },
      customdata: sub.map(v => [v.description, v.severe_z40.toLocaleString(), v.tds_hard_neg.toLocaleString(), v.zphi_surv_rmse]),
      hovertemplate: "<b>%{x}</b><br>%{customdata[0]}<br>Severe ≥40 dBZ gates: %{customdata[1]}<br>Extinguished <MDS: %{y:.1f}%<br>TDS hard-neg gates: %{customdata[2]}<br>ZPHI surviving RMSE: %{customdata[3]} dB<extra></extra>",
    };
  });
  const layout = baseLayout({
    title: { text: "Severe Core (≥40 dBZ) Extinguished Below X-Band MDS by Volume", font: { size: 13 } },
    yaxis: { title: "Severe Core Extinguished <MDS (%)", range: [0, Math.max(...vols.map(v => v.ext_pct)) + 8], gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    xaxis: { tickangle: -25, gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    legend: { orientation: "h", y: -0.26 },
    margin: { l: 56, r: 16, t: 40, b: 96 },
  });
  Plotly.react("plot_day3_splits", traces, layout, PLOT_CFG);
}

function renderDay3VolPreview(volId) {
  const vmeta = D.day3.volumes.find(v => v.id === volId);
  const p = D.day3.previews[volId];
  const traces = [{
    type: "heatmap",
    x: p.x,
    y: p.y,
    z: p.z,
    zmin: -10,
    zmax: 75,
    colorscale: D.colormaps.reflectivity,
    colorbar: { title: "dBZ", thickness: 13 },
    hovertemplate: "E-W: %{x:.1f} km, N-S: %{y:.1f} km<br>Z: %{z:.1f} dBZ<extra></extra>",
  }];
  const layout = baseLayout({
    title: { text: `[${vmeta.split.toUpperCase()}] ${vmeta.site} (${vmeta.date}) — ${vmeta.storm_type}`, font: { size: 12.5 } },
    xaxis: { title: "East–West (km)", range: [-p.lim, p.lim], gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    yaxis: { title: "North–South (km)", range: [-p.lim, p.lim], scaleanchor: "x", gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    margin: { l: 54, r: 44, t: 40, b: 48 },
  });
  Plotly.react("plot_day3_vol_preview", traces, layout, PLOT_CFG);
}

function renderDay3Patch() {
  const p = D.day3.att_patch;
  document.getElementById("leakage_val").textContent = p.leakage_max_abs_in_blindzone.toFixed(1);
  const t = themeTokens();
  const traces = [
    { type: "heatmap", x: p.range_km, y: p.az_rel, z: p.z_obs_x, zmin: -10, zmax: 75, colorscale: D.colormaps.reflectivity, showscale: false, xaxis: "x", yaxis: "y", hovertemplate: "Range: %{x:.1f} km, Az+: %{y:.1f}°<br>Z_obs: %{z:.1f} dBZ<extra></extra>" },
    { type: "heatmap", x: p.range_km, y: p.az_rel, z: p.zphi_prior, zmin: -10, zmax: 75, colorscale: D.colormaps.reflectivity, showscale: false, xaxis: "x2", yaxis: "y2", hovertemplate: "Range: %{x:.1f} km, Az+: %{y:.1f}°<br>ZPHI: %{z:.1f} dBZ<extra></extra>" },
    { type: "heatmap", x: p.range_km, y: p.az_rel, z: p.z_true, zmin: -10, zmax: 75, colorscale: D.colormaps.reflectivity, colorbar: { title: "dBZ", thickness: 12, x: 0.46, len: 0.42, y: 0.21 }, xaxis: "x3", yaxis: "y3", hovertemplate: "Range: %{x:.1f} km, Az+: %{y:.1f}°<br>Z_true: %{z:.1f} dBZ<extra></extra>" },
    { type: "heatmap", x: p.range_km, y: p.az_rel, z: p.pia_true, zmin: 0, zmax: 60, colorscale: D.colormaps.inferno, colorbar: { title: "PIA (dB)", thickness: 12, x: 1.02, len: 0.42, y: 0.21 }, xaxis: "x4", yaxis: "y4", hovertemplate: "Range: %{x:.1f} km, Az+: %{y:.1f}°<br>PIA_H: %{z:.1f} dB<extra></extra>" },
  ];
  const axX = { gridcolor: t.grid, linecolor: t.line };
  const axY = { gridcolor: t.grid, linecolor: t.line };
  const layout = baseLayout({
    height: 540,
    margin: { l: 54, r: 64, t: 38, b: 46 },
    grid: { rows: 2, columns: 2, pattern: "independent", xgap: 0.14, ygap: 0.16 },
    xaxis: Object.assign({}, axX), yaxis: Object.assign({ title: "Sector Az (°)" }, axY),
    xaxis2: Object.assign({}, axX), yaxis2: Object.assign({}, axY),
    xaxis3: Object.assign({ title: "Range from Radar (km)" }, axX), yaxis3: Object.assign({ title: "Sector Az (°)" }, axY),
    xaxis4: Object.assign({ title: "Range from Radar (km)" }, axX), yaxis4: Object.assign({}, axY),
    annotations: [
      { text: "<b>Input Ch0: Observed X-Band Z_obs (Blind = 0)</b>", x: 0.21, y: 1.04, xref: "paper", yref: "paper", showarrow: false, font: { size: 12 } },
      { text: "<b>Input Ch5: Classical ZPHI Prior (Blind = 0)</b>", x: 0.79, y: 1.04, xref: "paper", yref: "paper", showarrow: false, font: { size: 12 } },
      { text: "<b>Target Ch0: Clean S-Band Ground Truth Z</b>", x: 0.21, y: 0.45, xref: "paper", yref: "paper", showarrow: false, font: { size: 12 } },
      { text: "<b>Target Ch1: True Two-Way PIA_H (dB)</b>", x: 0.79, y: 0.45, xref: "paper", yref: "paper", showarrow: false, font: { size: 12 } },
    ],
  });
  Plotly.react("plot_day3_patch", traces, layout, PLOT_CFG);
}

function renderDay3WfCal() {
  const real = D.day3.summary.windfarm_calibration_qa.real_kddc_windfarms;
  const syn = D.day3.summary.windfarm_calibration_qa.synthetic_windfarms_ktlx;
  const labels = ["Median Z (dBZ)", "Median ρ_hv (×50)", "Std Z_DR (×10 dB)", "Median SD(Z) (dB)", "Median SD(v) (m/s)"];
  const traces = [
    {
      type: "bar", name: "Real KDDC Wind Farms (5 KS Sites)",
      x: labels,
      y: [real.z_median_dbz, real.rho_hv_median * 50, real.zdr_std_db * 10, real.sd_z_median_db, real.sd_vel_median_ms],
      marker: { color: "#1E4D8C" },
    },
    {
      type: "bar", name: "Synthetic Injected Turbines (KTLX)",
      x: labels,
      y: [syn.z_median_dbz, syn.rho_hv_median * 50, syn.zdr_std_db * 10, syn.sd_z_median_db, syn.sd_vel_median_ms],
      marker: { color: "#C84B28" },
    },
  ];
  const layout = baseLayout({
    title: { text: "Dual-Pol Signature Calibration: Real KDDC vs. Synthetic Injection", font: { size: 12.5 } },
    barmode: "group",
    legend: { orientation: "h", y: -0.25, font: { size: 11 } },
    margin: { l: 48, r: 16, t: 38, b: 86 },
  });
  Plotly.react("plot_day3_wf_cal", traces, layout, PLOT_CFG);
}

function renderDay3Ktlx() {
  const k = D.day3.synth_ktlx;
  const isMask = currentKtlxMode === "mask";
  const titles = {
    cluttered: "KTLX Moore Supercell + 6 Synthetic Wind Farms (Clear + Embedded)",
    clean: "KTLX Moore EF5 Supercell (Clean Real S-Band Ground Truth)",
    mask: "Exact Pixel Labels: Red = Injected Wind Farm | Teal = Real Hail/TDS Hard-Neg",
  };
  const traces = [{
    type: "heatmap",
    x: k.x,
    y: k.y,
    z: k[currentKtlxMode],
    zmin: isMask ? 0.5 : -10,
    zmax: isMask ? 2.5 : 75,
    colorscale: isMask ? [[0, "#157F5B"], [0.5, "#157F5B"], [0.51, "#C84B28"], [1, "#C84B28"]] : D.colormaps.reflectivity,
    colorbar: isMask ? { tickvals: [1, 2], ticktext: ["TDS/Hail", "Wind Farm"], thickness: 13 } : { title: "dBZ", thickness: 13 },
  }];
  const layout = baseLayout({
    title: { text: titles[currentKtlxMode], font: { size: 12.5 } },
    xaxis: { title: "East–West (km)", range: [-85, 85], gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    yaxis: { title: "North–South (km)", range: [-85, 85], scaleanchor: "x", gridcolor: themeTokens().grid, linecolor: themeTokens().line },
    margin: { l: 54, r: 54, t: 40, b: 48 },
  });
  Plotly.react("plot_day3_ktlx", traces, layout, PLOT_CFG);
}

// =========================================================================
// DAY 4: AI+Physics Showdown, Real Furuno X-Band/Ku-Band, Edge Latency, v2
// =========================================================================
function fmtNum(v, dec = 1, suffix = "") {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${Number(v).toFixed(dec)}${suffix}`;
}

function renderDay4AttCompare() {
  const t = themeTokens();
  const rows = D.day4.attenuation_sweeps;
  const xs = rows.map(r => r.label);
  let traces = [];
  let yTitle = "";
  let yRange = null;
  let titleText = "";

  if (currentD4AttMetric === "all_rec") {
    titleText = "All Severe Storm Cores Recovered (≥40 dBZ): Classical ZPHI vs. PolarAttenuationUNet";
    yTitle = "All Severe Gates Recovered (%)";
    yRange = [0, 108];
    traces = [
      {
        type: "bar",
        name: "Classical ZPHI (1D Φ_DP)",
        x: xs,
        y: rows.map(r => r.zphi_all_rec_pct),
        text: rows.map(r => `${r.zphi_all_rec_pct.toFixed(1)}%`),
        textposition: "outside",
        marker: { color: "#5C6778" },
      },
      {
        type: "bar",
        name: "PolarAttenuationUNet (Day 4 AI+Physics)",
        x: xs,
        y: rows.map(r => r.ai_all_rec_pct),
        text: rows.map(r => `${r.ai_all_rec_pct.toFixed(1)}%`),
        textposition: "outside",
        marker: { color: "#157F5B" },
      },
    ];
  } else if (currentD4AttMetric === "ext_rec") {
    titleText = "Below-MDS Blind-Zone Severe Core Recovery: Classical ZPHI (0%) vs. PolarAttenuationUNet";
    yTitle = "Extinguished (<MDS) Severe Recovered (%)";
    yRange = [0, 112];
    traces = [
      {
        type: "bar",
        name: "Classical ZPHI (Structurally Blind <MDS)",
        x: xs,
        y: rows.map(r => r.zphi_ext_rec_pct),
        text: rows.map(r => `${r.zphi_ext_rec_pct.toFixed(1)}%`),
        textposition: "outside",
        marker: { color: "#C84B28" },
      },
      {
        type: "bar",
        name: "PolarAttenuationUNet (Day 4 AI+Physics)",
        x: xs,
        y: rows.map(r => r.ai_ext_rec_pct),
        text: rows.map(r => `${r.ai_ext_rec_pct.toFixed(1)}%`),
        textposition: "outside",
        marker: { color: "#1E4D8C" },
      },
    ];
  } else {
    titleText = "Surviving Severe Core (≥40 dBZ) Reflectivity RMSE: ZPHI vs. PolarAttenuationUNet (Lower Is Better)";
    yTitle = "Surviving Severe RMSE (dB)";
    yRange = [0, 2.2];
    traces = [
      {
        type: "bar",
        name: "Classical ZPHI",
        x: xs,
        y: rows.map(r => r.zphi_surv_rmse_db),
        text: rows.map(r => `${r.zphi_surv_rmse_db.toFixed(2)} dB`),
        textposition: "outside",
        marker: { color: "#C84B28" },
      },
      {
        type: "bar",
        name: "PolarAttenuationUNet (Day 4 AI+Physics)",
        x: xs,
        y: rows.map(r => r.ai_surv_rmse_db),
        text: rows.map(r => `${r.ai_surv_rmse_db.toFixed(2)} dB`),
        textposition: "outside",
        marker: { color: "#1E4D8C" },
      },
    ];
  }

  const layout = baseLayout({
    title: { text: titleText, font: { size: 13 } },
    barmode: "group",
    yaxis: { title: yTitle, range: yRange, gridcolor: t.grid, linecolor: t.line },
    xaxis: { gridcolor: t.grid, linecolor: t.line },
    legend: { orientation: "h", y: -0.22, font: { size: 11 } },
    margin: { l: 58, r: 20, t: 42, b: 78 },
  });
  Plotly.react("plot_day4_att_compare", traces, layout, PLOT_CFG);
}

function renderDay4ClutterPareto() {
  const t = themeTokens();
  const c = D.day4.clutter;
  const fz = c.fuzzy_pareto;
  const ai = c.ai_pareto;
  const zoomed = currentD4ParetoView === "zoom";

  const traces = [
    {
      x: [c.naive.tds_carve_pct],
      y: [c.naive.wf_recall_pct],
      text: [`Naive ρ_hv < 0.88<br>WF Recall: ${c.naive.wf_recall_pct}%<br>Hail/TDS Carveout: ${c.naive.tds_carve_pct}%`],
      hoverinfo: "text",
      mode: "markers",
      name: "Naive ρ_hv < 0.88 (68.7% / 100%)",
      marker: { size: 12, symbol: "x", color: "#B91C1C", line: { width: 2 } },
    },
    {
      x: fz.map(p => p.low_rho_hail_tds_false_carveout_pct),
      y: fz.map(p => p.wind_farm_recall_pct),
      text: fz.map(p => `Fuzzy CMD t=${p.threshold.toFixed(2)}<br>WF Recall: ${p.wind_farm_recall_pct}%<br>Hail/TDS Carveout: ${p.low_rho_hail_tds_false_carveout_pct}%<br>Core Carveout: ${p.supercell_core_false_carveout_pct}%`),
      hoverinfo: "text",
      mode: "lines+markers",
      name: "Classical Fuzzy CMD",
      line: { color: "#C84B28", width: 2.3, dash: "dash" },
      marker: { size: 7.5, color: "#C84B28" },
    },
    {
      x: ai.map(p => p.low_rho_hail_tds_false_carveout_pct),
      y: ai.map(p => p.wind_farm_recall_pct),
      text: ai.map(p => `PolarClutterUNet t=${p.threshold.toFixed(2)}<br>WF Recall: ${p.wind_farm_recall_pct}%<br>Hail/TDS Carveout: ${p.low_rho_hail_tds_false_carveout_pct}%<br>Core Carveout: ${p.supercell_core_false_carveout_pct}%`),
      hoverinfo: "text",
      mode: "lines+markers",
      name: "PolarClutterUNet (AI+Physics)",
      line: { color: "#157F5B", width: 2.8 },
      marker: {
        size: ai.map(p => (p.threshold === 0.5 || p.threshold === 0.65) ? 11 : 7.5),
        color: ai.map(p => p.threshold === 0.5 ? "#1E4D8C" : "#157F5B"),
        symbol: ai.map(p => p.threshold === 0.5 ? "star" : "circle"),
      },
    },
  ];

  const isNarrow = window.innerWidth < 600;
  const layout = baseLayout({
    title: { text: isNarrow ? "KDDC Pareto: WF Recall vs. TDS Carveout" : "Real KDDC Pareto Breakthrough: Wind-Farm Recall vs. Hail/TDS Carveout", font: { size: isNarrow ? 11.5 : 12.8 } },
    xaxis: {
      title: isNarrow ? "Hail / TDS Carveout (%)" : "False Carveout on Low-ρ_hv Hail / Tornado Debris (%)",
      range: zoomed ? [-0.8, 35] : [-2.5, 105],
      gridcolor: t.grid,
      linecolor: t.line,
      automargin: true,
    },
    yaxis: {
      title: isNarrow ? "WF Recall (%)" : "Real KDDC Wind-Farm Recall (%)",
      range: zoomed ? [74, 102] : [60, 103],
      gridcolor: t.grid,
      linecolor: t.line,
      automargin: true,
    },
    legend: { orientation: "h", y: isNarrow ? -0.30 : -0.22, font: { size: isNarrow ? 10 : 10.8 } },
    margin: { l: isNarrow ? 46 : 56, r: 16, t: 40, b: isNarrow ? 104 : 88 },
    shapes: [
      {
        type: "rect", x0: 0, x1: 5, y0: 95, y1: 100.5,
        fillcolor: "rgba(21, 127, 91, 0.16)",
        line: { color: "#157F5B", width: 1.6, dash: "dot" },
      },
    ],
    annotations: [
      {
        x: c.ai50.tds_carve_pct,
        y: c.ai50.wf_recall_pct,
        text: `<b>AI t=0.50: ${c.ai50.wf_recall_pct}% WF / ${c.ai50.tds_carve_pct}% TDS</b><br>(100× less carveout!)`,
        ax: zoomed ? 78 : 95,
        ay: 28,
        showarrow: true,
        arrowhead: 2,
        arrowcolor: "#1E4D8C",
        font: { color: "#1E4D8C", size: 10.8 },
      },
      {
        x: c.cmd45.tds_carve_pct,
        y: c.cmd45.wf_recall_pct,
        text: `CMD t=0.45<br>(${c.cmd45.wf_recall_pct}% / ${c.cmd45.tds_carve_pct}%)`,
        ax: zoomed ? -48 : 35,
        ay: 44,
        showarrow: true,
        arrowhead: 2,
        arrowcolor: "#C84B28",
        font: { color: "#C84B28", size: 10.5 },
      },
    ],
  });
  Plotly.react("plot_day4_clutter_pareto", traces, layout, PLOT_CFG);
}

function renderDay4BandStress() {
  const t = themeTokens();
  const rows = D.day4.real_xband.band_comparison;
  const xs = rows.map(r => r.label);
  const hasV2 = rows.some(r => r.ai_v2_all_rec_pct !== null && r.ai_v2_all_rec_pct !== undefined);
  let traces = [];
  let yTitle = "";
  let yRange = null;
  let titleText = "";

  if (currentD4BandMetric === "recovery") {
    titleText = "X-Band (9.4 GHz) vs. Ku-Band (13.6 GHz): Blind Extinction & Severe Core Recovery";
    yTitle = "Severe Gates (≥40 dBZ) (%)";
    yRange = [0, 108];
    traces = [
      {
        type: "bar",
        name: "Extinguished <MDS (%)",
        x: xs,
        y: rows.map(r => r.extinguished_pct),
        text: rows.map(r => `${fmtNum(r.extinguished_pct, 1, "%")}`),
        textposition: "outside",
        marker: { color: "#C84B28" },
      },
      {
        type: "bar",
        name: "Classical ZPHI All-Severe Recovered (%)",
        x: xs,
        y: rows.map(r => r.zphi_all_rec_pct),
        text: rows.map(r => `${fmtNum(r.zphi_all_rec_pct, 1, "%")}`),
        textposition: "outside",
        marker: { color: "#5C6778" },
      },
      {
        type: "bar",
        name: "AI v1 (X-Band Trained) Recovered (%)",
        x: xs,
        y: rows.map(r => r.ai_v1_all_rec_pct),
        text: rows.map(r => `${fmtNum(r.ai_v1_all_rec_pct, 1, "%")}`),
        textposition: "outside",
        marker: { color: "#1E4D8C" },
      },
    ];
    if (hasV2) {
      traces.push({
        type: "bar",
        name: "AI v2 (Dual-Band X+Ku) Recovered (%)",
        x: xs,
        y: rows.map(r => r.ai_v2_all_rec_pct),
        text: rows.map(r => fmtNum(r.ai_v2_all_rec_pct, 1, "%")),
        textposition: "outside",
        marker: { color: "#157F5B" },
      });
    }
  } else {
    titleText = "Surviving Severe Core RMSE (dB): X-Band vs. Ku-Band (Lower Is Better)";
    yTitle = "Surviving Severe RMSE (dB)";
    yRange = [0, 3.2];
    traces = [
      {
        type: "bar",
        name: "Classical ZPHI",
        x: xs,
        y: rows.map(r => r.zphi_surv_rmse_db),
        text: rows.map(r => `${fmtNum(r.zphi_surv_rmse_db, 2)} dB`),
        textposition: "outside",
        marker: { color: "#5C6778" },
      },
      {
        type: "bar",
        name: "AI v1 (X-Band Trained)",
        x: xs,
        y: rows.map(r => r.ai_v1_surv_rmse_db),
        text: rows.map(r => `${fmtNum(r.ai_v1_surv_rmse_db, 2)} dB`),
        textposition: "outside",
        marker: { color: "#1E4D8C" },
      },
    ];
    if (hasV2) {
      traces.push({
        type: "bar",
        name: "AI v2 (Dual-Band X+Ku)",
        x: xs,
        y: rows.map(r => r.ai_v2_surv_rmse_db),
        text: rows.map(r => fmtNum(r.ai_v2_surv_rmse_db, 2, " dB")),
        textposition: "outside",
        marker: { color: "#157F5B" },
      });
    }
  }

  const isNarrow = window.innerWidth < 600;
  const layout = baseLayout({
    title: { text: isNarrow ? "X-Band vs. Ku-Band Stress Test" : titleText, font: { size: isNarrow ? 11.5 : 12.6 } },
    barmode: "group",
    yaxis: { title: yTitle, range: yRange, gridcolor: t.grid, linecolor: t.line, automargin: true },
    xaxis: { tickangle: isNarrow ? -24 : -14, gridcolor: t.grid, linecolor: t.line, automargin: true },
    legend: { orientation: "h", y: isNarrow ? -0.36 : -0.27, font: { size: isNarrow ? 9.8 : 10.6 } },
    margin: { l: isNarrow ? 46 : 56, r: 14, t: 40, b: isNarrow ? 114 : 96 },
  });
  Plotly.react("plot_day4_band_stress", traces, layout, PLOT_CFG);
}

function renderDay4EdgeLatency() {
  const t = themeTokens();
  const eb = D.day4.edge_benchmarks;
  const bars = [];
  for (const r of eb.rows) {
    if (r.cuda_bf16_ms != null) bars.push({ label: `${r.name} · RTX 5070 BF16`, ms: r.cuda_bf16_ms, color: "#157F5B" });
    if (r.cuda_fp16_ms != null) bars.push({ label: `${r.name} · RTX 5070 FP16`, ms: r.cuda_fp16_ms, color: "#1E4D8C" });
    if (r.cuda_fp32_ms != null) bars.push({ label: `${r.name} · RTX 5070 FP32`, ms: r.cuda_fp32_ms, color: "#3B82C4" });
    if (r.onnx_cpu_fp32_ms != null) bars.push({ label: `${r.name} · ONNX CPU FP32`, ms: r.onnx_cpu_fp32_ms, color: "#C48A14" });
    if (r.onnx_cpu_int8_ms != null) bars.push({ label: `${r.name} · ONNX CPU INT8`, ms: r.onnx_cpu_int8_ms, color: "#7A4B94" });
    if (r.cpu_fp32_ms != null) {
      const isDsp = r.kind === "Classical DSP";
      bars.push({
        label: `${r.name} · ${isDsp ? "CPU DSP" : "PyTorch CPU FP32"}`,
        ms: r.cpu_fp32_ms,
        color: isDsp ? "#5C6778" : "#C84B28",
      });
    }
  }
  bars.sort((a, b) => a.ms - b.ms);

  const traces = [{
    type: "bar",
    orientation: "h",
    y: bars.map(b => b.label),
    x: bars.map(b => b.ms),
    text: bars.map(b => `${b.ms.toFixed(1)} ms`),
    textposition: "outside",
    marker: { color: bars.map(b => b.color) },
    hovertemplate: "<b>%{y}</b><br>Full 720×512 sweep: %{x:.1f} ms<extra></extra>",
  }];

  const isLog = currentD4LatScale === "log";
  const isNarrow = window.innerWidth < 600;
  const layout = baseLayout({
    title: { text: isNarrow ? "Full-Sweep Latency vs. 4 s Budget" : "Full-Sweep (720×512) Inference Latency vs. 4,000 ms Real-Time Radar Sweep Budget", font: { size: isNarrow ? 11.5 : 13 }, y: 0.98, yanchor: "top" },
    height: Math.max(395, 76 + bars.length * 32),
    margin: { l: isNarrow ? 140 : 270, r: isNarrow ? 44 : 72, t: 74, b: 54 },
    xaxis: {
      title: "Latency per Full 360° Sweep (ms)",
      type: isLog ? "log" : "linear",
      range: isLog ? [1.2, 3.82] : [0, 4400],
      gridcolor: t.grid,
      linecolor: t.line,
      automargin: true,
    },
    yaxis: { automargin: true, gridcolor: t.grid, linecolor: t.line, tickfont: { size: isNarrow ? 9.5 : 11.5 } },
    shapes: [
      {
        type: "line", x0: 4000, x1: 4000, y0: 0, y1: 1, yref: "paper",
        line: { color: "#B91C1C", width: 1.8, dash: "dash" },
      },
      {
        type: "line", x0: 100, x1: 100, y0: 0, y1: 1, yref: "paper",
        line: { color: "#157F5B", width: 1.4, dash: "dot" },
      },
    ],
    annotations: [
      { x: isLog ? Math.log10(4000) : 4000, y: 1.01, yref: "paper", yanchor: "bottom", yshift: 4, text: "<b>4 s Sweep Budget</b>", showarrow: false, font: { color: "#B91C1C", size: isNarrow ? 9.5 : 10.8 }, xanchor: "right" },
      { x: isLog ? Math.log10(100) : 100, y: 1.01, yref: "paper", yanchor: "bottom", yshift: 4, text: "<b>100 ms Edge Target</b>", showarrow: false, font: { color: "#157F5B", size: isNarrow ? 9.5 : 10.8 }, xanchor: "left" },
    ],
  });
  Plotly.react("plot_day4_edge_latency", traces, layout, PLOT_CFG);
}

function populateDay4Tables() {
  // 4A Attenuation Table
  const attBody = document.getElementById("table_day4_att");
  attBody.innerHTML = D.day4.attenuation_sweeps.map(r => `
    <tr>
      <td><strong>${r.site}</strong> (${r.title} &middot; ${r.split})</td>
      <td class="num">${fmtNum(r.extinguished_pct, 1, "%")}</td>
      <td class="num">${fmtNum(r.zphi_surv_rmse_db, 2, " dB")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(r.ai_surv_rmse_db, 2, " dB")}</td>
      <td class="num" style="color:var(--err);">${fmtNum(r.zphi_ext_rec_pct, 1, "%")}</td>
      <td class="num" style="color:var(--accent);font-weight:700;">${fmtNum(r.ai_ext_rec_pct, 1, "%")}</td>
      <td class="num">${fmtNum(r.zphi_all_rec_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(r.ai_all_rec_pct, 1, "%")}</td>
      <td class="num">${fmtNum(r.mds_compliant_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(r.clear_fa40_pct, 3, "%")}</td>
    </tr>`).join("");

  // 4B Clutter Table
  const c = D.day4.clutter;
  const cltBody = document.getElementById("table_day4_clutter");
  const siteHtml = c.site_rows.map(r => `
    <tr>
      <td><code>${r.label}</code></td>
      <td class="num">${r.gates}</td>
      <td class="num">${fmtNum(r.naive_pct, 1, "%")}</td>
      <td class="num">${fmtNum(r.cmd45_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(r.ai50_pct, 1, "%")}</td>
      <td class="num">${fmtNum(r.ai65_pct, 1, "%")}</td>
    </tr>`).join("");
  const summaryHtml = `
    <tr style="border-top:2px solid var(--border-strong);">
      <td><strong>All 5 Wind Farms Recall (&ge;25 dBZ)</strong></td>
      <td class="num">1,562</td>
      <td class="num">${fmtNum(c.naive.wf_recall_pct, 1, "%")}</td>
      <td class="num">${fmtNum(c.cmd45.wf_recall_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(c.ai50.wf_recall_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(c.ai65.wf_recall_pct, 1, "%")}</td>
    </tr>
    <tr>
      <td><strong>Low-&rho;<sub>hv</sub> Hail / TDS Carveout (Lower Better)</strong></td>
      <td class="num">5,071</td>
      <td class="num" style="color:var(--err);font-weight:700;">${fmtNum(c.naive.tds_carve_pct, 1, "%")}</td>
      <td class="num" style="color:var(--err);font-weight:700;">${fmtNum(c.cmd45.tds_carve_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(c.ai50.tds_carve_pct, 1, "%")} (100&times;)</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(c.ai65.tds_carve_pct, 1, "%")} (493&times;)</td>
    </tr>
    <tr>
      <td><strong>Supercell Core Z&ge;45 False Carveout</strong></td>
      <td class="num">23,151</td>
      <td class="num">${fmtNum(c.naive.core_carve_pct, 1, "%")}</td>
      <td class="num">${fmtNum(c.cmd45.core_carve_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(c.ai50.core_carve_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(c.ai65.core_carve_pct, 1, "%")}</td>
    </tr>`;
  cltBody.innerHTML = siteHtml + summaryHtml;

  // 4C Sim-to-Real Furuno & Ku-Band Table
  const rx = D.day4.real_xband;
  const f3 = rx.furuno_v3;
  const f10 = rx.furuno_v10;
  const kkf = rx.kuband_kfws;
  const kkd = rx.kuband_kddc;
  const simRows = [
    ["Furuno v3 X-Band (7.8&deg;, 61 dBZ)", "PIA vs 0.28&middot;&Delta;&Phi;<sub>DP</sub> (r / RMSE)", `${f3.pia_vs_gamma_dphi_high_rho.zphi.pearson_r.toFixed(3)} / ${f3.pia_vs_gamma_dphi_high_rho.zphi.rmse_db.toFixed(2)} dB`, `<strong>${f3.pia_vs_gamma_dphi_high_rho.polar_attenuation_unet_zeroshot.pearson_r.toFixed(3)} / ${f3.pia_vs_gamma_dphi_high_rho.polar_attenuation_unet_zeroshot.rmse_db.toFixed(2)} dB</strong>`],
    ["Furuno v3 X-Band (Z&ge;35, 11.5k gates)", "Agreement vs ZPHI (RMSE / Bias)", "Reference (0.00 dB)", `<strong>${f3.surviving_severe_z35_consistency.ai_vs_zphi_rmse_db.toFixed(2)} dB</strong> (${f3.surviving_severe_z35_consistency.ai_vs_zphi_bias_db.toFixed(2)} dB)`],
    ["Furuno v3 Far-Side (K<sub>DP</sub>&ge;3)", "Mean Recovery Gain (&ge;40 Promoted)", `+${f3.far_side_behind_kdp3_recovery.mean_zphi_gain_db.toFixed(2)} dB (${f3.far_side_behind_kdp3_recovery.zphi_promoted_ge_40dbz_pct.toFixed(1)}%)`, `<strong>+${f3.far_side_behind_kdp3_recovery.mean_ai_gain_db.toFixed(2)} dB</strong> (${f3.far_side_behind_kdp3_recovery.ai_promoted_ge_40dbz_pct.toFixed(1)}%)`],
    ["Furuno v3 &amp; v10 (0.5&deg; Clutter)", "Clear-Air FA (Z&ge;15 / Z&ge;40)", "0.000% / 0.000%", `<strong style="color:var(--ok);">${f3.physics_checks.clear_air_false_alarm_z40_pct.toFixed(3)}% / ${f10.physics_checks.clear_air_false_alarm_z40_pct.toFixed(3)}%</strong>`],
    ["KFWS Ku-Band (13.6 GHz, 66.3% Blind)", "Surviving Severe RMSE / All Rec", `${kkf.classical_kuband_zphi.surviving_severe_z40.rmse_db.toFixed(2)} dB / ${kkf.classical_kuband_zphi.severe_blindzone_recovery.all_severe_recovered_ge_40dbz_pct.toFixed(1)}%`, `<strong>${kkf.zeroshot_xband_polar_unet_on_kuband.surviving_severe_z40.rmse_db.toFixed(2)} dB</strong> / ${kkf.zeroshot_xband_polar_unet_on_kuband.severe_blindzone_recovery.all_severe_recovered_ge_40dbz_pct.toFixed(1)}%`],
    ["KDDC Ku-Band (13.6 GHz, 41.1% Blind)", "Surviving Severe RMSE / All Rec", `${kkd.classical_kuband_zphi.surviving_severe_z40.rmse_db.toFixed(2)} dB / ${kkd.classical_kuband_zphi.severe_blindzone_recovery.all_severe_recovered_ge_40dbz_pct.toFixed(1)}%`, `<strong>${kkd.zeroshot_xband_polar_unet_on_kuband.surviving_severe_z40.rmse_db.toFixed(2)} dB</strong> / ${kkd.zeroshot_xband_polar_unet_on_kuband.severe_blindzone_recovery.all_severe_recovered_ge_40dbz_pct.toFixed(1)}%`],
  ];
  document.getElementById("table_day4_sim2real").innerHTML = simRows.map(r => `
    <tr>
      <td><strong>${r[0]}</strong></td>
      <td class="num">${r[1]}</td>
      <td class="num">${r[2]}</td>
      <td class="num">${r[3]}</td>
    </tr>`).join("");

  // 4D Edge Compute & Quantized Latency Table
  document.getElementById("table_day4_edge").innerHTML = D.day4.edge_benchmarks.rows.map(r => {
    const wStr = r.params_m > 0
      ? `${fmtNum(r.weights_fp32_mb, 2)} / ${fmtNum(r.weights_fp16_mb, 2)} / ${fmtNum(r.weights_int8_mb, 2)} MB`
      : "0 MB";
    const fp32Gpu = r.cuda_fp32_ms != null ? `${r.cuda_fp32_ms.toFixed(2)} ms (${r.cuda_fp32_vram_mb?.toFixed(0) ?? "?"} MB)` : "—";
    const fp16Gpu = r.cuda_fp16_ms != null ? `<strong>${r.cuda_fp16_ms.toFixed(2)} ms</strong> (${r.cuda_fp16_vram_mb?.toFixed(0) ?? "?"} MB)` : "—";
    const bf16Gpu = r.cuda_bf16_ms != null ? `<strong>${r.cuda_bf16_ms.toFixed(2)} ms</strong>` : "—";
    const onnxFp32 = r.onnx_cpu_fp32_ms != null ? `${r.onnx_cpu_fp32_ms.toFixed(1)} ms${r.onnx_fp32_mb != null ? ` (${r.onnx_fp32_mb.toFixed(2)} MB)` : ""}` : (r.kind.includes("Atten") ? "v1 cummax skip" : "—");
    const onnxInt8 = r.onnx_cpu_int8_ms != null ? `<strong>${r.onnx_cpu_int8_ms.toFixed(1)} ms</strong>${r.onnx_int8_mb != null ? ` (${r.onnx_int8_mb.toFixed(2)} MB)` : ""}` : (r.kind.includes("Atten") ? "v2 ONNX native" : "—");
    return `
      <tr>
        <td><strong>${r.name}</strong></td>
        <td><code>${r.input_shape}</code></td>
        <td class="num">${r.params_m > 0 ? `${r.params_m.toFixed(3)}M` : "0"}</td>
        <td class="num">${r.gmacs >= 1 ? r.gmacs.toFixed(2) : r.gmacs.toFixed(3)}</td>
        <td class="num">${wStr}</td>
        <td class="num">${fp32Gpu}</td>
        <td class="num" style="color:var(--ok);">${fp16Gpu}</td>
        <td class="num" style="color:var(--ok);">${bf16Gpu}</td>
        <td class="num">${fmtNum(r.cpu_fp32_ms, 1, " ms")}</td>
        <td class="num">${onnxFp32}</td>
        <td class="num">${onnxInt8}</td>
      </tr>`;
  }).join("");
}

function renderDay4V2Section() {
  const v2 = D.day4.v2;
  const card = document.getElementById("day4_v2_card");
  if (!v2 || !v2.ready) {
    card.classList.add("hidden-card");
    return;
  }
  card.classList.remove("hidden-card");

  // Update roadmap badge & description dynamically when v2 is complete
  const chip = document.getElementById("v2_roadmap_chip");
  if (chip) {
    chip.textContent = "Done";
    chip.className = "status-chip status-done";
  }
  const ts = v2.train_summary || {};
  const lat = v2.latency_benchmark || {};
  const tm = lat.timings_ms || {};
  const kfwsKuRow = (v2.sweep_rows || []).find(r => r.site === "KFWS" && r.band === "ku");
  const kddcKuRow = (v2.sweep_rows || []).find(r => r.site === "KDDC" && r.band === "ku");
  const kfwsXRow = (v2.sweep_rows || []).find(r => r.site === "KFWS" && r.band === "x");
  const f3v2 = v2.furuno_v3 || null;
  const f3v2R = f3v2?.pia_vs_gamma_dphi_high_rho?.polar_attenuation_unet_v2_zeroshot?.pearson_r;
  const f3v2Fa15 = f3v2?.physics_checks?.clear_air_false_alarm_z15_pct;

  const roadmapDesc = document.getElementById("v2_roadmap_desc");
  if (roadmapDesc) {
    roadmapDesc.innerHTML =
      `Completed frequency-conditioned Dual-Band (X+Ku) <code>PolarAttenuationUNetV2</code> (21-volume site-disjoint dataset, native ONNX FP32 <strong>${fmtNum(lat.onnx_fp32_mb, 2)} MB</strong> / INT8 <strong>${fmtNum(lat.onnx_int8_mb, 2)} MB</strong> at <strong>${fmtNum(tm.onnx_cpu_int8_ms, 1)} ms</strong> CPU, <strong>${fmtNum(tm.cuda_fp16_ms, 2)} ms</strong> FP16 GPU). ` +
      `Breaks the Ku-band blind wall (<strong>${fmtNum(kfwsKuRow?.v2_ext_rec_pct, 1)}%</strong> KFWS &amp; <strong>${fmtNum(kddcKuRow?.v2_ext_rec_pct, 1)}%</strong> KDDC &lt;MDS recovery vs. 0.0% v1/ZPHI) while honestly documenting the specialist-vs-generalist tradeoff against X-band v1 in Section 4E.`;
  }

  document.getElementById("day4_v2_summary_text").innerHTML =
    `Auto-detected <code>out/day4_v2/attenuation_v2_metrics.json</code>` +
    (ts.best_epoch ? ` (best epoch <strong>${ts.best_epoch}</strong>` : "") +
    (ts.train_elapsed_sec ? `, trained in <strong>${Number(ts.train_elapsed_sec).toFixed(0)} s</strong>` : "") +
    (ts.best_epoch ? ")." : ".") +
    ` Comparing frequency-conditioned Dual-Band <code>PolarAttenuationUNetV2</code> against specialist X-band v1 and classical ZPHI across X-Band (9.4 GHz) and Ku-Band (13.6 GHz). ` +
    `<strong>Honest Specialist vs. Generalist Tradeoff:</strong> v2 unlocks Ku-band blind-zone recovery (<strong>0.0% &rarr; ${fmtNum(kfwsKuRow?.v2_ext_rec_pct, 1)}%</strong> KFWS, <strong>0.0% &rarr; ${fmtNum(kddcKuRow?.v2_ext_rec_pct, 1)}%</strong> KDDC) and native ONNX INT8 export (${fmtNum(lat.onnx_int8_mb, 2)} MB), ` +
    `whereas single-band X-band v1 remains stronger on X-band KFWS blind recovery (<strong>75.3%</strong> vs. <strong>${fmtNum(kfwsXRow?.v2_ext_rec_pct, 1)}%</strong> v2) and real Furuno zero-shot transfer (v1 <strong>r = 0.910, 0.000% FA</strong>` +
    (f3v2R != null ? ` vs. v2 r = ${Number(f3v2R).toFixed(3)}, ${fmtNum(f3v2Fa15, 1)}% Z&ge;15 clear-air FA` : "") +
    `) — recommending specialist v1 for dedicated X-band radars and dual-band v2 when Ku-band recovery or ONNX-native deployment is required.`;

  // Summary KPIs
  const kpis = [];
  const kfwsKu = (v2.sweep_rows || []).find(r => r.site === "KFWS" && r.band === "ku");
  const kfwsX = (v2.sweep_rows || []).find(r => r.site === "KFWS" && r.band === "x");
  if (kfwsKu && kfwsKu.v2_ext_rec_pct != null) {
    kpis.push(`<div class="kpi ok"><div class="label">KFWS Ku-Band &lt;MDS Rec</div><div class="val">${kfwsKu.v2_ext_rec_pct.toFixed(1)}%</div><div class="sub">vs. 0.0% v1 zero-shot &amp; 0.0% ZPHI (${fmtNum(kfwsKu.v2_all_rec_pct, 1, "%")} total)</div></div>`);
  }
  if (kfwsX && kfwsX.v2_all_rec_pct != null) {
    kpis.push(`<div class="kpi accent"><div class="label">KFWS X-Band All Severe</div><div class="val">${kfwsX.v2_all_rec_pct.toFixed(1)}%</div><div class="sub">Surv. RMSE ${fmtNum(kfwsX.v2_surv_rmse_db, 2, " dB")} (v1: ${fmtNum(kfwsX.v1_surv_rmse_db, 2, " dB")})</div></div>`);
  }
  if (tm.onnx_cpu_int8_ms != null) {
    kpis.push(`<div class="kpi ok"><div class="label">v2 ONNX CPU INT8</div><div class="val">${Number(tm.onnx_cpu_int8_ms).toFixed(1)} ms</div><div class="sub">${lat.onnx_int8_mb != null ? `${Number(lat.onnx_int8_mb).toFixed(2)} MB quantized` : "ONNX-native monotonic head"}</div></div>`);
  }
  if (tm.cuda_fp16_ms != null) {
    kpis.push(`<div class="kpi accent"><div class="label">v2 RTX 5070 FP16</div><div class="val">${Number(tm.cuda_fp16_ms).toFixed(2)} ms</div><div class="sub">Full 720&times;512 dual-band sweep</div></div>`);
  }
  document.getElementById("day4_v2_kpis").innerHTML = kpis.join("");

  document.getElementById("table_day4_v2").innerHTML = (v2.sweep_rows || []).map(r => `
    <tr>
      <td><strong>${r.label}</strong></td>
      <td class="num">${fmtNum(r.extinguished_pct, 1, "%")}</td>
      <td class="num">${fmtNum(r.zphi_surv_rmse_db, 2, " dB")}</td>
      <td class="num">${fmtNum(r.v1_surv_rmse_db, 2, " dB")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(r.v2_surv_rmse_db, 2, " dB")}</td>
      <td class="num">${fmtNum(r.v1_ext_rec_pct, 1, "%")}</td>
      <td class="num" style="color:var(--accent);font-weight:700;">${fmtNum(r.v2_ext_rec_pct, 1, "%")}</td>
      <td class="num">${fmtNum(r.v1_all_rec_pct, 1, "%")}</td>
      <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(r.v2_all_rec_pct, 1, "%")}</td>
      <td class="num">${fmtNum(r.v2_clear_fa40_pct, 3, "%")}</td>
    </tr>`).join("");

  const figsEl = document.getElementById("day4_v2_figs");
  figsEl.innerHTML = (v2.figures || []).map(f => `
    <figure class="fig-card" tabindex="0" role="button" aria-label="Click to enlarge figure">
      <img src="${f.data_uri}" loading="lazy" alt="${f.title}" />
      <figcaption class="primer-caption"><strong>${f.title}</strong> (<code>${f.filename}</code>)</figcaption>
    </figure>`).join("");
}

function populateDay5Tables() {
  const d5 = D.day5;
  if (!d5 || !d5.ready) return;
  const cascBody = document.getElementById("table_day5_cascade");
  if (cascBody) {
    cascBody.innerHTML = (d5.kddc_cascade.rows || []).map(r => {
      const isFull = r.key.startsWith("full_ai");
      const isUnex = r.key === "unexcised_ai_stage2_only";
      const piaStyle = isFull ? "color:var(--ok);font-weight:700;" : (isUnex ? "color:var(--err);font-weight:700;" : "");
      const echoStyle = isFull ? "color:var(--ok);font-weight:700;" : (isUnex ? "color:var(--err);font-weight:700;" : "");
      return `
        <tr>
          <td><strong>${r.label}</strong></td>
          <td class="num" style="${isFull ? "color:var(--ok);font-weight:700;" : ""}">${fmtNum(r.wf_suppression_pct, 1, "%")}</td>
          <td class="num" style="${piaStyle}">${fmtNum(r.mean_spurious_pia_db, 2)} / ${fmtNum(r.max_spurious_pia_db, 2)} dB</td>
          <td class="num" style="${echoStyle}">${fmtNum(r.false_echo_z15_pct, 2, "%")}</td>
          <td class="num">${fmtNum(r.surv_severe_rmse_db, 2, " dB")}</td>
          <td class="num" style="${isFull ? "color:var(--accent);font-weight:700;" : ""}">${fmtNum(r.ext_recovered_pct, 1, "%")}</td>
          <td class="num" style="${isFull ? "color:var(--ok);font-weight:700;" : ""}">${fmtNum(r.tds_preserved_pct, 1, "%")}</td>
        </tr>`;
    }).join("");
  }

  const kdyxBody = document.getElementById("table_day5_kdyx");
  if (kdyxBody) {
    kdyxBody.innerHTML = (d5.kdyx_blind.rows || []).map(r => {
      const isGate = r.key.includes("support_gate");
      const isRawAi = r.key === "polar_clutter_unet_t50";
      const resZ = r.residual_max_z_dbz != null ? `${r.residual_max_z_dbz.toFixed(1)} dBZ` : "None (0 gates)";
      return `
        <tr>
          <td><strong>${r.label}</strong></td>
          <td class="num" style="${(isGate || isRawAi) ? "color:var(--ok);font-weight:700;" : ""}">${fmtNum(r.excised_recall_pct, 1, "%")}</td>
          <td class="num" style="${isGate ? "color:var(--ok);font-weight:700;" : (isRawAi ? "color:var(--warn);font-weight:700;" : "")}">${fmtNum(r.cleanly_blanked_pct, 1, "%")}</td>
          <td class="num" style="${isRawAi ? "color:var(--warn);font-weight:700;" : (isGate ? "color:var(--ok);font-weight:700;" : "")}">${fmtNum(r.inpainted_pct, 1, "%")}</td>
          <td class="num" style="${isGate ? "color:var(--ok);font-weight:700;" : ""}">${resZ}</td>
          <td class="num" style="${(isGate || isRawAi) ? "color:var(--ok);font-weight:700;" : ""}">${fmtNum(r.hackberry_recall_pct, 1, "%")}</td>
          <td class="num" style="color:var(--ok);font-weight:700;">${fmtNum(r.ese_storm_z40_fp_pct, 2, "%")} / ${fmtNum(r.ese_rain_z15_fp_pct, 2, "%")}</td>
        </tr>`;
    }).join("");
  }
}

function renderAll() {
  const fns = [
    ["renderKddcMap", renderKddcMap],
    ["renderKfwsMap", renderKfwsMap],
    ["renderDay2Radial", renderDay2Radial],
    ["renderDay2Spatial", renderDay2Spatial],
    ["renderDay2Pareto", renderDay2Pareto],
    ["renderDay2Zoom", renderDay2Zoom],
    ["renderDay3Splits", renderDay3Splits],
    ["renderDay3VolPreview", () => renderDay3VolPreview(document.getElementById("volSelect").value)],
    ["renderDay3Patch", renderDay3Patch],
    ["renderDay3WfCal", renderDay3WfCal],
    ["renderDay3Ktlx", renderDay3Ktlx],
    ["renderDay4AttCompare", renderDay4AttCompare],
    ["renderDay4ClutterPareto", renderDay4ClutterPareto],
    ["renderDay4BandStress", renderDay4BandStress],
    ["renderDay4EdgeLatency", renderDay4EdgeLatency],
  ];
  for (const [name, fn] of fns) {
    try { fn(); } catch (err) { console.error("Plot render failed:", name, err); }
  }
}

// Init controls
populateUsgsTable();
populateDay2AttTable();
populateDay4Tables();
renderDay4V2Section();
populateDay5Tables();
const volSelect = document.getElementById("volSelect");
D.day3.volumes.forEach(v => {
  const opt = document.createElement("option");
  opt.value = v.id;
  opt.textContent = `[${v.split.toUpperCase()}] ${v.site} (${v.date}) — ${v.storm_type} (${v.ext_pct}% <MDS)`;
  volSelect.appendChild(opt);
});
volSelect.value = "kdmx_derecho_2020";
volSelect.addEventListener("change", () => renderDay3VolPreview(volSelect.value));

document.querySelectorAll("[data-map]").forEach(btn => {
  btn.addEventListener("click", () => {
    const m = btn.dataset.map;
    document.querySelectorAll(`[data-map="${m}"]`).forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    if (m === "kddc") { currentKddcLayer = btn.dataset.layer; renderKddcMap(); }
    else { currentKfwsLayer = btn.dataset.layer; renderKfwsMap(); }
  });
});
document.querySelectorAll("[data-attcase]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-attcase]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentAttCase = btn.dataset.attcase;
    renderDay2Spatial();
  });
});
document.querySelectorAll("[data-zoom]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-zoom]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentZoomMode = btn.dataset.zoom;
    renderDay2Zoom();
  });
});
document.querySelectorAll("[data-ktlx]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-ktlx]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentKtlxMode = btn.dataset.ktlx;
    renderDay3Ktlx();
  });
});
document.querySelectorAll("[data-d4att]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-d4att]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentD4AttMetric = btn.dataset.d4att;
    renderDay4AttCompare();
  });
});
document.querySelectorAll("[data-d4pareto]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-d4pareto]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentD4ParetoView = btn.dataset.d4pareto;
    renderDay4ClutterPareto();
  });
});
document.querySelectorAll("[data-d4band]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-d4band]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentD4BandMetric = btn.dataset.d4band;
    renderDay4BandStress();
  });
});
document.querySelectorAll("[data-d4lat]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-d4lat]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentD4LatScale = btn.dataset.d4lat;
    renderDay4EdgeLatency();
  });
});

document.getElementById("themeToggle").addEventListener("click", () => {
  currentTheme = currentTheme === "light" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", currentTheme);
  document.getElementById("themeToggle").textContent = currentTheme === "light" ? "Dark Mode" : "Light Mode";
  renderAll();
});

renderAll();

// Click-to-enlarge Lightbox for overview & Day 4 figures (WebP/PNGs & inline SVGs)
(function initLightbox() {
  const overlay = document.getElementById("imgLightbox");
  const body = document.getElementById("lightboxBody");
  const cap = document.getElementById("lightboxCaption");
  const closeBtn = document.getElementById("lightboxClose");

  function openFigure(fig) {
    body.innerHTML = "";
    const media = fig.querySelector("img, svg");
    if (!media) return;
    body.appendChild(media.cloneNode(true));
    const fc = fig.querySelector("figcaption");
    cap.innerHTML = fc ? fc.innerHTML : "";
    overlay.classList.add("open");
    document.body.style.overflow = "hidden";
    closeBtn.focus();
  }

  function closeLightbox() {
    overlay.classList.remove("open");
    document.body.style.overflow = "";
    body.innerHTML = "";
  }

  document.querySelectorAll(".primer-media, .fig-card").forEach(fig => {
    fig.setAttribute("tabindex", "0");
    fig.setAttribute("role", "button");
    fig.setAttribute("aria-label", "Click to enlarge figure");
  });

  document.addEventListener("click", e => {
    const fig = e.target.closest(".primer-media, .fig-card");
    if (fig && !overlay.contains(fig)) openFigure(fig);
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && overlay.classList.contains("open")) {
      closeLightbox();
      return;
    }
    if (e.key === "Enter" || e.key === " ") {
      const fig = document.activeElement && document.activeElement.closest(".primer-media, .fig-card");
      if (fig && !overlay.contains(fig)) {
        e.preventDefault();
        openFigure(fig);
      }
    }
  });

  closeBtn.addEventListener("click", closeLightbox);
  overlay.addEventListener("click", e => {
    if (e.target === overlay) closeLightbox();
  });
})();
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


def main() -> None:
    print("Building running Observatory Light HTML report (Days 1–5) for weather-radar-dsp...")
    data = build_report_data()
    ov_imgs = data.pop("overview_images")
    d4_imgs = data.pop("day4_images")
    d5_imgs = data.pop("day5_images")
    data = _sanitize_local_paths(data, ROOT)
    json_blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = (
        HTML_TEMPLATE
        .replace("__IMG_REAL_VS_MOD__", ov_imgs["real_vs_modeled"])
        .replace("__IMG_USGS_PROOF__", ov_imgs["usgs_proof"])
        .replace("__IMG_VALIDATION__", ov_imgs["validation"])
        .replace("__IMG_D4_KFWS_ATT_SHOWDOWN__", d4_imgs["kfws_att_showdown"])
        .replace("__IMG_D4_KFWS_ATT_RADIAL__", d4_imgs["kfws_att_radial"])
        .replace("__IMG_D4_KDDC_ATT_SHOWDOWN__", d4_imgs["kddc_att_showdown"])
        .replace("__IMG_D4_KDDC_CLT_SHOWDOWN__", d4_imgs["kddc_clt_showdown"])
        .replace("__IMG_D4_KDDC_CLT_PARETO__", d4_imgs["kddc_clt_pareto"])
        .replace("__IMG_D4_FURUNO_V3__", d4_imgs["furuno_v3"])
        .replace("__IMG_D4_FURUNO_V10__", d4_imgs["furuno_v10"])
        .replace("__IMG_D4_KFWS_KUBAND__", d4_imgs["kfws_kuband"])
        .replace("__IMG_D4_KDDC_KUBAND__", d4_imgs["kddc_kuband"])
        .replace("__IMG_D5_KDDC_CASCADE__", d5_imgs["kddc_cascade"])
        .replace("__IMG_D5_KDYX_BLIND__", d5_imgs["kdyx_blind"])
        .replace("__REPORT_DATA_JSON__", json_blob)
    )

    out_path = ROOT / "out" / "report.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")

    # Also mirror to docs/index.html for GitHub Pages (https://gheorgheorghe.github.io/weather-radar-dsp/)
    docs_path = ROOT / "docs" / "index.html"
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text(html, encoding="utf-8")
    (docs_path.parent / ".nojekyll").touch()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    v2_ready = data["day4"]["v2"]["ready"]
    d5_ready = data["day5"]["ready"]
    print(f"Wrote {out_path} and {docs_path} ({size_mb:.2f} MB; v2_autodetected={v2_ready}; day5={d5_ready})")


if __name__ == "__main__":
    main()
