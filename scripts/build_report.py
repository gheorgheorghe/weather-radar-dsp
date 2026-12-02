"""Build the running Observatory Light HTML project report (`out/report.html`)
for `weather-radar-dsp` covering Days 1, 2, and 3 with interactive Plotly figures,
real geographic Carto map overlays, USGS wind-turbine & NOAA SPC ground-truth
verification, and Day 4+ Week 3 AI+Physics targets.
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import math
from pathlib import Path
import sys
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


def _fig_to_b64(fig: plt.Figure, dpi: int = 190) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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

    return {
        "overview_images": overview_images,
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
    }


# =============================================================================
# HTML Template (Observatory Light Default + Optional Dark Toggle + Plotly.js)
# =============================================================================


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>weather-radar-dsp — Running Project Report (Days 1–3)</title>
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

  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 960px) { .grid-2, .two-col { grid-template-columns: 1fr; } }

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
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <span>weather-radar-dsp</span>
    <span class="brand-badge">Running Lab Report · Days 1–3</span>
  </div>
  <nav class="pills">
    <a href="#overview">Overview</a>
    <a href="#day1">Day 1 · Maps &amp; Ground Truth</a>
    <a href="#day2">Day 2 · Attenuation &amp; Clutter</a>
    <a href="#day3">Day 3 · Dataset &amp; Physics Sim</a>
    <a href="#roadmap">Day 4+ Roadmap</a>
  </nav>
  <button class="theme-btn" id="themeToggle" type="button">Dark Mode</button>
</header>

<main>
  <!-- HERO / OVERVIEW -->
  <section id="overview" class="hero">
    <div class="eyebrow">8-Week Radar Sprint · Track 1 (Physics-Constrained AI + Software DSP)</div>
    <h1>Physics-Grounded Weather Radar DSP: Attenuation Recovery &amp; Wind-Farm Clutter Excision</h1>
    <p class="lead">
      <strong>Goal of Track 1:</strong> Build a pure-software, physics-constrained AI + DSP engine that solves two high-cost operational failure modes
      on <strong>pulsed Dual-Polarization Doppler weather radars</strong>: (1) recovering hidden severe storm cores behind heavy X/Ku-band rain attenuation
      (including <strong>below-MDS blind zones</strong> where classical 1D ZPHI fails), and (2) excising bright spinning wind-turbine clutter
      <strong>without carving out adjacent giant hail or Tornado Debris Signatures (TDS)</strong>.
    </p>

    <div class="kpi-grid">
      <div class="kpi ok">
        <div class="label">External Map Validation</div>
        <div class="val">874 Turbines</div>
        <div class="sub">USGS USWTDB (&le;2016) + 112 NOAA SPC storm reports aligned to KDDC &amp; KFWS</div>
      </div>
      <div class="kpi err">
        <div class="label">Classical ZPHI Blind Wall</div>
        <div class="val">27.1% / 16.1%</div>
        <div class="sub">Severe (&ge;40 dBZ) storm cores totally extinguished below X-band MDS (KFWS / KDDC)</div>
      </div>
      <div class="kpi warn">
        <div class="label">Classical Clutter Pareto Wall</div>
        <div class="val">29.9% Carved</div>
        <div class="sub">Low-&rho;<sub>hv</sub> hail/TDS carved (33.0% central supercell) at 92.0% wind-farm recall</div>
      </div>
      <div class="kpi accent">
        <div class="label">Day 3 Leak-Free Dataset</div>
        <div class="val">11 Volumes</div>
        <div class="sub">7 Train / 2 Val / 2 Held-Out Test &middot; 531 atten + 1,505 clutter patches &middot; RTX 5070 ready</div>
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
        <code>weather-radar-dsp</code> (RDMs live in our sibling repos <code>tracking_harness</code> and <code>gpu-dsp-ml-lab</code> for point-target pulse-Doppler TBD).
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
  <!-- DAY 4+ ROADMAP -->
  <!-- ===================================================================== -->
  <section id="roadmap" class="day-section">
    <div class="section-head">
      <h2>Running Deliverable Log &amp; Next Milestones</h2>
      <span class="status-chip status-next">Next Up · Day 4 (RTX 5070 Training)</span>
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
              <td><strong>Day 1</strong> · Real Data &amp; RF Physics</td>
              <td><span class="status-chip status-done">Done</span></td>
              <td>NOAA NEXRAD AWS split-cut loader, S&rarr;X/Ku rain attenuation + MDS forward model, geographic Carto maps verified against <strong>874 USGS wind turbines</strong> &amp; <strong>112 NOAA SPC reports</strong>.</td>
            </tr>
            <tr>
              <td><strong>Day 2</strong> · Classical DSP Baselines</td>
              <td><span class="status-chip status-done">Done</span></td>
              <td>Hitschfeld–Bordan (diverges 266/250 rays), ZPHI (1.45/1.77 dB surviving RMSE, <strong>27.1%/16.1% blind &lt;MDS</strong>), Dual-Pol Fuzzy-Logic CMD (92.0% WF recall, <strong>29.9% hail/TDS carved</strong>).</td>
            </tr>
            <tr>
              <td><strong>Day 3</strong> · Multi-Volume Dataset</td>
              <td><span class="status-chip status-done">Done</span></td>
              <td>11 site-disjoint NEXRAD volumes, 531 attenuation + 1,505 clutter polar patches, zero below-MDS leakage verified, KDDC-calibrated synthetic turbines, RTX 5070 CUDA smoke tests passing.</td>
            </tr>
            <tr>
              <td><strong>Day 4–5 (Week 3)</strong> · AI+Physics Training</td>
              <td><span class="status-chip status-next">Next</span></td>
              <td>Train physics-constrained 2D U-Net / ConvNeXt models on RTX 5070: target <strong>&gt;85–90% severe core recovery across &lt;MDS blind zones</strong> and <strong>&ge;95% WF recall with &lt;5% TDS carveout</strong>; benchmark FP16/INT8 latency.</td>
            </tr>
            <tr>
              <td><strong>Week 4</strong> · GitHub Pages Showcase</td>
              <td><span class="status-chip status-next">Planned</span></td>
              <td>Publish interactive before/after swipe showcase ("Raw &rarr; Classical DSP &rarr; AI+Physics") and launch Track 3 Wave 2 outreach to Climavision, Tomorrow.io, Array Labs, Umbra, Chaos, and Echodyne.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <footer>
    <span>Generated by <code>scripts/build_report.py</code> &middot; Observatory Light Theme (with Dark toggle)</span>
    <span>Data sources: NOAA NEXRAD Level-II (AWS Open Data) &middot; USGS USWTDB &middot; NOAA SPC Storm Reports</span>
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
  Plotly.react("plot_day1_kddc_map", traces, layout, PLOT_CFG);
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
  Plotly.react("plot_day1_kfws_map", traces, layout, PLOT_CFG);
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
  ];
  for (const [name, fn] of fns) {
    try { fn(); } catch (err) { console.error("Plot render failed:", name, err); }
  }
}

// Init controls
populateUsgsTable();
populateDay2AttTable();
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

document.getElementById("themeToggle").addEventListener("click", () => {
  currentTheme = currentTheme === "light" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", currentTheme);
  document.getElementById("themeToggle").textContent = currentTheme === "light" ? "Dark Mode" : "Light Mode";
  renderAll();
});

renderAll();

// Click-to-enlarge Lightbox for overview figures (PNGs & inline SVGs)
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

  document.querySelectorAll(".primer-media").forEach(fig => {
    fig.setAttribute("tabindex", "0");
    fig.setAttribute("role", "button");
    fig.setAttribute("aria-label", "Click to enlarge figure");
    fig.addEventListener("click", () => openFigure(fig));
    fig.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openFigure(fig);
      }
    });
  });

  closeBtn.addEventListener("click", closeLightbox);
  overlay.addEventListener("click", e => {
    if (e.target === overlay) closeLightbox();
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && overlay.classList.contains("open")) closeLightbox();
  });
})();
</script>
</body>
</html>
"""


def main() -> None:
    print("Building running Observatory Light HTML report for weather-radar-dsp...")
    data = build_report_data()
    ov_imgs = data.pop("overview_images")
    json_blob = json.dumps(data, separators=(",", ":"))
    html = (
        HTML_TEMPLATE
        .replace("__IMG_REAL_VS_MOD__", ov_imgs["real_vs_modeled"])
        .replace("__IMG_USGS_PROOF__", ov_imgs["usgs_proof"])
        .replace("__IMG_VALIDATION__", ov_imgs["validation"])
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
    print(f"Wrote {out_path} and {docs_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
