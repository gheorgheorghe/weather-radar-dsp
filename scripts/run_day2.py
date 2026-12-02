"""Day 2 pipeline: build, benchmark, and visualize classical DSP baselines on cached
real NOAA NEXRAD Level-II volumes (KFWS & KDDC):
  1. X-Band Attenuation Recovery: Hitschfeld-Bordan vs. ZPHI (with noisy Phi_DP)
  2. Dual-Pol Fuzzy-Logic Wind-Farm Clutter Excision + Spatial Inpainting
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import cmweather  # noqa: F401  registers meteorological colormaps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.nexrad import DualPolSweep, load_nexrad_sweep
from weather_dsp.attenuation_baselines import (
    AttenuationRecoveryResult,
    XBandDualPolObservation,
    evaluate_attenuation_recovery,
    hitschfeld_bordan_recovery,
    simulate_xband_with_noisy_phidp,
    zphi_recovery,
)
from weather_dsp.clutter_baselines import (
    ClutterExcisionResult,
    FuzzyClutterConfig,
    KDDC_STORM_ROIS,
    KDDC_WIND_FARM_ROIS,
    evaluate_generic_clutter_summary,
    evaluate_kddc_clutter_baseline,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
    run_naive_rhohv_clutter_excision,
)

BG = "#0d1117"
PANEL_BG = "#11161f"
FG = "#e6edf3"
MUTED = "#8b949e"
RING_COLOR = "#30363d"

CASES = [
    {
        "slug": "kfws",
        "filename": "KFWS20240528_112131_V06",
        "label": "KFWS Dallas-Fort Worth, TX — 2024-05-28 11:21Z (Severe Bow Echo)",
        "lim_km": 120.0,
    },
    {
        "slug": "kddc",
        "filename": "KDDC20160524_232840_V06.gz",
        "label": "KDDC Dodge City, KS — 2016-05-24 23:28Z (71 dBZ Supercell + 5 Wind Farms)",
        "lim_km": 100.0,
    },
]


def _style_ppi_ax(ax: plt.Axes, xlim: tuple[float, float], ylim: tuple[float, float], title: str) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_title(title, color=FG, fontsize=10.5, fontweight="bold", pad=7)
    ax.set_xlabel("East–West (km)", color=MUTED, fontsize=8.5)
    ax.set_ylabel("North–South (km)", color=MUTED, fontsize=8.5)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(RING_COLOR)
    lim_max = max(abs(xlim[0]), abs(xlim[1]), abs(ylim[0]), abs(ylim[1]))
    step = 20.0 if lim_max <= 60 else (25.0 if lim_max <= 100 else 30.0)
    theta = np.linspace(0, 2 * np.pi, 360)
    for r in np.arange(step, lim_max * 1.45, step):
        ax.plot(r * np.cos(theta), r * np.sin(theta), color=RING_COLOR, lw=0.65, ls="--", alpha=0.75)
    ax.axhline(0, color=RING_COLOR, lw=0.55, alpha=0.55)
    ax.axvline(0, color=RING_COLOR, lw=0.55, alpha=0.55)
    ax.plot(0, 0, marker="+", color="#ffffff", ms=6, mew=1.2)


def _add_badge(ax: plt.Axes, text: str, loc: str = "lower left", edge: str = "#388bfd") -> None:
    xy = (0.02, 0.03) if loc == "lower left" else (0.98, 0.03)
    ha = "left" if "left" in loc else "right"
    ax.text(
        xy[0],
        xy[1],
        text,
        transform=ax.transAxes,
        color=FG,
        fontsize=8.0,
        ha=ha,
        va="bottom",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor=edge, alpha=0.88, lw=0.9),
    )


def plot_attenuation_recovery_4panel(
    sweep: DualPolSweep,
    x_obs: XBandDualPolObservation,
    hb: AttenuationRecoveryResult,
    zp: AttenuationRecoveryResult,
    hb_metrics: dict,
    zp_metrics: dict,
    title: str,
    lim_km: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 12.0), facecolor=BG)
    fig.suptitle(
        f"Classical X-Band Attenuation Recovery Baseline — {title}\n"
        f"Noisy X-Band (9.4 GHz, σ_Φ={2.0:.1f}°, +0.8 dB cal bias) → Hitschfeld–Bordan vs. ZPHI vs. S-Band Truth",
        color=FG,
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    raw_sev = zp_metrics["raw_xband_surviving_severe_z40"]
    hb_sev = hb_metrics["surviving_severe_z40"]
    zp_sev = zp_metrics["surviving_severe_z40"]
    sev_c = zp_metrics["severe_core_counts"]

    panels = [
        (
            axes[0, 0],
            x_obs.att_obs.z_obs_dbz,
            "1. Raw Simulated X-Band Observed Z (9.4 GHz)",
            f"Surviving ≥40 dBZ RMSE: {raw_sev['rmse_db']:.1f} dB (bias {raw_sev['bias_db']:+.1f})\n"
            f"Extinguished <MDS: {sev_c['extinguished_pct']:.1f}% ({sev_c['extinguished_below_mds']:,} gates)",
            "#f85149",
        ),
        (
            axes[0, 1],
            hb.z_corr_dbz,
            "2. Hitschfeld–Bordan (1954) — Classic Instability",
            f"Surviving ≥40 dBZ RMSE: {hb_sev['rmse_db']:.1f} dB (bias {hb_sev['bias_db']:+.1f})\n"
            f"Diverged rays: {hb_metrics['stability']['unstable_rays']} ({hb_metrics['stability']['unstable_gates_in_domain']:,} gates)",
            "#d29922",
        ),
        (
            axes[1, 0],
            zp.z_corr_dbz,
            "3. ZPHI (Testud et al. 2000) — Φ_DP-Constrained",
            f"Surviving ≥40 dBZ RMSE: {zp_sev['rmse_db']:.2f} dB | PIA RMSE: {zp_metrics['pia_h_est_on_met']['rmse_db']:.2f} dB\n"
            f"Total severe recovered: {sev_c['recovered_ge_40dbz_of_all_pct']:.1f}% ({sev_c['extinguished_pct']:.1f}% blind <MDS)",
            "#3fb950",
        ),
        (
            axes[1, 1],
            sweep.reflectivity,
            "4. Real S-Band Ground Truth Z (2.8 GHz)",
            f"True severe ≥40 dBZ gates: {sev_c['total_true_ge_40dbz']:,}\n"
            f"White contour: X-band extinguished blind zone",
            "#58a6ff",
        ),
    ]

    ext_severe = (
        x_obs.att_obs.extinguished_mask
        & (np.ma.filled(sweep.reflectivity, -999.0) >= 40.0)
        & (sweep.range_km[None, :] <= lim_km)
    )

    for idx, (ax, field, ptitle, badge, edge) in enumerate(panels):
        _style_ppi_ax(ax, (-lim_km, lim_km), (-lim_km, lim_km), ptitle)
        mesh = ax.pcolormesh(
            sweep.x_km,
            sweep.y_km,
            field,
            cmap="ChaseSpectral",
            vmin=-10,
            vmax=75,
            shading="auto",
            rasterized=True,
        )
        # Overlay subtle white contour of the X-band extinguished severe zone on Truth & ZPHI panels
        if idx in (2, 3) and np.any(ext_severe):
            ax.contour(
                sweep.x_km,
                sweep.y_km,
                ext_severe.astype(float),
                levels=[0.5],
                colors=["#ffffff"],
                linewidths=0.75,
                alpha=0.85,
            )
        _add_badge(ax, badge, edge=edge)
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.044, pad=0.03)
        cbar.set_label("dBZ", color=MUTED, fontsize=8.5)
        cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
        cbar.outline.set_edgecolor(RING_COLOR)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def plot_radial_diagnostics(
    sweep: DualPolSweep,
    x_obs: XBandDualPolObservation,
    hb: AttenuationRecoveryResult,
    zp: AttenuationRecoveryResult,
    lim_km: float,
    out_path: Path,
) -> float:
    """Plot a 3-panel 1D radial cross-section through heavy rain + MDS extinction."""
    in_dom = sweep.range_km <= lim_km
    # Pick a radial that has strong surviving rain, HB instability, AND MDS extinction behind it
    scores = []
    for i in range(sweep.reflectivity.shape[0]):
        ext_sev = int(
            np.sum(
                x_obs.att_obs.extinguished_mask[i, in_dom]
                & (np.ma.filled(sweep.reflectivity[i, in_dom], -999.0) >= 40.0)
            )
        )
        surv_sev = int(
            np.sum(
                (~x_obs.att_obs.extinguished_mask[i, in_dom])
                & (~np.ma.getmaskarray(sweep.reflectivity[i, in_dom]))
                & (np.ma.filled(sweep.reflectivity[i, in_dom], -999.0) >= 40.0)
            )
        )
        hb_bad = int(np.sum(hb.unstable_mask[i, in_dom]))
        if surv_sev >= 80 and ext_sev >= 30 and hb_bad >= 20:
            scores.append((min(surv_sev, 160) + min(ext_sev, 120), i))
    ray_idx = max(scores)[1] if scores else int(np.argmax(np.sum(hb.unstable_mask[:, in_dom], axis=1)))
    az_deg = float(sweep.azimuth_deg[ray_idx])

    r = sweep.range_km[in_dom]
    z_true = sweep.reflectivity[ray_idx, in_dom]
    z_obs = x_obs.att_obs.z_obs_dbz[ray_idx, in_dom]
    z_hb = hb.z_corr_dbz[ray_idx, in_dom]
    z_zp = zp.z_corr_dbz[ray_idx, in_dom]
    mds = x_obs.att_obs.mds_curve_dbz[in_dom]
    ext = x_obs.att_obs.extinguished_mask[ray_idx, in_dom]

    phi_true = x_obs.phi_dp_true_deg[ray_idx, in_dom]
    phi_obs = x_obs.phi_dp_obs_deg[ray_idx, in_dom]
    phi_filt = zp.phi_dp_filtered_deg[ray_idx, in_dom] if zp.phi_dp_filtered_deg is not None else np.full_like(r, np.nan)

    pia_true = x_obs.att_obs.pia_h_db[ray_idx, in_dom]
    pia_hb = hb.pia_h_est_db[ray_idx, in_dom]
    pia_zp = zp.pia_h_est_db[ray_idx, in_dom]

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.8), sharex=True, facecolor=BG)
    fig.suptitle(
        f"{sweep.site} Radial Physics Cross-Section (Azimuth {az_deg:.1f}°, Elevation {sweep.elevation_deg:.2f}°)\n"
        f"Hitschfeld–Bordan Pole Singularity vs. ZPHI Stability vs. MDS Extinction Wall",
        color=FG,
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    ext_idx = np.flatnonzero(ext)
    r_ext_start = float(r[ext_idx[0]]) if ext_idx.size else None

    for ax in axes:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.grid(True, color=RING_COLOR, ls="--", lw=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_edgecolor(RING_COLOR)
        if r_ext_start is not None:
            ax.axvspan(r_ext_start, lim_km, color="#f85149", alpha=0.10, label="_nolegend_")
            ax.axvline(r_ext_start, color="#f85149", ls=":", lw=1.1, alpha=0.85)

    # Panel 1: Reflectivity
    ax = axes[0]
    ax.plot(r, z_true, color="#58a6ff", lw=2.0, label="S-Band Ground Truth Z")
    ax.plot(r, z_obs, color="#8b949e", lw=1.3, alpha=0.9, label="Raw X-Band Observed Z")
    ax.plot(r, z_hb, color="#d29922", lw=1.5, ls="--", label="Hitschfeld–Bordan (diverges)")
    ax.plot(r, z_zp, color="#3fb950", lw=1.8, label="ZPHI Recovered Z")
    ax.plot(r, mds, color="#f85149", lw=1.1, ls="-.", label="X-Band MDS Floor")
    ax.set_ylabel("Reflectivity (dBZ)", color=FG, fontsize=9.5)
    ax.set_ylim(-15, 95)
    ax.legend(loc="upper left", fontsize=8.0, facecolor=BG, edgecolor=RING_COLOR, labelcolor=FG, ncol=3)
    if r_ext_start is not None:
        ax.text(
            r_ext_start + 1.5,
            82,
            f"Signal Extinguished < MDS (r ≥ {r_ext_start:.0f} km)\n1D ZPHI blind — S-band core still 40–55 dBZ!",
            color="#ff7b72",
            fontsize=8.3,
            fontweight="bold",
        )

    # Panel 2: Phi_DP
    ax = axes[1]
    ax.plot(r, phi_obs, color="#a371f7", lw=0.9, alpha=0.65, label="Noisy X-Band Φ_DP (incl. δ_hv + SNR noise)")
    ax.plot(r, phi_true, color="#58a6ff", lw=1.8, label="True Propagation Φ_DP,X")
    ax.plot(r, phi_filt, color="#3fb950", lw=1.8, ls="--", label="ZPHI Filtered Isotonic Φ_DP")
    ax.set_ylabel("Differential Phase Φ_DP (°)", color=FG, fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8.0, facecolor=BG, edgecolor=RING_COLOR, labelcolor=FG, ncol=3)

    # Panel 3: Two-Way PIA
    ax = axes[2]
    ax.plot(r, pia_true, color="#58a6ff", lw=2.0, label="True Two-Way PIA_H (dB)")
    ax.plot(r, pia_hb, color="#d29922", lw=1.5, ls="--", label="Hitschfeld–Bordan PIA_H (clamped at 60 dB)")
    ax.plot(r, pia_zp, color="#3fb950", lw=1.8, label="ZPHI Estimated PIA_H (freezes past MDS)")
    ax.set_ylabel("Two-Way PIA_H (dB)", color=FG, fontsize=9.5)
    ax.set_xlabel("Range from Radar (km)", color=FG, fontsize=9.5)
    ax.set_xlim(0, lim_km)
    ax.set_ylim(0, min(110.0, max(65.0, float(np.max(pia_true)) * 1.08)))
    ax.legend(loc="upper left", fontsize=8.0, facecolor=BG, edgecolor=RING_COLOR, labelcolor=FG, ncol=3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)
    return az_deg


def plot_kddc_clutter_4panel(
    sweep: DualPolSweep,
    res: ClutterExcisionResult,
    metrics: dict,
    out_path: Path,
    lim_km: float = 75.0,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 12.0), facecolor=BG)
    fig.suptitle(
        f"Classical Dual-Pol Fuzzy-Logic Clutter Excision — KDDC Dodge City, KS (2016-05-24 23:28Z)\n"
        f"5 Real Wind Farms Cleanly Removed vs. False Carveout of Tornado Debris / Giant Hail Core",
        color=FG,
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    z = np.ma.filled(sweep.reflectivity, np.nan)
    rho = np.ma.filled(sweep.rho_hv, np.nan)
    z_valid = ~np.ma.getmaskarray(sweep.reflectivity)

    # Panel 1: Raw Z with Wind Farm & Supercell ROI annotations
    ax = axes[0, 0]
    _style_ppi_ax(ax, (-lim_km, lim_km), (-lim_km, lim_km), "1. Raw KDDC Reflectivity Z (5 Wind Farms + Supercell)")
    m0 = ax.pcolormesh(sweep.x_km, sweep.y_km, sweep.reflectivity, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True)
    for wf_name, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
        short = wf_name.split("_")[0]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#3fb950", lw=1.2, ls="--"))
        ax.text(
            x0,
            y1 + 1.4,
            short,
            color="#3fb950",
            fontsize=7.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=BG, edgecolor="none", alpha=0.75),
        )
    c0 = fig.colorbar(m0, ax=ax, fraction=0.044, pad=0.03)
    c0.set_label("dBZ", color=MUTED, fontsize=8.5)
    c0.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
    c0.outline.set_edgecolor(RING_COLOR)
    _add_badge(ax, "Green dashed: 5 verified KS wind farms\nMax wind-farm echo: 67.5 dBZ (false storm!)", edge="#3fb950")

    # Panel 2: Excised + Inpainted Z
    ax = axes[0, 1]
    _style_ppi_ax(ax, (-lim_km, lim_km), (-lim_km, lim_km), f"2. Fuzzy-Logic CMD Excised + Inpainted Z (thr={res.config.score_threshold:.2f})")
    m1 = ax.pcolormesh(sweep.x_km, sweep.y_km, res.z_inpainted_dbz, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True)
    for wf_name, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#3fb950", lw=0.9, ls=":"))
    c1 = fig.colorbar(m1, ax=ax, fraction=0.044, pad=0.03)
    c1.set_label("dBZ", color=MUTED, fontsize=8.5)
    c1.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
    c1.outline.set_edgecolor(RING_COLOR)
    wf_ov = metrics["wind_farms_overall"]
    sp_ov = metrics["supercell_preservation"]
    _add_badge(
        ax,
        f"Wind-farm recall: {wf_ov['excised_recall_pct']:.1f}% ({wf_ov['cleanly_blanked_pct']:.1f}% blanked)\n"
        f"Clear-air bio clutter excised: {metrics['clear_air_bio_clutter']['excised_pct']:.1f}%",
        edge="#58a6ff",
    )

    # Panel 3: Fuzzy Clutter Score
    ax = axes[1, 0]
    _style_ppi_ax(ax, (-lim_km, lim_km), (-lim_km, lim_km), "3. Fuzzy-Logic Clutter Likelihood Score S ∈ [0, 1]")
    score_ma = np.ma.masked_invalid(res.clutter_score)
    m2 = ax.pcolormesh(sweep.x_km, sweep.y_km, score_ma, cmap="magma", vmin=0.0, vmax=1.0, shading="auto", rasterized=True)
    c2 = fig.colorbar(m2, ax=ax, fraction=0.044, pad=0.03)
    c2.set_label("Clutter Score", color=MUTED, fontsize=8.5)
    c2.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
    c2.outline.set_edgecolor(RING_COLOR)
    _add_badge(ax, "Features: ρ_hv, SD(Z), SD(Z_DR), SD(Φ_DP), |v|/SD(v)\nNote elevated score inside central supercell TDS!", edge="#a371f7")

    # Panel 4: Categorical Diagnostic Map (Weather preserved vs Clutter excised vs FALSE Supercell Carveout!)
    ax = axes[1, 1]
    _style_ppi_ax(ax, (-lim_km, lim_km), (-lim_km, lim_km), "4. Excision Outcome: Clean Clutter Removal vs. Hail/TDS Carveout")
    cat = np.zeros_like(z, dtype=np.int32)
    # 1: Preserved weather (Z >= 15, not excised)
    cat[z_valid & (z >= 15.0) & (~res.clutter_mask)] = 1
    # 2: Correctly excised clutter (clutter outside high-Z severe cores)
    cat[z_valid & res.clutter_mask & (z < 45.0)] = 2
    # Also mark high-Z wind-farm gates (inside WF ROIs) as 2 (correct wind-farm excision!)
    wf_mask = np.zeros_like(z_valid, dtype=bool)
    for box in KDDC_WIND_FARM_ROIS.values():
        wf_mask |= (sweep.x_km >= box[0]) & (sweep.x_km <= box[1]) & (sweep.y_km >= box[2]) & (sweep.y_km <= box[3])
    cat[z_valid & res.clutter_mask & wf_mask] = 2
    # 3: FALSE CARVEOUT of severe meteorological core (Z >= 45 outside wind farms!)
    storm_mask = np.zeros_like(z_valid, dtype=bool)
    for box in KDDC_STORM_ROIS.values():
        storm_mask |= (sweep.x_km >= box[0]) & (sweep.x_km <= box[1]) & (sweep.y_km >= box[2]) & (sweep.y_km <= box[3])
    false_carve = z_valid & res.clutter_mask & storm_mask & (z >= 45.0)
    cat[false_carve] = 3

    cat_ma = np.ma.masked_equal(cat, 0)
    cmap_cat = ListedColormap(["#2f81f7", "#3fb950", "#ff3b6b"])
    m3 = ax.pcolormesh(sweep.x_km, sweep.y_km, cat_ma, cmap=cmap_cat, vmin=0.5, vmax=3.5, shading="auto", rasterized=True)
    c3 = fig.colorbar(m3, ax=ax, ticks=[1, 2, 3], fraction=0.044, pad=0.03)
    c3.ax.set_yticklabels(["Kept Weather", "Excised Clutter", "False Core\nCarveout"], color=FG, fontsize=7.8)
    c3.outline.set_edgecolor(RING_COLOR)
    _add_badge(
        ax,
        f"Supercell core (≥45 dBZ) carved: {sp_ov['core_false_carveout_pct']:.1f}%\n"
        f"Low-ρ_hv Hail/TDS carved: {sp_ov['low_rho_hail_tds_false_carveout_pct']:.1f}% "
        f"({int(np.sum(false_carve & (rho < 0.88))):,}/{sp_ov['low_rho_hail_tds_gates']:,} gates!)",
        edge="#ff3b6b",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def plot_kddc_zoom_and_pareto(
    sweep: DualPolSweep,
    res_main: ClutterExcisionResult,
    sweep_curve: list[dict],
    naive_metrics: dict,
    out_path: Path,
) -> None:
    """Side-by-side zoomed failure view (TDS vs. Wind Farms) + classical Pareto tradeoff curve."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.0, 6.2), facecolor=BG)
    fig.suptitle(
        "Why Classical Dual-Pol Clutter Excision Hits a Pareto Wall on KDDC\n"
        "Tornado Debris / Giant Hail (Low ρ_hv, High SD(Z_DR)/SD(Φ_DP)) Overlaps Wind-Turbine Signatures",
        color=FG,
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )

    # Left: Zoomed view on Central Tornadic Supercell + surrounding WF1, WF2, WF3, WF4
    xlim = (-44.0, 30.0)
    ylim = (-24.0, 24.0)
    _style_ppi_ax(ax0, xlim, ylim, "Close-Up: Central Supercell TDS vs. Adjacent Wind Farms")

    z = np.ma.filled(sweep.reflectivity, np.nan)
    z_valid = ~np.ma.getmaskarray(sweep.reflectivity)
    # Background: raw Z in muted grayscale/viridis, then overlay diagnostic masks
    ax0.pcolormesh(sweep.x_km, sweep.y_km, sweep.reflectivity, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", alpha=0.55, rasterized=True)

    wf_mask = np.zeros_like(z_valid, dtype=bool)
    for wf_name, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
        if x1 >= xlim[0] and x0 <= xlim[1] and y1 >= ylim[0] and y0 <= ylim[1]:
            wf_mask |= (sweep.x_km >= x0) & (sweep.x_km <= x1) & (sweep.y_km >= y0) & (sweep.y_km <= y1)
            ax0.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#3fb950", lw=1.3, ls="--"))
            ax0.text(x0 + 0.5, y1 + 0.8, wf_name.replace("_", " "), color="#3fb950", fontsize=7.2, fontweight="bold")

    storm_c = KDDC_STORM_ROIS["Central_Tornadic_Supercell"]
    c_mask = (
        (sweep.x_km >= storm_c[0])
        & (sweep.x_km <= storm_c[1])
        & (sweep.y_km >= storm_c[2])
        & (sweep.y_km <= storm_c[3])
    )
    wf_exc = z_valid & wf_mask & (z >= 25.0) & res_main.clutter_mask
    tds_carve = z_valid & c_mask & (z >= 45.0) & res_main.clutter_mask

    # Plot highlights cleanly via pcolormesh masked arrays
    ax0.pcolormesh(
        sweep.x_km, sweep.y_km, np.ma.masked_where(~wf_exc, np.ones_like(z)),
        cmap=ListedColormap(["#3fb950"]), vmin=0.5, vmax=1.5, shading="auto", alpha=0.92, rasterized=True,
    )
    ax0.pcolormesh(
        sweep.x_km, sweep.y_km, np.ma.masked_where(~tds_carve, np.ones_like(z)),
        cmap=ListedColormap(["#ff3b6b"]), vmin=0.5, vmax=1.5, shading="auto", alpha=0.95, rasterized=True,
    )
    ax0.annotate(
        "Falsely Carved\nSupercell TDS / Hail\n(Z≥45 dBZ, low ρ_hv)",
        xy=(-9.0, -9.0),
        xytext=(-18.0, -21.5),
        color="#ff7b72",
        fontsize=8.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#ff3b6b", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor="#ff3b6b", alpha=0.9),
    )

    # Right: Classical Tradeoff / Pareto Curve
    ax1.set_facecolor(PANEL_BG)
    ax1.grid(True, color=RING_COLOR, ls="--", lw=0.65, alpha=0.75)
    for sp in ax1.spines.values():
        sp.set_edgecolor(RING_COLOR)
    ax1.tick_params(colors=MUTED, labelsize=8.5)

    xs = [pt["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"] for pt in sweep_curve]
    ys = [pt["wind_farms_overall"]["excised_recall_pct"] for pt in sweep_curve]
    thrs = [pt["threshold"] for pt in sweep_curve]

    ax1.plot(xs, ys, "-o", color="#58a6ff", lw=2.2, ms=6.5, label="Classical Dual-Pol Fuzzy CMD (sweep thr)")
    for x, y, t in zip(xs, ys, thrs):
        offset = (7, -3) if t not in (0.40, 0.35) else (7, -9)
        ax1.annotate(
            f"t={t:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=offset,
            color=FG,
            fontsize=8.0,
            family="monospace",
        )

    # Highlight naive rho_hv baseline
    nx = naive_metrics["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"]
    ny = naive_metrics["wind_farms_overall"]["excised_recall_pct"]
    ax1.scatter([nx], [ny], color="#f85149", marker="X", s=130, zorder=5, label="Naive ρ_hv < 0.88 Gate")
    ax1.annotate(
        "Naive ρ_hv < 0.88\n(100% TDS carved,\n68.6% WF recall)",
        (nx, ny),
        textcoords="offset points",
        xytext=(-130, 18),
        color="#ff7b72",
        fontsize=8.0,
        arrowprops=dict(arrowstyle="->", color="#f85149", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor="#f85149", alpha=0.88),
    )

    # Highlight ideal AI+Physics target corner
    ax1.scatter([3.0], [97.0], color="#3fb950", marker="*", s=220, zorder=6, label="Week 3 AI+Physics Target Corner")
    ax1.annotate(
        "Target: ≥95% Wind-Farm Excision\nwith <5% Hail/TDS Carveout",
        (3.0, 97.0),
        textcoords="offset points",
        xytext=(12, 8),
        color="#3fb950",
        fontsize=8.1,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor="#3fb950", alpha=0.90),
    )

    ax1.set_title("Classical Pareto Wall: Wind-Farm Recall vs. Hail/TDS Preservation", color=FG, fontsize=10.5, fontweight="bold", pad=8)
    ax1.set_xlabel("False Carveout of Low-ρ_hv Supercell Hail / TDS Gates (%)", color=FG, fontsize=9.0)
    ax1.set_ylabel("5-Wind-Farm Excision Recall on Z ≥ 25 dBZ (%)", color=FG, fontsize=9.0)
    ax1.set_xlim(-2, 106)
    ax1.set_ylim(60, 106)
    ax1.legend(loc="lower right", fontsize=8.2, facecolor=BG, edgecolor=RING_COLOR, labelcolor=FG)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    out_dir = ROOT / "out" / "day2"
    out_dir.mkdir(parents=True, exist_ok=True)

    scorecard: dict = {
        "attenuation_baselines": {},
        "clutter_baselines": {},
        "outputs": [],
    }

    sweeps: dict[str, DualPolSweep] = {}
    for case in CASES:
        slug = case["slug"]
        path = raw_dir / case["filename"]
        print(f"==> Loading {slug.upper()} from {path.name}")
        sweep = load_nexrad_sweep(path, target_elev_deg=0.5)
        sweeps[slug] = sweep

        # 1. X-Band Attenuation Recovery Baselines (HB vs ZPHI)
        x_obs = simulate_xband_with_noisy_phidp(
            sweep.reflectivity,
            sweep.zdr,
            sweep.range_km,
            rho_hv=sweep.rho_hv,
            seed=42 if slug == "kfws" else 43,
        )
        hb_res = hitschfeld_bordan_recovery(
            x_obs.att_obs.z_obs_dbz,
            x_obs.att_obs.zdr_obs_db,
            sweep.range_km,
            rho_hv=sweep.rho_hv,
        )
        zp_res = zphi_recovery(
            x_obs.att_obs.z_obs_dbz,
            x_obs.att_obs.zdr_obs_db,
            x_obs.phi_dp_obs_deg,
            sweep.range_km,
            rho_hv=sweep.rho_hv,
        )

        hb_metrics = evaluate_attenuation_recovery(
            x_obs, hb_res, sweep.range_km, case["lim_km"], rho_hv=sweep.rho_hv, zdr_true_db=sweep.zdr
        )
        zp_metrics = evaluate_attenuation_recovery(
            x_obs, zp_res, sweep.range_km, case["lim_km"], rho_hv=sweep.rho_hv, zdr_true_db=sweep.zdr
        )

        att_png = out_dir / f"{slug}_attenuation_recovery_comparison.png"
        plot_attenuation_recovery_4panel(
            sweep, x_obs, hb_res, zp_res, hb_metrics, zp_metrics, case["label"], case["lim_km"], att_png
        )
        scorecard["outputs"].append(str(att_png.relative_to(ROOT)))

        radial_az = None
        if slug == "kfws":
            rad_png = out_dir / "kfws_radial_diagnostics.png"
            radial_az = plot_radial_diagnostics(sweep, x_obs, hb_res, zp_res, case["lim_km"], rad_png)
            scorecard["outputs"].append(str(rad_png.relative_to(ROOT)))

        scorecard["attenuation_baselines"][slug] = {
            "site": sweep.site,
            "timestamp": sweep.timestamp,
            "domain_lim_km": case["lim_km"],
            "sim_params": {
                "gamma_h_db_per_deg": x_obs.gamma_h_true_db_per_deg,
                "z_cal_bias_db": x_obs.z_cal_bias_db,
                "z_noise_std_db": 0.5,
                "phi_noise_std_deg": 2.0,
                "dsd_gamma_rel_std": 0.08,
                "add_delta_hv": True,
            },
            "hitschfeld_bordan": hb_metrics,
            "zphi": zp_metrics,
            "diagnostic_radial_az_deg": round(radial_az, 1) if radial_az is not None else None,
        }

    # 2. Dual-Pol Fuzzy-Logic Wind-Farm Clutter Excision Baseline on KDDC (+ KFWS check)
    kddc = sweeps["kddc"]
    print("==> Running Dual-Pol Fuzzy-Logic Clutter Excision on KDDC")
    kddc_tex = extract_dualpol_textures(kddc)
    naive_res = run_naive_rhohv_clutter_excision(kddc, rho_threshold=0.88, textures=kddc_tex)
    naive_metrics = evaluate_kddc_clutter_baseline(kddc, naive_res, lim_km=100.0)

    thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    pareto_curve = []
    fuzzy_main_res = None
    fuzzy_main_metrics = None
    for thr in thresholds:
        cfg = FuzzyClutterConfig(name=f"fuzzy_cmd_t{int(round(thr * 100))}", score_threshold=thr)
        res = run_fuzzy_clutter_excision(kddc, config=cfg, textures=kddc_tex)
        m = evaluate_kddc_clutter_baseline(kddc, res, lim_km=100.0)
        pareto_curve.append(m)
        if abs(thr - 0.45) < 1e-6:
            fuzzy_main_res = res
            fuzzy_main_metrics = m

    assert fuzzy_main_res is not None and fuzzy_main_metrics is not None

    clutter_png = out_dir / "kddc_clutter_excision_comparison.png"
    plot_kddc_clutter_4panel(kddc, fuzzy_main_res, fuzzy_main_metrics, clutter_png, lim_km=75.0)
    scorecard["outputs"].append(str(clutter_png.relative_to(ROOT)))

    zoom_png = out_dir / "kddc_clutter_zoom_tradeoff.png"
    plot_kddc_zoom_and_pareto(kddc, fuzzy_main_res, pareto_curve, naive_metrics, zoom_png)
    scorecard["outputs"].append(str(zoom_png.relative_to(ROOT)))

    # Also evaluate fuzzy-logic clutter filter on KFWS bow echo (false-carveout sanity check)
    kfws = sweeps["kfws"]
    kfws_clutter_res = run_fuzzy_clutter_excision(kfws, config=FuzzyClutterConfig(name="fuzzy_cmd_t45", score_threshold=0.45))
    kfws_clutter_metrics = evaluate_generic_clutter_summary(kfws, kfws_clutter_res, lim_km=120.0)

    scorecard["clutter_baselines"] = {
        "kddc_naive_rhohv": naive_metrics,
        "kddc_fuzzy_cmd_t45": fuzzy_main_metrics,
        "kddc_fuzzy_pareto_sweep": [
            {
                "threshold": m["threshold"],
                "wind_farm_recall_pct": m["wind_farms_overall"]["excised_recall_pct"],
                "wind_farm_blanked_pct": m["wind_farms_overall"]["cleanly_blanked_pct"],
                "supercell_core_false_carveout_pct": m["supercell_preservation"]["core_false_carveout_pct"],
                "low_rho_hail_tds_false_carveout_pct": m["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
                "bio_clutter_excised_pct": m["clear_air_bio_clutter"]["excised_pct"],
            }
            for m in pareto_curve
        ],
        "kfws_fuzzy_cmd_t45": kfws_clutter_metrics,
    }

    metrics_path = out_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(scorecard, indent=2) + "\n")
    print(f"Saved scorecard -> {metrics_path}")
    print(json.dumps(scorecard, indent=2))


if __name__ == "__main__":
    main()
