"""Day 1 pipeline: fetch, inspect, and plot real NEXRAD Level-II dual-pol volumes
plus S-band truth -> X-band / Ku-band physical attenuation forward model.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cmweather  # noqa: F401  registers meteorological colormaps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.nexrad import DualPolSweep, fetch_nexrad_key, load_nexrad_sweep
from weather_dsp.physics import KU_BAND, X_BAND, simulate_band_attenuation

CASES = [
    {
        "slug": "kddc",
        "label": "KDDC Dodge City, KS — 2016-05-24 23:28Z (Supercell + Wind-Farm Clutter)",
        "s3_key": "2016/05/24/KDDC/KDDC20160524_232840_V06.gz",
        "lim_km": 100.0,
    },
    {
        "slug": "kfws",
        "label": "KFWS Dallas-Fort Worth, TX — 2024-05-28 11:21Z (Severe Bow Echo / Hail Core)",
        "s3_key": "2024/05/28/KFWS/KFWS20240528_112131_V06",
        "lim_km": 120.0,
    },
]

BG = "#0d1117"
PANEL_BG = "#11161f"
FG = "#e6edf3"
MUTED = "#8b949e"
RING_COLOR = "#30363d"


def _style_ppi_ax(ax: plt.Axes, lim_km: float, title: str) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_xlim(-lim_km, lim_km)
    ax.set_ylim(-lim_km, lim_km)
    ax.set_aspect("equal")
    ax.set_title(title, color=FG, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("East–West (km)", color=MUTED, fontsize=9)
    ax.set_ylabel("North–South (km)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(RING_COLOR)
    # Range rings every 25 km (or 30 km)
    step = 25.0 if lim_km <= 100 else 30.0
    theta = np.linspace(0, 2 * np.pi, 360)
    for r in np.arange(step, lim_km + 1, step):
        ax.plot(r * np.cos(theta), r * np.sin(theta), color=RING_COLOR, lw=0.7, ls="--", alpha=0.8)
    ax.axhline(0, color=RING_COLOR, lw=0.6, alpha=0.6)
    ax.axvline(0, color=RING_COLOR, lw=0.6, alpha=0.6)
    ax.plot(0, 0, marker="+", color="#ffffff", ms=6, mew=1.2)


def plot_dualpol_4panel(sweep: DualPolSweep, title: str, lim_km: float, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5), facecolor=BG)
    fig.suptitle(
        f"{title}\nElevation {sweep.elevation_deg:.2f}° | {sweep.reflectivity.shape[0]} rays × {sweep.reflectivity.shape[1]} gates",
        color=FG,
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    panels = [
        (axes[0, 0], sweep.reflectivity, "Reflectivity Z (dBZ)", "ChaseSpectral", -10, 75, "dBZ"),
        (axes[0, 1], sweep.velocity, "Radial Velocity v (m/s, Doppler Split-Cut)", "balance", -35, 35, "m/s"),
        (axes[1, 0], sweep.zdr, "Differential Reflectivity Z_DR (dB)", "HomeyerRainbow", -2, 6, "dB"),
        (axes[1, 1], sweep.rho_hv, "Correlation Coefficient ρ_hv", "plasma", 0.70, 1.02, "ρ_hv"),
    ]

    for ax, field, ptitle, cmap, vmin, vmax, unit in panels:
        _style_ppi_ax(ax, lim_km, ptitle)
        mesh = ax.pcolormesh(
            sweep.x_km,
            sweep.y_km,
            field,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading="auto",
            rasterized=True,
        )
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.044, pad=0.03)
        cbar.set_label(unit, color=MUTED, fontsize=9)
        cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
        cbar.outline.set_edgecolor(RING_COLOR)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def plot_attenuation_comparison(sweep: DualPolSweep, title: str, lim_km: float, out_path: Path) -> dict:
    obs_x = simulate_band_attenuation(
        sweep.reflectivity, sweep.zdr, sweep.range_km, band=X_BAND, rho_hv=sweep.rho_hv
    )
    obs_ku = simulate_band_attenuation(
        sweep.reflectivity, sweep.zdr, sweep.range_km, band=KU_BAND, rho_hv=sweep.rho_hv
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5), facecolor=BG)
    fig.suptitle(
        f"Physical Attenuation Forward Model — {title}\n"
        f"Real S-Band Ground Truth → Simulated X-Band (9.4 GHz) & Ku-Band (13.6 GHz) Observed Z",
        color=FG,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    pia_x_masked = np.ma.masked_where(np.ma.getmaskarray(sweep.reflectivity), obs_x.pia_h_db)

    panels = [
        (axes[0, 0], sweep.reflectivity, "S-Band Ground Truth Z (2.8 GHz)", "ChaseSpectral", -10, 75, "dBZ"),
        (axes[0, 1], obs_x.z_obs_dbz, "Simulated X-Band Observed Z (9.4 GHz)", "ChaseSpectral", -10, 75, "dBZ"),
        (axes[1, 0], obs_ku.z_obs_dbz, "Simulated Ku-Band Observed Z (13.6 GHz)", "ChaseSpectral", -10, 75, "dBZ"),
        (axes[1, 1], pia_x_masked, "X-Band Two-Way PIA_H (dB)", "inferno", 0, 35, "dB"),
    ]

    for ax, field, ptitle, cmap, vmin, vmax, unit in panels:
        _style_ppi_ax(ax, lim_km, ptitle)
        mesh = ax.pcolormesh(
            sweep.x_km,
            sweep.y_km,
            field,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading="auto",
            rasterized=True,
        )
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.044, pad=0.03)
        cbar.set_label(unit, color=MUTED, fontsize=9)
        cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
        cbar.outline.set_edgecolor(RING_COLOR)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)

    # Compute sharp quantitative stats inside lim_km
    in_domain = (sweep.range_km[None, :] <= lim_km)
    z_true = sweep.reflectivity
    z_valid = (~np.ma.getmaskarray(z_true)) & in_domain
    severe_mask = z_valid & (np.ma.filled(z_true, -999.0) >= 40.0)

    def _band_stats(obs) -> dict:
        severe_total = int(np.sum(severe_mask))
        severe_surv = severe_mask & (~obs.extinguished_mask)
        severe_ext = int(np.sum(severe_mask & obs.extinguished_mask))
        severe_dropped_10db = int(np.sum(severe_mask & (obs.pia_h_db >= 10.0)))
        return {
            "max_pia_db_in_domain": round(float(np.max(obs.pia_h_db[z_valid])) if np.any(z_valid) else 0.0, 2),
            "p95_pia_db_on_severe": round(float(np.percentile(obs.pia_h_db[severe_mask], 95)) if severe_total else 0.0, 2),
            "severe_gates_ge_40dbz": severe_total,
            "severe_pct_attenuated_ge_10db": round(100.0 * severe_dropped_10db / max(severe_total, 1), 1),
            "severe_pct_extinguished_below_mds": round(100.0 * severe_ext / max(severe_total, 1), 1),
            "total_weather_pct_extinguished": round(
                100.0 * float(np.sum(z_valid & obs.extinguished_mask)) / max(int(np.sum(z_valid)), 1), 1
            ),
            "mean_pia_db_on_surviving_severe": round(
                float(np.mean(obs.pia_h_db[severe_surv])) if np.any(severe_surv) else 0.0,
                2,
            ),
        }

    return {
        "x_band": _band_stats(obs_x),
        "ku_band": _band_stats(obs_ku),
    }


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    out_dir = ROOT / "out" / "day1"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for case in CASES:
        print(f"==> Processing {case['slug'].upper()}: {case['s3_key']}")
        path = fetch_nexrad_key(case["s3_key"], raw_dir)
        sweep = load_nexrad_sweep(path, target_elev_deg=0.5)

        dualpol_png = out_dir / f"{case['slug']}_dualpol_ppi.png"
        plot_dualpol_4panel(sweep, case["label"], case["lim_km"], dualpol_png)

        att_png = out_dir / f"{case['slug']}_sband_vs_x_ku_attenuation.png"
        att_stats = plot_attenuation_comparison(sweep, case["label"], case["lim_km"], att_png)

        in_dom = (~np.ma.getmaskarray(sweep.reflectivity)) & (sweep.range_km[None, :] <= case["lim_km"])
        z_vals = np.ma.filled(sweep.reflectivity, np.nan)[in_dom]
        rho_vals = np.ma.filled(sweep.rho_hv, np.nan)[in_dom]
        low_rho_clutter_gates = int(np.sum((z_vals >= 15.0) & (rho_vals < 0.85)))

        summary[case["slug"]] = {
            "site": sweep.site,
            "timestamp": sweep.timestamp,
            "elevation_deg": round(sweep.elevation_deg, 2),
            "shape": list(sweep.reflectivity.shape),
            "max_z_dbz_in_domain": round(float(np.nanmax(z_vals)), 1),
            "low_rho_nonmeteorological_gates": low_rho_clutter_gates,
            "attenuation": att_stats,
            "outputs": [str(dualpol_png.relative_to(ROOT)), str(att_png.relative_to(ROOT))],
        }
        print(json.dumps(summary[case["slug"]], indent=2))

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
