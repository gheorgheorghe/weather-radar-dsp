"""Train, evaluate, export (ONNX FP32/INT8), and visualize Dual-Band X + Ku PolarAttenuationUNetV2.

Trains strictly on `data/processed/patches_v2/attenuation_v2_train.npz` (85 full 360-deg sweeps:
51 X-band + 34 Ku-band across 17 site-disjoint storms), selects checkpoint strictly on
`attenuation_v2_val.npz` (`KLSX`, `KLBB`), and evaluates zero-shot on:
  1. Held-out X-band (9.4 GHz) `KFWS` & `KDDC` vs. Classical ZPHI & v1 PolarAttenuationUNet.
  2. Held-out Ku-band (13.6 GHz) `KFWS` & `KDDC` vs. Raw Ku, Ku-ZPHI, & X-only v1.
  3. Real Hardware Furuno X-band (`0080_20210730` convective & `2006_20220324` 0.5-deg clutter).
  4. Edge compute & latency benchmark (GPU FP32/FP16/BF16, CPU FP32, ONNX FP32, ONNX INT8).

Outputs under `out/day4_v2/` (never modifying `out/day4/*`, `scripts/build_*`, or `docs/*`),
and cleanly appends `"multiband_v2"` + Ku-band v2 entries into
`out/day4_real_xband/real_xband_metrics.json` while preserving all existing keys intact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import cmweather  # noqa: F401  registers ChaseSpectral
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.attenuation_baselines import zphi_recovery
from weather_dsp.dataset import (
    AttenuationSimConfig,
    build_attenuation_sweep_sample,
    load_standardized_sweep,
)
from weather_dsp.models_attenuation import (
    load_attenuation_checkpoint,
    predict_attenuation_sweep,
)
from weather_dsp.models_attenuation_v2 import (
    AttenuationV2SweepDataset,
    AttenuationV2TrainConfig,
    PolarAttenuationUNetV2,
    build_real_furuno_v2_inputs,
    export_and_benchmark_attenuation_v2,
    load_attenuation_v2_checkpoint,
    predict_attenuation_v2_sweep,
    score_attenuation_v2_sweep,
    train_attenuation_v2_model,
)
from weather_dsp.physics import X_BAND
from weather_dsp.real_xband import (
    OBS_BG,
    OBS_GRID,
    OBS_INK,
    OBS_MUTED,
    OBS_PANEL_BG,
    OBS_SERIES,
    build_kuband_sweep_sample,
    derive_kuband_gamma_h,
    load_furuno_xband_sweep,
)

BAND_LABELS = {0: ("xband", "X-Band", "9.4 GHz"), 1: ("kuband", "Ku-Band", "13.6 GHz")}
EVAL_LIMS = {
    "klsx_quadstate_2021": 120.0,
    "klbb_matador_2023": 120.0,
    "kfws_bowecho_2024": 120.0,
    "kddc_supercell_2016": 100.0,
}


# =============================================================================
# Real Hardware Furuno X-Band Evaluation for Dual-Band V2
# =============================================================================


def evaluate_real_furuno_v2(
    path: Path,
    model_v2: PolarAttenuationUNetV2,
    gamma_h_db_per_deg: float = 0.28,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run Classical ZPHI & zero-shot Dual-Band V2 on a real hardware Furuno X-band sweep."""
    sweep = load_furuno_xband_sweep(path)
    valid = sweep.valid_mask

    z_ma = np.ma.masked_array(sweep.z_obs_dbz, mask=~valid)
    zdr_ma = np.ma.masked_array(sweep.zdr_obs_db, mask=(~valid) | (~np.isfinite(sweep.zdr_obs_db)))
    dphi_ma = np.ma.masked_array(sweep.delta_phi_dp_deg, mask=(~valid) | (~np.isfinite(sweep.delta_phi_dp_deg)))
    rho_ma = np.ma.masked_array(sweep.rho_hv, mask=(~valid) | (~np.isfinite(sweep.rho_hv)))

    zphi_res = zphi_recovery(
        z_obs_dbz=z_ma,
        zdr_obs_db=zdr_ma,
        phi_dp_obs_deg=dphi_ma,
        range_km=sweep.range_km,
        band=X_BAND,
        rho_hv=rho_ma,
        gamma_h_db_per_deg=gamma_h_db_per_deg,
    )
    zphi_z = np.ma.filled(zphi_res.z_corr_dbz, np.nan).astype(np.float64)
    zphi_pia = zphi_res.pia_h_est_db.astype(np.float64)

    inputs_10 = build_real_furuno_v2_inputs(sweep, zphi_res, freq_ghz=X_BAND.freq_ghz, gamma_h_nominal=gamma_h_db_per_deg)
    ai_preds = predict_attenuation_v2_sweep(model_v2, inputs_10, device=device, use_amp=False)
    z_ai = ai_preds["z_pred_dbz"].astype(np.float64)
    pia_ai = ai_preds["pia_pred_db"].astype(np.float64)
    a_h_ai = ai_preds["a_h_pred_db_per_km"].astype(np.float64)

    in_dom = sweep.in_radar_range[None, :]
    hr_rain = (
        valid
        & in_dom
        & np.isfinite(sweep.delta_phi_dp_deg)
        & np.isfinite(sweep.rho_hv)
        & (sweep.rho_hv >= 0.92)
        & (sweep.z_obs_dbz >= 15.0)
    )
    pia_phys_phi = gamma_h_db_per_deg * np.maximum(sweep.delta_phi_dp_deg, 0.0)

    def _pia_consistency(est: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        if int(np.sum(mask)) < 10:
            return {"count": int(np.sum(mask)), "pearson_r": None, "rmse_db": None, "mae_db": None, "bias_db": None}
        e = est[mask]
        r = ref[mask]
        std_e = float(np.std(e))
        std_r = float(np.std(r))
        corr = float(np.corrcoef(e, r)[0, 1]) if (std_e > 1e-6 and std_r > 1e-6) else 0.0
        diff = e - r
        return {
            "count": int(np.sum(mask)),
            "pearson_r": round(corr, 3),
            "rmse_db": round(float(np.sqrt(np.mean(diff ** 2))), 2),
            "mae_db": round(float(np.mean(np.abs(diff))), 2),
            "bias_db": round(float(np.mean(diff)), 2),
            "max_est_db": round(float(np.max(e)), 2),
            "max_ref_db": round(float(np.max(r)), 2),
        }

    sev_surv = valid & in_dom & (sweep.z_obs_dbz >= 35.0) & np.isfinite(zphi_z)
    if np.any(sev_surv):
        dz = z_ai[sev_surv] - zphi_z[sev_surv]
        sev_consist = {
            "count": int(np.sum(sev_surv)),
            "ai_vs_zphi_rmse_db": round(float(np.sqrt(np.mean(dz ** 2))), 2),
            "ai_vs_zphi_mae_db": round(float(np.mean(np.abs(dz))), 2),
            "ai_vs_zphi_bias_db": round(float(np.mean(dz)), 2),
            "mean_raw_z_dbz": round(float(np.mean(sweep.z_obs_dbz[sev_surv])), 2),
            "mean_zphi_gain_db": round(float(np.mean(zphi_z[sev_surv] - sweep.z_obs_dbz[sev_surv])), 2),
            "mean_ai_gain_db": round(float(np.mean(z_ai[sev_surv] - sweep.z_obs_dbz[sev_surv])), 2),
        }
    else:
        sev_consist = {"count": 0, "ai_vs_zphi_rmse_db": None}

    kdp_heavy = valid & np.isfinite(sweep.kdp_deg_per_km) & (sweep.kdp_deg_per_km > 3.0)
    behind_heavy = np.maximum.accumulate(kdp_heavy, axis=1)
    att_farside = (
        behind_heavy
        & valid
        & in_dom
        & (sweep.z_obs_dbz >= 10.0)
        & (sweep.z_obs_dbz < 40.0)
        & np.isfinite(sweep.rho_hv)
        & (sweep.rho_hv >= 0.85)
    )
    if np.any(att_farside):
        z_raw_fs = sweep.z_obs_dbz[att_farside]
        z_zphi_fs = zphi_z[att_farside]
        z_ai_fs = z_ai[att_farside]
        farside_stats = {
            "count": int(np.sum(att_farside)),
            "mean_raw_z_dbz": round(float(np.mean(z_raw_fs)), 2),
            "mean_zphi_z_dbz": round(float(np.mean(z_zphi_fs)), 2),
            "mean_ai_z_dbz": round(float(np.mean(z_ai_fs)), 2),
            "mean_zphi_gain_db": round(float(np.mean(z_zphi_fs - z_raw_fs)), 2),
            "mean_ai_gain_db": round(float(np.mean(z_ai_fs - z_raw_fs)), 2),
            "zphi_promoted_ge_40dbz_gates": int(np.sum(z_zphi_fs >= 40.0)),
            "zphi_promoted_ge_40dbz_pct": round(100.0 * float(np.mean(z_zphi_fs >= 40.0)), 1),
            "ai_promoted_ge_40dbz_gates": int(np.sum(z_ai_fs >= 40.0)),
            "ai_promoted_ge_40dbz_pct": round(100.0 * float(np.mean(z_ai_fs >= 40.0)), 1),
        }
    else:
        farside_stats = {
            "count": 0,
            "mean_raw_z_dbz": None,
            "mean_zphi_z_dbz": None,
            "mean_ai_z_dbz": None,
            "mean_zphi_gain_db": None,
            "mean_ai_gain_db": None,
            "zphi_promoted_ge_40dbz_gates": 0,
            "zphi_promoted_ge_40dbz_pct": 0.0,
            "ai_promoted_ge_40dbz_gates": 0,
            "ai_promoted_ge_40dbz_pct": 0.0,
        }

    pia_monotonic_ai = bool(np.all(np.diff(pia_ai, axis=1) >= -1e-4) and np.all(a_h_ai >= -1e-6))
    pia_monotonic_zphi = bool(np.all(np.diff(zphi_pia, axis=1) >= -1e-4))
    all_finite = bool(np.all(np.isfinite(z_ai)) and np.all(np.isfinite(pia_ai)) and np.all(np.isfinite(a_h_ai)))

    clear_or_blind = (~valid) & in_dom
    n_nonvalid = int(np.sum(clear_or_blind))
    if n_nonvalid > 0:
        margin_viol = (z_ai - pia_ai - sweep.mds_curve_dbz[None, :])[clear_or_blind]
        mds_compliant_pct = round(100.0 * float(np.mean(margin_viol <= 2.0)), 2)
        mds_mean_excess_db = round(float(np.mean(np.maximum(margin_viol - 1.5, 0.0))), 3)
        fa_z15_pct = round(100.0 * float(np.mean(z_ai[clear_or_blind] >= 15.0)), 3)
        fa_z40_pct = round(100.0 * float(np.mean(z_ai[clear_or_blind] >= 40.0)), 4)
    else:
        mds_compliant_pct = 100.0
        mds_mean_excess_db = 0.0
        fa_z15_pct = 0.0
        fa_z40_pct = 0.0

    return {
        "metadata": {
            "filename": sweep.filename,
            "furuno_version": sweep.furuno_version,
            "timestamp": sweep.timestamp,
            "elevation_deg": sweep.elevation_deg,
            "empirical_mds_1km_dbz": sweep.mds_1km_dbz,
            "gamma_h_db_per_deg": gamma_h_db_per_deg,
            "valid_echo_gates": int(np.sum(valid & in_dom)),
            "in_range_gates": int(np.sum(np.broadcast_to(in_dom, valid.shape))),
        },
        "pia_vs_gamma_dphi_high_rho": {
            "zphi": _pia_consistency(zphi_pia, pia_phys_phi, hr_rain),
            "polar_attenuation_unet_v2_zeroshot": _pia_consistency(pia_ai, pia_phys_phi, hr_rain),
        },
        "surviving_severe_z35_consistency": sev_consist,
        "far_side_behind_kdp3_recovery": farside_stats,
        "physics_checks": {
            "all_outputs_finite": all_finite,
            "zphi_pia_monotonic": pia_monotonic_zphi,
            "ai_pia_monotonic": pia_monotonic_ai,
            "ai_mds_inequality_compliant_pct": mds_compliant_pct,
            "ai_mds_mean_excess_db": mds_mean_excess_db,
            "nonvalid_in_range_gates": n_nonvalid,
            "clear_air_false_alarm_z15_pct": fa_z15_pct,
            "clear_air_false_alarm_z40_pct": fa_z40_pct,
        },
    }


# =============================================================================
# Observatory Light Publication Figures
# =============================================================================


def _style_ppi_obs(ax: plt.Axes, lim_km: float, title: str, edge: str = "#CBD5E1") -> None:
    ax.set_facecolor(OBS_PANEL_BG)
    ax.set_xlim(-lim_km, lim_km)
    ax.set_ylim(-lim_km, lim_km)
    ax.set_aspect("equal")
    ax.set_title(title, color=OBS_INK, fontsize=9.8, fontweight="bold", pad=6)
    ax.tick_params(colors=OBS_MUTED, labelsize=7.8)
    for sp in ax.spines.values():
        sp.set_edgecolor(edge)
        sp.set_linewidth(1.3)
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    for r in (40.0, 80.0, 120.0):
        if r <= lim_km * 1.02:
            ax.plot(r * np.cos(theta), r * np.sin(theta), color="#C9C4B8", lw=0.65, ls="--", alpha=0.8)
            ax.text(r * 0.71, r * 0.71, f"{int(r)} km", color=OBS_MUTED, fontsize=6.8)
    ax.plot(0.0, 0.0, marker="+", color=OBS_INK, ms=5.5, mew=1.1)


def plot_v2_showdown_light(
    sweep,
    inputs_10: np.ndarray,
    z_true: np.ndarray,
    true_valid: np.ndarray,
    ext_mask: np.ndarray,
    v2_preds: dict[str, np.ndarray],
    zphi_scores: dict[str, Any],
    v1_scores: dict[str, Any] | None,
    v2_scores: dict[str, Any],
    band_name: str,
    freq_label: str,
    lim_km: float,
    out_path: Path,
) -> None:
    """Observatory Light 4-panel PPI showdown: Raw -> Classical ZPHI -> Dual-Band V2 -> S-Band Truth."""
    valid = inputs_10[4] > 0.5
    z_obs = np.ma.masked_where(~valid, inputs_10[0])
    z_zphi = np.ma.masked_where(~valid, inputs_10[5])
    z_v2_raw = v2_preds["z_pred_dbz"]
    z_v2 = np.ma.masked_where((~valid) & (v2_preds["echo_prob"] < 0.25) & (z_v2_raw < 5.0), z_v2_raw)
    z_t = np.ma.masked_where(~true_valid, z_true)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 12.6), facecolor=OBS_BG)
    fig.suptitle(
        f"Dual-Band PolarAttenuationUNetV2 Zero-Shot {band_name} ({freq_label}) — Held-Out {sweep.site} ({sweep.timestamp[:16]}Z)\n"
        f"Full-Sweep 360° Factorized Blind-Zone Recovery vs. Classical {band_name} ZPHI",
        color=OBS_INK,
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    zp_s = zphi_scores["surviving_severe_z40"]["rmse_db"]
    zp_all = zphi_scores["severe_blindzone_recovery"]["all_severe_recovered_ge_40dbz_pct"]
    ext_pct = zphi_scores["severe_blindzone_recovery"]["extinguished_pct"]
    ext_cnt = zphi_scores["severe_blindzone_recovery"]["extinguished_severe_gates"]
    tot_sev = zphi_scores["severe_blindzone_recovery"]["total_severe_gates"]

    v2_s = v2_scores["surviving_severe_z40"]["rmse_db"]
    v2_e = v2_scores["extinguished_severe_z40"]["rmse_db"]
    v2_rec_e = v2_scores["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
    v2_w5_e = v2_scores["severe_blindzone_recovery"]["extinguished_within_5db_pct"]
    v2_rec_all = v2_scores["severe_blindzone_recovery"]["all_severe_recovered_ge_40dbz_pct"]
    v2_mds = v2_scores["physics_checks"]["mds_inequality_compliant_pct"]
    v2_fa40 = v2_scores["physics_checks"]["clear_air_false_alarm_z40_pct"]

    v1_line = ""
    if v1_scores is not None:
        v1_rec_e = v1_scores["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
        v1_e = v1_scores["extinguished_severe_z40"]["rmse_db"]
        v1_line = f"\nvs v1: Ext rec {v1_rec_e:.1f}% → {v2_rec_e:.1f}% | RMSE {v1_e:.1f} → {v2_e:.1f} dB"

    panels = [
        (
            axes[0, 0],
            z_obs,
            f"1. Observed {band_name} Z_obs ({freq_label} Rain Shadow)",
            OBS_SERIES[1],
            f"Extinguished <MDS severe:\n{ext_cnt:,} / {tot_sev:,} gates ({ext_pct:.1f}%)",
        ),
        (
            axes[0, 1],
            z_zphi,
            f"2. Classical {band_name} ZPHI — Blind Below MDS",
            OBS_SERIES[3],
            f"Surv Z≥40 RMSE : {zp_s:.2f} dB\nExt <MDS rec≥40: 0.0%\nAll severe rec : {zp_all:.1f}%",
        ),
        (
            axes[1, 0],
            z_v2,
            "3. Dual-Band PolarAttenuationUNetV2 (Zero-Shot)",
            OBS_SERIES[2],
            f"Surv Z≥40 RMSE : {v2_s:.2f} dB | Ext RMSE: {v2_e:.2f} dB\n"
            f"Ext rec≥40/±5dB: {v2_rec_e:.1f}% / {v2_w5_e:.1f}% | All: {v2_rec_all:.1f}%\n"
            f"MDS ok: {v2_mds:.1f}% | Clear FA≥40: {v2_fa40:.3f}%{v1_line}",
        ),
        (
            axes[1, 1],
            z_t,
            "4. Unattenuated S-Band NEXRAD Ground Truth",
            OBS_SERIES[0],
            f"Total severe Z≥40: {tot_sev:,} gates\nCrimson contour = <MDS weather blind zone",
        ),
    ]

    last_mesh = None
    ext_f = ext_mask.astype(float)
    for k, (ax, arr, title, edge, badge) in enumerate(panels):
        _style_ppi_obs(ax, lim_km, title, edge=edge)
        last_mesh = ax.pcolormesh(
            sweep.x_km, sweep.y_km, arr, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True
        )
        if k in (1, 2, 3) and np.any(ext_mask):
            ax.contour(sweep.x_km, sweep.y_km, ext_f, levels=[0.5], colors=["#C84B28"], linewidths=0.75, alpha=0.85)
        ax.text(
            0.025,
            0.025,
            badge,
            transform=ax.transAxes,
            color=OBS_INK,
            fontsize=7.9,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=edge, alpha=0.93, lw=1.0),
        )

    if last_mesh is not None:
        cax = fig.add_axes([0.925, 0.14, 0.015, 0.72])
        cbar = fig.colorbar(last_mesh, cax=cax)
        cbar.set_label("Reflectivity Z (dBZ)", color=OBS_INK, fontsize=10)
        cbar.ax.yaxis.set_tick_params(color=OBS_MUTED, labelcolor=OBS_MUTED, labelsize=8.5)
        cbar.outline.set_edgecolor("#CBD5E1")

    fig.tight_layout(rect=[0, 0, 0.915, 0.935])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=OBS_BG)
    plt.close(fig)


def plot_v1_vs_v2_radial_and_ablation(
    radial_cases: list[dict[str, Any]],
    bar_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Observatory Light multi-panel v1-vs-v2 radial traces (KFWS X, KFWS Ku, KDDC X) + bar ablation."""
    fig = plt.figure(figsize=(15.5, 11.2), facecolor=OBS_BG)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.05], hspace=0.36, wspace=0.22)
    fig.suptitle(
        "Dual-Band PolarAttenuationUNetV2 vs. v1 & Classical ZPHI — Radial Physics Traces & Held-Out Ablation",
        color=OBS_INK,
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )

    # Top 2 rows (4 radial panels: KFWS X Z & PIA, KFWS Ku Z, KDDC X Z)
    ax_specs = [
        (gs[0, 0], radial_cases[0], "z", "A. KFWS X-Band (9.4 GHz) — Reflectivity Z"),
        (gs[0, 1], radial_cases[0], "pia", "B. KFWS X-Band (9.4 GHz) — Monotonic PIA_H"),
        (gs[1, 0], radial_cases[1], "z", "C. KFWS Ku-Band (13.6 GHz) — Reflectivity Z"),
        (gs[1, 1], radial_cases[2], "z", "D. KDDC X-Band (9.4 GHz) — Supercell Blind-Zone Z"),
    ]
    for loc, case, kind, title in ax_specs:
        ax = fig.add_subplot(loc)
        ax.set_facecolor(OBS_PANEL_BG)
        ax.grid(True, color=OBS_GRID, ls="--", lw=0.7)
        ax.tick_params(colors=OBS_MUTED, labelsize=8.0)
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")

        r = case["r_km"]
        ext = case["ext"]
        if np.any(ext):
            ax.fill_between(r, -50, 260, where=ext, color=OBS_SERIES[1], alpha=0.11, label="<MDS Blind Zone")

        if kind == "z":
            ax.plot(r, case["z_true"], color=OBS_INK, lw=2.0, label="S-Band Truth")
            ax.plot(r, case["z_zphi"], color=OBS_SERIES[3], lw=1.4, ls="--", label="Classical ZPHI")
            ax.plot(r, case["z_v1"], color=OBS_SERIES[4], lw=1.5, ls=":", label="v1 (X-only)")
            ax.plot(r, case["z_v2"], color=OBS_SERIES[2], lw=2.1, label="v2 (Dual-Band Full-Sweep)")
            ax.plot(r, case["mds"], color=OBS_SERIES[1], lw=0.9, ls="-.", alpha=0.8, label="MDS(r)")
            ax.set_ylim(-15, 72)
            ax.set_ylabel("Reflectivity Z (dBZ)", color=OBS_INK, fontsize=8.8)
        else:
            ax.plot(r, case["pia_true"], color=OBS_INK, lw=2.0, label="True Two-Way PIA_H")
            ax.plot(r, case["pia_zphi"], color=OBS_SERIES[3], lw=1.4, ls="--", label="ZPHI PIA_H")
            ax.plot(r, case["pia_v1"], color=OBS_SERIES[4], lw=1.5, ls=":", label="v1 PIA_H")
            ax.plot(r, case["pia_v2"], color=OBS_SERIES[2], lw=2.1, label="v2 Monotonic PIA_H")
            ymax = max(float(np.nanmax(case["pia_true"])), float(np.nanmax(case["pia_v2"]))) * 1.15 + 3.0
            ax.set_ylim(0, ymax)
            ax.set_ylabel("Two-Way PIA_H (dB)", color=OBS_INK, fontsize=8.8)

        ax.set_xlabel("Range from Radar (km)", color=OBS_INK, fontsize=8.5)
        ax.set_title(f"{title} (Az {case['az_deg']:.1f}°)", color=OBS_INK, fontsize=9.5, fontweight="bold", pad=5)
        ax.legend(loc="best", fontsize=7.2, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=2)

    # Bottom row: Left = Extinguished Severe Recovery >=40 dBZ (%), Right = Extinguished Severe RMSE (dB)
    labels = [r["label"] for r in bar_rows]
    x = np.arange(len(labels))
    w = 0.26

    ax_rec = fig.add_subplot(gs[2, 0])
    ax_rec.set_facecolor(OBS_PANEL_BG)
    ax_rec.grid(True, axis="y", color=OBS_GRID, ls="--", lw=0.7)
    for sp in ax_rec.spines.values():
        sp.set_edgecolor("#CBD5E1")
    v1_rec = [r["v1_ext_rec40"] for r in bar_rows]
    v2_rec = [r["v2_ext_rec40"] for r in bar_rows]
    b1 = ax_rec.bar(x - w / 2, v1_rec, width=w, color=OBS_SERIES[4], label="v1 (X-only 128-ray)")
    b2 = ax_rec.bar(x + w / 2, v2_rec, width=w, color=OBS_SERIES[2], label="v2 (Dual-Band Full-Sweep)")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax_rec.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, color=OBS_INK)
    ax_rec.set_xticks(x)
    ax_rec.set_xticklabels(labels, fontsize=8.2, color=OBS_INK)
    ax_rec.set_ylim(0, 108)
    ax_rec.set_ylabel("Extinguished Z≥40 Recovery (%)", color=OBS_INK, fontsize=8.8)
    ax_rec.set_title("E. Held-Out <MDS Severe Blind-Zone Recovery (ZPHI = 0.0%)", color=OBS_INK, fontsize=9.5, fontweight="bold")
    ax_rec.legend(loc="upper right", fontsize=7.8, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    ax_rmse = fig.add_subplot(gs[2, 1])
    ax_rmse.set_facecolor(OBS_PANEL_BG)
    ax_rmse.grid(True, axis="y", color=OBS_GRID, ls="--", lw=0.7)
    for sp in ax_rmse.spines.values():
        sp.set_edgecolor("#CBD5E1")
    v1_rm = [r["v1_ext_rmse"] for r in bar_rows]
    v2_rm = [r["v2_ext_rmse"] for r in bar_rows]
    b3 = ax_rmse.bar(x - w / 2, v1_rm, width=w, color=OBS_SERIES[1], alpha=0.85, label="v1 (X-only 128-ray)")
    b4 = ax_rmse.bar(x + w / 2, v2_rm, width=w, color=OBS_SERIES[0], label="v2 (Dual-Band Full-Sweep)")
    for bars in (b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax_rmse.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6, color=OBS_INK)
    ax_rmse.set_xticks(x)
    ax_rmse.set_xticklabels(labels, fontsize=8.2, color=OBS_INK)
    ax_rmse.set_ylim(0, max(max(v1_rm), max(v2_rm)) * 1.18 + 2.0)
    ax_rmse.set_ylabel("Extinguished Z≥40 RMSE (dB, lower is better)", color=OBS_INK, fontsize=8.8)
    ax_rmse.set_title("F. Held-Out <MDS Severe Reflectivity RMSE Reduction", color=OBS_INK, fontsize=9.5, fontweight="bold")
    ax_rmse.legend(loc="upper right", fontsize=7.8, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=OBS_BG)
    plt.close(fig)


# =============================================================================
# Main Training, Evaluation, ONNX Export & Metrics Update
# =============================================================================


def _update_real_xband_metrics_json(
    metrics_path: Path,
    kuband_v2_scores: dict[str, dict[str, Any]],
    furuno_v2_scores: dict[str, dict[str, Any]],
    ckpt_rel_path: str,
    latency: dict[str, Any],
) -> None:
    """Cleanly append Multi-Band v2 Ku-band & Furuno sections into `real_xband_metrics.json` preserving all keys."""
    if not metrics_path.exists():
        print(f"WARNING: {metrics_path} does not exist; skipping update.")
        return

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))

    # 1. Wire directly into kuband_13p6ghz_benchmark.volumes[vol_id] so build_showcase.py auto-detects it
    ku_vols = payload.setdefault("kuband_13p6ghz_benchmark", {}).setdefault("volumes", {})
    for vol_id, v2_score in kuband_v2_scores.items():
        if vol_id in ku_vols and isinstance(ku_vols[vol_id], dict):
            ku_vols[vol_id]["multiband_v2_polar_unet_on_kuband"] = v2_score

    # 2. Append clean top-level "multiband_v2" block with both Ku-band and Furuno real X-band results
    payload["multiband_v2"] = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_class": "PolarAttenuationUNetV2",
        "checkpoint": ckpt_rel_path,
        "kuband_13p6ghz": {
            vol_id: {"multiband_v2_polar_unet_on_kuband": score}
            for vol_id, score in kuband_v2_scores.items()
        },
        "real_hardware_furuno_xband": furuno_v2_scores,
        "onnx_edge_footprint": {
            "onnx_status": latency.get("onnx_status"),
            "onnx_fp32_mb": latency.get("onnx_fp32_mb"),
            "onnx_int8_mb": latency.get("onnx_int8_mb"),
            "onnx_cpu_fp32_ms": latency.get("timings_ms", {}).get("onnx_cpu_fp32_ms"),
            "onnx_cpu_int8_ms": latency.get("timings_ms", {}).get("onnx_cpu_int8_ms"),
            "cuda_bf16_ms": latency.get("timings_ms", {}).get("cuda_bf16_ms"),
        },
    }

    tmp_path = metrics_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(metrics_path)
    print(f"Updated {metrics_path} cleanly with multiband_v2 Ku-band & Furuno sections.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Dual-Band Full-Sweep PolarAttenuationUNetV2")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.4e-3)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--init-ckpt", type=str, default=None)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    processed_dir = ROOT / "data" / "processed"
    v2_patch_dir = processed_dir / "patches_v2"
    out_dir = ROOT / "out" / "day4_v2"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ckpt_dir / "attenuation_v2_dualband.pt"

    if args.eval_only and ckpt_path.exists():
        print(f"==> Loading existing Dual-Band V2 checkpoint: {ckpt_path}")
        model = load_attenuation_v2_checkpoint(ckpt_path, device=device)
        train_report = json.loads((ckpt_dir / "attenuation_v2_train_history.json").read_text())
    else:
        print(
            f"==> Training Dual-Band PolarAttenuationUNetV2 on {device} "
            f"(epochs={args.epochs}, bs={args.batch_size}, accum={args.grad_accum}, base_ch={args.base_ch}, gckpt={args.grad_checkpointing})..."
        )
        cfg = AttenuationV2TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            base_ch=args.base_ch,
            grad_checkpointing=args.grad_checkpointing,
        )
        model, train_report = train_attenuation_v2_model(
            train_shard=v2_patch_dir / "attenuation_v2_train.npz",
            val_shard=v2_patch_dir / "attenuation_v2_val.npz",
            out_dir=ckpt_dir,
            config=cfg,
            device=device,
            verbose=True,
            init_ckpt=Path(args.init_ckpt) if args.init_ckpt else None,
        )
        print(
            f"==> Dual-Band V2 training complete in {train_report['train_elapsed_sec']}s "
            f"(best epoch {train_report['best_epoch']}, peak VRAM {train_report['peak_train_vram_mb']} MB)"
        )

    # Load read-only v1 reference metrics & checkpoint for side-by-side comparison
    v1_att_json = ROOT / "out" / "day4" / "attenuation_metrics.json"
    v1_att_metrics = json.loads(v1_att_json.read_text()) if v1_att_json.exists() else {}
    real_xband_json = ROOT / "out" / "day4_real_xband" / "real_xband_metrics.json"
    real_xband_metrics = json.loads(real_xband_json.read_text()) if real_xband_json.exists() else {}

    v1_ckpt = ROOT / "out" / "day4" / "checkpoints" / "attenuation_polar_unet.pt"
    model_v1 = load_attenuation_checkpoint(v1_ckpt, device=device) if v1_ckpt.exists() else None

    # 1. Evaluate Dual-Band V2 on val & held-out test shards (X-band & Ku-band)
    eval_results: dict[str, dict[str, Any]] = {"val": {}, "test": {}}
    kuband_v2_test_scores: dict[str, dict[str, Any]] = {}
    plot_outputs: list[str] = []
    radial_cases: dict[str, dict[str, Any]] = {}
    bar_rows: list[dict[str, Any]] = []

    gamma_ku = derive_kuband_gamma_h()

    for split in ("val", "test"):
        ds = AttenuationV2SweepDataset(v2_patch_dir / f"attenuation_v2_{split}.npz", augment=False)
        for idx in range(len(ds)):
            vol_id = ds.volume_ids[idx]
            band_id = int(ds.band_id[idx])
            band_key, band_name, freq_label = BAND_LABELS[band_id]
            lim_km = EVAL_LIMS.get(vol_id, 120.0)

            inputs_10 = ds.inputs[idx].astype(np.float32)
            z_true = ds.z_true_dbz[idx].astype(np.float32)
            pia_true = ds.pia_true_db[idx].astype(np.float32)
            tv = ds.true_valid_mask[idx]
            surv = ds.surviving_mask[idx]
            ext = ds.extinguished_mask[idx]
            sev = ds.severe_mask[idx]
            mds_2d = inputs_10[6]

            # ZPHI baseline directly from causal inputs (ch5 & ch7)
            valid = inputs_10[4] > 0.5
            zphi_preds = {
                "z_pred_dbz": np.where(valid, inputs_10[5], np.nan).astype(np.float32),
                "pia_pred_db": inputs_10[7].astype(np.float32),
                "a_h_pred_db_per_km": np.zeros_like(inputs_10[7], dtype=np.float32),
            }
            zphi_scores = score_attenuation_v2_sweep(
                zphi_preds, z_true, pia_true, tv, surv, ext, sev, mds_2d, ds.range_km, lim_km=lim_km
            )

            # Dual-Band V2 zero-shot prediction
            v2_preds = predict_attenuation_v2_sweep(model, inputs_10, device=device, use_amp=False)
            v2_scores = score_attenuation_v2_sweep(
                v2_preds, z_true, pia_true, tv, surv, ext, sev, mds_2d, ds.range_km, lim_km=lim_km
            )

            # Retrieve v1 reference scorecard for comparison
            v1_scores = None
            if split == "test":
                if band_id == 0:
                    v1_scores = v1_att_metrics.get("eval_sweeps", {}).get("test", {}).get(vol_id, {}).get("polar_attenuation_unet")
                else:
                    v1_scores = (
                        real_xband_metrics.get("kuband_13p6ghz_benchmark", {})
                        .get("volumes", {})
                        .get(vol_id, {})
                        .get("zeroshot_xband_polar_unet_on_kuband")
                    )

            key = f"{vol_id}_{band_key}"
            eval_results[split][key] = {
                "volume_id": vol_id,
                "site": vol_id.split("_")[0].upper(),
                "band": band_name,
                "freq_ghz": float(ds.freq_ghz[idx]),
                "eval_lim_km": lim_km,
                "zphi_baseline": zphi_scores,
                "v1_reference": v1_scores,
                "polar_attenuation_unet_v2": v2_scores,
            }

            if split == "test" and band_id == 1:
                kuband_v2_test_scores[vol_id] = v2_scores

            z_s = zphi_scores["surviving_severe_z40"]["rmse_db"]
            v2_s = v2_scores["surviving_severe_z40"]["rmse_db"]
            v2_e = v2_scores["extinguished_severe_z40"]["rmse_db"]
            v2_rec_e = v2_scores["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
            v2_w5_e = v2_scores["severe_blindzone_recovery"]["extinguished_within_5db_pct"]
            v2_rec_all = v2_scores["severe_blindzone_recovery"]["all_severe_recovered_ge_40dbz_pct"]
            mds_ok = v2_scores["physics_checks"]["mds_inequality_compliant_pct"]
            fa40 = v2_scores["physics_checks"]["clear_air_false_alarm_z40_pct"]
            print(
                f"  [{split.upper()}] {vol_id.split('_')[0].upper()} {band_name:7s}: "
                f"Surv Z≥40 RMSE {z_s:.2f} -> {v2_s:.2f} dB | "
                f"Ext <MDS RMSE={v2_e:.2f} dB, rec≥40={v2_rec_e:.1f}% (±5dB={v2_w5_e:.1f}%) | "
                f"All rec={v2_rec_all:.1f}% | MDS ok={mds_ok:.1f}% | Clear FA≥40={fa40:.3f}%"
            )

            # Render Observatory Light showdown PNGs on held-out test sweeps
            if split == "test":
                sweep = load_standardized_sweep(processed_dir / "sweeps" / "test" / f"{vol_id}.npz")
                site_l = sweep.site.lower()
                png_path = out_dir / f"{site_l}_{band_key}_v2_showdown.png"
                plot_v2_showdown_light(
                    sweep=sweep,
                    inputs_10=inputs_10,
                    z_true=z_true,
                    true_valid=tv,
                    ext_mask=ext,
                    v2_preds=v2_preds,
                    zphi_scores=zphi_scores,
                    v1_scores=v1_scores,
                    v2_scores=v2_scores,
                    band_name=band_name,
                    freq_label=freq_label,
                    lim_km=lim_km,
                    out_path=png_path,
                )
                plot_outputs.append(str(png_path.relative_to(ROOT)))

                bar_rows.append(
                    {
                        "label": f"{sweep.site}\n{band_name}",
                        "v1_ext_rec40": v1_scores["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
                        if v1_scores
                        else 0.0,
                        "v2_ext_rec40": v2_rec_e,
                        "v1_ext_rmse": v1_scores["extinguished_severe_z40"]["rmse_db"] if v1_scores else 0.0,
                        "v2_ext_rmse": v2_e,
                    }
                )

                # Collect radial comparison cases (KFWS X, KFWS Ku, KDDC X)
                if key in ("kfws_bowecho_2024_xband", "kfws_bowecho_2024_kuband", "kddc_supercell_2016_xband"):
                    in_dom = sweep.range_km[None, :] <= lim_km
                    ray_idx = int(np.argmax(np.sum(ext & sev & in_dom, axis=1)))
                    dom = sweep.range_km <= lim_km

                    # Get v1 radial trace on the exact same sweep
                    z_v1_ray = np.full(int(dom.sum()), np.nan, dtype=np.float32)
                    pia_v1_ray = np.full(int(dom.sum()), np.nan, dtype=np.float32)
                    if model_v1 is not None:
                        if band_id == 0:
                            c_seed = 42 if vol_id == "kfws_bowecho_2024" else 43
                            s_v1 = build_attenuation_sweep_sample(
                                sweep, volume_id=vol_id, split="test", sim_cfg=AttenuationSimConfig(seed=c_seed)
                            )
                        else:
                            s_v1 = build_kuband_sweep_sample(sweep, volume_id=vol_id, gamma_h_ku=gamma_ku, seed=42)
                        p_v1 = predict_attenuation_sweep(model_v1, s_v1, device=device, use_amp=False)
                        z_v1_ray = p_v1["z_pred_dbz"][ray_idx, dom]
                        pia_v1_ray = p_v1["pia_pred_db"][ray_idx, dom]

                    radial_cases[key] = {
                        "az_deg": float(sweep.azimuth_deg[ray_idx]),
                        "r_km": sweep.range_km[dom],
                        "ext": ext[ray_idx, dom],
                        "mds": mds_2d[ray_idx, dom],
                        "z_true": np.where(tv[ray_idx, dom], z_true[ray_idx, dom], np.nan),
                        "z_zphi": np.where(valid[ray_idx, dom], inputs_10[5, ray_idx, dom], np.nan),
                        "z_v1": z_v1_ray,
                        "z_v2": v2_preds["z_pred_dbz"][ray_idx, dom],
                        "pia_true": pia_true[ray_idx, dom],
                        "pia_zphi": inputs_10[7, ray_idx, dom],
                        "pia_v1": pia_v1_ray,
                        "pia_v2": v2_preds["pia_pred_db"][ray_idx, dom],
                    }

    # Render combined v1 vs v2 radial & ablation figure
    if all(k in radial_cases for k in ("kfws_bowecho_2024_xband", "kfws_bowecho_2024_kuband", "kddc_supercell_2016_xband")):
        ablation_png = out_dir / "v1_vs_v2_radial_and_ablation.png"
        plot_v1_vs_v2_radial_and_ablation(
            [
                radial_cases["kfws_bowecho_2024_xband"],
                radial_cases["kfws_bowecho_2024_kuband"],
                radial_cases["kddc_supercell_2016_xband"],
            ],
            bar_rows,
            ablation_png,
        )
        plot_outputs.append(str(ablation_png.relative_to(ROOT)))

    # 2. Zero-Shot Real Hardware Furuno X-Band Evaluation
    print("\n==> Evaluating Real Hardware Furuno X-Band Sweeps (Zero-Shot Dual-Band V2)...")
    furuno_specs = [
        ("furuno_v3_convective", ROOT / "data" / "raw" / "real_xband" / "0080_20210730_160000_01_02.scn.gz"),
        ("furuno_v10_low_elev", ROOT / "data" / "raw" / "real_xband" / "2006_20220324_000000_000.scnx.gz"),
    ]
    furuno_v2_results: dict[str, dict[str, Any]] = {}
    for fkey, fpath in furuno_specs:
        if not fpath.exists():
            print(f"  WARNING: Furuno file missing: {fpath}")
            continue
        f_res = evaluate_real_furuno_v2(fpath, model_v2=model, gamma_h_db_per_deg=0.28, device=device)
        furuno_v2_results[fkey] = f_res
        p_a = f_res["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_v2_zeroshot"]
        sev = f_res["surviving_severe_z35_consistency"]
        fs = f_res["far_side_behind_kdp3_recovery"]
        ph = f_res["physics_checks"]
        print(
            f"  [Furuno {fkey}] PIA r={p_a['pearson_r']} rmse={p_a['rmse_db']} dB | "
            f"Surv vs ZPHI RMSE={sev.get('ai_vs_zphi_rmse_db')} dB | "
            f"Far-side gain={fs.get('mean_ai_gain_db')} dB ({fs.get('ai_promoted_ge_40dbz_gates')} >=40) | "
            f"MDS_ok={ph['ai_mds_inequality_compliant_pct']}% | FA40={ph['clear_air_false_alarm_z40_pct']}%"
        )

    # 3. Edge Compute, Latency & ONNX FP32/INT8 Export Benchmark
    print("\n==> Exporting ONNX FP32 + INT8 & benchmarking full-sweep (1, 10, 720, 512) edge latency...")
    latency = export_and_benchmark_attenuation_v2(model, device=device, onnx_dir=ckpt_dir / "onnx")
    print(json.dumps(latency, indent=2))

    # 4. Save out/day4_v2/attenuation_v2_metrics.json
    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_class": "PolarAttenuationUNetV2",
        "train_summary": {k: v for k, v in train_report.items() if k != "history"},
        "eval_sweeps": eval_results,
        "real_hardware_furuno_xband": furuno_v2_results,
        "latency_benchmark": latency,
        "outputs": plot_outputs,
    }
    summary_path = out_dir / "attenuation_v2_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved Dual-Band V2 metrics -> {summary_path}")

    # 5. Cleanly append multiband_v2 into out/day4_real_xband/real_xband_metrics.json
    _update_real_xband_metrics_json(
        metrics_path=real_xband_json,
        kuband_v2_scores=kuband_v2_test_scores,
        furuno_v2_scores=furuno_v2_results,
        ckpt_rel_path=str(ckpt_path.relative_to(ROOT)),
        latency=latency,
    )


if __name__ == "__main__":
    main()
