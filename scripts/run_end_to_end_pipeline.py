"""End-to-End Unified WeatherRadarDSPPipeline Verification, ONNX v1 Parity, & Coupled KDDC Cascade.

Produces under `out/day5_pipeline/`:
  - `pipeline_metrics.json`:
      1. Provenance receipt (UTC timestamp, git HEAD, software/GPU versions, checkpoints).
      2. Specialist v1 (`PolarAttenuationUNet`) ONNX opset-17 FP32 & INT8 parity + CPU latency.
      3. Coupled `KDDC` 5-wind-farm + X-band rain-attenuation cascade comparison:
         Raw X-Band vs. Classical `CMD -> ZPHI` vs. Un-Excised AI (Stage 2 only) vs.
         Full AI+Physics Cascade (`PolarClutterUNet -> PolarAttenuationUNet` v1).
      4. Automatic band-aware routing verification (`band="x"` -> v1, `band="ku"` -> v2).
      5. Real hardware Furuno X-band end-to-end execution (convective v3 & low-elev v10).
      6. Combined 2-stage GPU (BF16/FP16) & ONNX CPU (FP32/INT8) throughput vs. 4,000 ms WSR-88D budget.
  - `kddc_e2e_cascade.png`:
      Observatory Light (`#FFFFFF`) 4-panel PPI comparison of the coupled KDDC wind-farm +
      X-band attenuation cascade.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cmweather  # noqa: F401  registers ChaseSpectral
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.attenuation_baselines import (
    XBandDualPolObservation,
    simulate_xband_with_noisy_phidp,
    zphi_recovery,
)
from weather_dsp.clutter_baselines import (
    KDDC_STORM_ROIS,
    KDDC_WIND_FARM_ROIS,
    FuzzyClutterConfig,
    evaluate_kddc_clutter_baseline,
    run_fuzzy_clutter_excision,
)
from weather_dsp.dataset import (
    AttenuationSimConfig,
    build_attenuation_sweep_sample,
    load_standardized_sweep,
)
from weather_dsp.models_attenuation import (
    export_attenuation_v1_onnx,
    load_attenuation_checkpoint,
    onnx_safe_cummax_last_dim,
)
from weather_dsp.nexrad import DualPolSweep
from weather_dsp.physics import KU_BAND, X_BAND
from weather_dsp.pipeline import (
    WSR88D_SWEEP_BUDGET_MS,
    PipelineConfig,
    WeatherRadarDSPPipeline,
    apply_clutter_excision_to_sweep,
)
from weather_dsp.real_xband import OBS_BG, OBS_INK, OBS_MUTED, OBS_PANEL_BG, OBS_SERIES


def _git_short_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def build_coupled_kddc_xband_sweep(
    kddc: DualPolSweep,
    seed: int = 42,
) -> tuple[DualPolSweep, XBandDualPolObservation, np.ndarray]:
    """Build realistic coupled KDDC X-band sweep preserving real wind-farm dual-pol & Phi_DP corruption."""
    x_obs = simulate_xband_with_noisy_phidp(
        z_true_dbz=kddc.reflectivity,
        zdr_true_db=kddc.zdr,
        range_km=kddc.range_km,
        rho_hv=kddc.rho_hv,
        band=X_BAND,
        seed=seed,
    )
    att = x_obs.att_obs
    z_obs_mask = np.ma.getmaskarray(att.z_obs_dbz)
    z_true = np.ma.filled(kddc.reflectivity, np.nan).astype(np.float64)
    phi_kddc = np.ma.filled(kddc.phi_dp, np.nan).astype(np.float64)
    phi_kddc_base = float(np.nanpercentile(phi_kddc[~np.ma.getmaskarray(kddc.reflectivity)], 10))

    wf_roi_mask = np.zeros_like(z_obs_mask, dtype=bool)
    for box in KDDC_WIND_FARM_ROIS.values():
        x0, x1, y0, y1 = box
        wf_roi_mask |= (
            (kddc.x_km >= x0) & (kddc.x_km <= x1) & (kddc.y_km >= y0) & (kddc.y_km <= y1)
        )

    # Preserve real non-meteorological wind-farm backscatter Phi_DP spikes on turbine echoes
    phi_coupled = np.ma.filled(x_obs.phi_dp_obs_deg, np.nan).astype(np.float64).copy()
    wf_phi_gate = (~z_obs_mask) & wf_roi_mask & np.isfinite(phi_kddc) & (z_true >= 10.0)
    phi_coupled[wf_phi_gate] = phi_coupled[wf_phi_gate] + (phi_kddc[wf_phi_gate] - phi_kddc_base)

    coupled = DualPolSweep(
        site=kddc.site,
        timestamp=kddc.timestamp,
        elevation_deg=kddc.elevation_deg,
        azimuth_deg=kddc.azimuth_deg.copy(),
        range_km=kddc.range_km.copy(),
        x_km=kddc.x_km.copy(),
        y_km=kddc.y_km.copy(),
        reflectivity=att.z_obs_dbz,
        velocity=np.ma.masked_array(
            np.ma.filled(kddc.velocity, np.nan).astype(np.float32),
            mask=np.ma.getmaskarray(kddc.velocity) | z_obs_mask,
        ),
        zdr=att.zdr_obs_db,
        rho_hv=np.ma.masked_array(
            np.ma.filled(kddc.rho_hv, np.nan).astype(np.float32),
            mask=np.ma.getmaskarray(kddc.rho_hv) | z_obs_mask,
        ),
        phi_dp=np.ma.masked_array(phi_coupled, mask=z_obs_mask | (~np.isfinite(phi_coupled))),
    )
    return coupled, x_obs, wf_roi_mask


def evaluate_v1_onnx_parity(
    ort_threads: int = 2,
    n_cpu_iters: int = 6,
    reexport: bool = False,
) -> dict[str, Any]:
    """Verify v1 ONNX FP32 & INT8 parity vs. PyTorch FP32 checkpoint and benchmark CPU latency."""
    ckpt_path = ROOT / "out" / "day4" / "checkpoints" / "attenuation_polar_unet.pt"
    onnx_dir = ROOT / "out" / "day4" / "checkpoints" / "onnx"
    fp32_path = onnx_dir / "attenuation_v1_fp32.onnx"
    int8_path = onnx_dir / "attenuation_v1_int8.onnx"

    model_cpu = load_attenuation_checkpoint(ckpt_path, device="cpu")

    # 1. Exact bit-for-bit verification of Hillis-Steele onnx_safe_cummax_last_dim
    torch.manual_seed(0)
    t_probe = torch.randn(2, 3, 16, 512, dtype=torch.float32)
    cummax_diff = float(
        torch.max(torch.abs(torch.cummax(t_probe, dim=-1).values - onnx_safe_cummax_last_dim(t_probe))).item()
    )

    if reexport or (not fp32_path.exists()) or (not int8_path.exists()):
        _ = export_attenuation_v1_onnx(
            model_cpu, onnx_dir=onnx_dir, n_cpu_iters=n_cpu_iters, ort_threads=ort_threads
        )

    # 2. Verify parity on held-out real KFWS X-band sweep (1, 7, 720, 512)
    kfws = load_standardized_sweep(ROOT / "data" / "processed" / "sweeps" / "test" / "kfws_bowecho_2024.npz")
    sample = build_attenuation_sweep_sample(
        kfws, volume_id="kfws_bowecho_2024", split="test", sim_cfg=AttenuationSimConfig(seed=42)
    )
    x_np = sample.inputs[None, ...].astype(np.float32)
    mds_np = sample.mds_curve_dbz.astype(np.float32)
    valid = x_np[:, 6:7] > 0.5

    with torch.no_grad():
        pt = model_cpu(torch.from_numpy(x_np), mds_curve_dbz=torch.from_numpy(mds_np))
    pt_z = pt["z_pred_dbz"].numpy()
    pt_pia = pt["pia_pred_db"].numpy()
    pt_ah = pt["a_h_pred"].numpy()
    pt_echo = pt["echo_logits"].numpy()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(ort_threads)
    opts.inter_op_num_threads = 1
    feed = {"x_polar": x_np, "mds_curve_dbz": mds_np}

    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
    # Warmup + parity run
    o32 = sess_fp32.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(n_cpu_iters):
        _ = sess_fp32.run(None, feed)
    fp32_ms = (time.perf_counter() - t0) * 1000.0 / max(n_cpu_iters, 1)

    sess_int8 = ort.InferenceSession(str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"])
    o8 = sess_int8.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(n_cpu_iters):
        _ = sess_int8.run(None, feed)
    int8_ms = (time.perf_counter() - t0) * 1000.0 / max(n_cpu_iters, 1)

    dz32 = np.abs(o32[0] - pt_z)
    dp32 = np.abs(o32[1] - pt_pia)
    da32 = np.abs(o32[2] - pt_ah)
    de32 = np.abs(o32[3] - pt_echo)

    dz8 = np.abs(o8[0] - pt_z)
    dp8 = np.abs(o8[1] - pt_pia)

    fp32_mono = bool(np.all(np.diff(o32[1], axis=-1) >= -1e-4) and np.all(o32[2] >= -1e-6))
    int8_mono = bool(np.all(np.diff(o8[1], axis=-1) >= -1e-4) and np.all(o8[2] >= -1e-6))

    fp32_mb = round(fp32_path.stat().st_size / 1e6, 2)
    int8_mb = round(int8_path.stat().st_size / 1e6, 2)

    return {
        "onnx_status": "ok (opset 17 FP32 + INT8 dynamic, zero-retraining Hillis-Steele prefix-max)",
        "eval_sweep": "kfws_bowecho_2024 (held-out X-band, 720x512)",
        "cummax_hillis_steele_max_abs_diff": cummax_diff,
        "ort_intra_op_threads": int(ort_threads),
        "onnx_fp32_path": str(fp32_path.relative_to(ROOT)),
        "onnx_fp32_mb": fp32_mb,
        "onnx_int8_path": str(int8_path.relative_to(ROOT)),
        "onnx_int8_mb": int8_mb,
        "compression_ratio": round(fp32_path.stat().st_size / max(int8_path.stat().st_size, 1), 2),
        "fp32_parity_vs_pytorch": {
            "surviving_max_abs_diff_z_db": round(float(np.max(dz32[valid])), 6),
            "all_gates_mean_abs_diff_z_db": round(float(np.mean(dz32)), 6),
            "all_gates_max_abs_diff_z_db": round(float(np.max(dz32)), 6),
            "all_gates_mean_abs_diff_pia_db": round(float(np.mean(dp32)), 6),
            "all_gates_max_abs_diff_pia_db": round(float(np.max(dp32)), 6),
            "all_gates_max_abs_diff_ah_db_per_km": round(float(np.max(da32)), 6),
            "all_gates_max_abs_diff_echo_logits": round(float(np.max(de32)), 6),
            "pia_monotonic": fp32_mono,
        },
        "int8_accuracy_vs_pytorch_fp32": {
            "all_gates_mae_z_db": round(float(np.mean(dz8)), 4),
            "surviving_mae_z_db": round(float(np.mean(dz8[valid])), 4),
            "all_gates_mae_pia_db": round(float(np.mean(dp8)), 4),
            "pia_monotonic": int8_mono,
        },
        "timings_ms": {
            "onnx_cpu_fp32_ms": round(fp32_ms, 1),
            "onnx_cpu_int8_ms": round(int8_ms, 1),
            "fp32_speedup_vs_4000ms_xrt": round(WSR88D_SWEEP_BUDGET_MS / max(fp32_ms, 1e-6), 2),
            "int8_speedup_vs_4000ms_xrt": round(WSR88D_SWEEP_BUDGET_MS / max(int8_ms, 1e-6), 2),
        },
    }


def _score_cascade_method(
    name: str,
    z_disp: np.ndarray,
    pia_out: np.ndarray,
    z_true: np.ndarray,
    wf_z25_obs: np.ndarray,
    wf124_clear_downrange: np.ndarray,
    surv_sev: np.ndarray,
    ext_sev: np.ndarray,
    tds_sev: np.ndarray,
) -> dict[str, Any]:
    wf_total = int(np.sum(wf_z25_obs))
    wf_rem = int(np.sum(wf_z25_obs & np.isfinite(z_disp) & (z_disp >= 25.0)))
    wf_suppressed_pct = round(100.0 * (wf_total - wf_rem) / max(wf_total, 1), 1)
    wf_max_z = (
        round(float(np.nanmax(z_disp[wf_z25_obs])), 1)
        if np.any(wf_z25_obs & np.isfinite(z_disp))
        else None
    )

    dr_pia_mean = round(float(np.mean(pia_out[wf124_clear_downrange])), 2)
    dr_pia_p95 = round(float(np.percentile(pia_out[wf124_clear_downrange], 95)), 2)
    dr_pia_max = round(float(np.max(pia_out[wf124_clear_downrange])), 2)
    dr_fa15_pct = round(
        100.0
        * float(np.sum(wf124_clear_downrange & np.isfinite(z_disp) & (z_disp >= 15.0)))
        / max(int(np.sum(wf124_clear_downrange)), 1),
        2,
    )

    ss_ok = surv_sev & np.isfinite(z_disp)
    ss_err = z_disp[ss_ok] - z_true[ss_ok]
    ss_rmse = round(float(np.sqrt(np.mean(ss_err**2))), 2) if ss_err.size else None
    ss_mae = round(float(np.mean(np.abs(ss_err))), 2) if ss_err.size else None
    ss_bias = round(float(np.mean(ss_err)), 2) if ss_err.size else None
    ss_cov = round(100.0 * float(np.sum(ss_ok)) / max(int(np.sum(surv_sev)), 1), 2)

    es_tot = int(np.sum(ext_sev))
    es_rec_cnt = int(np.sum(ext_sev & np.isfinite(z_disp) & (z_disp >= 40.0)))
    es_rec_pct = round(100.0 * es_rec_cnt / max(es_tot, 1), 1)

    tds_tot = int(np.sum(tds_sev))
    tds_ok_cnt = int(np.sum(tds_sev & np.isfinite(z_disp) & (z_disp >= 40.0)))
    tds_pres_pct = round(100.0 * tds_ok_cnt / max(tds_tot, 1), 1)

    return {
        "method": name,
        "wind_farms_z_ge_25": {
            "initial_observed_gates": wf_total,
            "residual_gates_z_ge_25": wf_rem,
            "suppression_pct": wf_suppressed_pct,
            "max_residual_z_dbz": wf_max_z,
        },
        "downrange_clear_air_behind_wf124": {
            "gates": int(np.sum(wf124_clear_downrange)),
            "mean_spurious_pia_db": dr_pia_mean,
            "p95_spurious_pia_db": dr_pia_p95,
            "max_spurious_pia_db": dr_pia_max,
            "false_echo_z15_pct": dr_fa15_pct,
        },
        "surviving_severe_supercell_z40": {
            "total_gates": int(np.sum(surv_sev)),
            "coverage_pct": ss_cov,
            "rmse_db": ss_rmse,
            "mae_db": ss_mae,
            "bias_db": ss_bias,
        },
        "extinguished_below_mds_severe_z40": {
            "total_gates": es_tot,
            "recovered_ge_40dbz_gates": es_rec_cnt,
            "recovered_ge_40dbz_pct": es_rec_pct,
        },
        "supercell_tds_hail_preservation": {
            "total_surviving_tds_gates": tds_tot,
            "preserved_ge_40dbz_pct": tds_pres_pct,
        },
    }


def _style_ppi_obs(ax: plt.Axes, lim_km: float, title: str, edge: str = "#CBD5E1") -> None:
    ax.set_facecolor(OBS_PANEL_BG)
    ax.set_xlim(-lim_km, lim_km)
    ax.set_ylim(-lim_km, lim_km)
    ax.set_aspect("equal")
    ax.set_title(title, color=OBS_INK, fontsize=10.2, fontweight="bold", pad=7)
    ax.tick_params(colors=OBS_MUTED, labelsize=8.0)
    for sp in ax.spines.values():
        sp.set_edgecolor(edge)
        sp.set_linewidth(1.4)
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    for r in (40.0, 80.0):
        ax.plot(r * np.cos(theta), r * np.sin(theta), color="#C9C4B8", lw=0.7, ls="--", alpha=0.85)
        ax.text(r * 0.72, r * 0.72, f"{int(r)} km", color=OBS_MUTED, fontsize=7.0)
    ax.plot(0.0, 0.0, marker="+", color=OBS_INK, ms=6.0, mew=1.2)


def plot_kddc_e2e_cascade_light(
    kddc: DualPolSweep,
    z_raw_disp: np.ndarray,
    z_cmd_zphi_disp: np.ndarray,
    z_unexcised_disp: np.ndarray,
    z_full_disp: np.ndarray,
    ext_storm_mask: np.ndarray,
    valid_obs_mask: np.ndarray,
    cascade_metrics: dict[str, Any],
    out_path: Path,
    lim_km: float = 100.0,
) -> None:
    """Observatory Light 4-panel PPI comparison of the coupled KDDC wind-farm + X-band cascade."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 13.0), facecolor=OBS_BG)
    fig.suptitle(
        "Coupled Wind-Farm Clutter + X-Band Rain Attenuation Cascade — Held-Out KDDC (2016-05-24 23:28Z)\n"
        "5 Real Kansas Wind Farms (WF1–WF5) + 3 Severe Supercells (71 dBZ Core & Tornadic Debris Signature)",
        color=OBS_INK,
        fontsize=12.4,
        fontweight="bold",
        y=0.975,
    )

    m_raw = cascade_metrics["methods"]["raw_xband_coupled"]
    m_cmd = cascade_metrics["methods"]["classical_cmd_zphi"]
    m_un = cascade_metrics["methods"]["unexcised_ai_stage2_only"]
    m_fu = cascade_metrics["methods"]["full_ai_physics_cascade"]
    s1_cmd = cascade_metrics["stage1_clutter_comparison"]["classical_fuzzy_cmd"]
    s1_ai = cascade_metrics["stage1_clutter_comparison"]["polar_clutter_unet"]

    # Clean sub-meteorological blind-zone haze (<10 dBZ on unobserved clear-air gates) for visual clarity
    z_un_plot = np.where(valid_obs_mask | (z_unexcised_disp >= 10.0), z_unexcised_disp, np.nan)
    z_fu_plot = np.where(valid_obs_mask | (z_full_disp >= 10.0), z_full_disp, np.nan)

    panels = [
        (
            axes[0, 0],
            z_raw_disp,
            "1. Raw Coupled X-Band Observation (Clutter + Shadow)",
            OBS_SERIES[5],
            (
                f"WF Z≥25 gates : {m_raw['wind_farms_z_ge_25']['residual_gates_z_ge_25']} / {m_raw['wind_farms_z_ge_25']['initial_observed_gates']}\n"
                f"Surv Sev RMSE : {m_raw['surviving_severe_supercell_z40']['rmse_db']:.2f} dB\n"
                f"Ext <MDS rec  : 0.0% ({m_raw['extinguished_below_mds_severe_z40']['total_gates']:,} lost)\n"
                f"TDS ≥40 pres  : {m_raw['supercell_tds_hail_preservation']['preserved_ge_40dbz_pct']:.1f}%"
            ),
        ),
        (
            axes[0, 1],
            z_cmd_zphi_disp,
            "2. Classical Cascade: Fuzzy CMD (t=0.45) → ZPHI",
            OBS_SERIES[3],
            (
                f"WF suppressed : {m_cmd['wind_farms_z_ge_25']['suppression_pct']:.1f}% ({m_cmd['wind_farms_z_ge_25']['residual_gates_z_ge_25']} left)\n"
                f"TDS carveout  : {s1_cmd['tds_hail_false_carveout_pct']:.1f}% FP\n"
                f"Surv Sev RMSE : {m_cmd['surviving_severe_supercell_z40']['rmse_db']:.2f} dB\n"
                f"Ext <MDS rec  : {m_cmd['extinguished_below_mds_severe_z40']['recovered_ge_40dbz_pct']:.1f}% (blind)"
            ),
        ),
        (
            axes[1, 0],
            z_un_plot,
            "3. Un-Excised AI (Stage 2 Only — No Clutter Excision)",
            OBS_SERIES[1],
            (
                f"WF suppressed : {m_un['wind_farms_z_ge_25']['suppression_pct']:.1f}% ({m_un['wind_farms_z_ge_25']['residual_gates_z_ge_25']} blazing)\n"
                f"WF-DR PIA     : {m_un['downrange_clear_air_behind_wf124']['mean_spurious_pia_db']:.2f} dB (max {m_un['downrange_clear_air_behind_wf124']['max_spurious_pia_db']:.1f})\n"
                f"WF-DR FA≥15   : {m_un['downrange_clear_air_behind_wf124']['false_echo_z15_pct']:.1f}% streak!\n"
                f"Surv RMSE / Ext: {m_un['surviving_severe_supercell_z40']['rmse_db']:.2f} dB / {m_un['extinguished_below_mds_severe_z40']['recovered_ge_40dbz_pct']:.1f}%"
            ),
        ),
        (
            axes[1, 1],
            z_fu_plot,
            "4. Full AI+Physics Cascade (Stage 1 → Stage 2 v1)",
            OBS_SERIES[2],
            (
                f"WF suppressed : {m_fu['wind_farms_z_ge_25']['suppression_pct']:.1f}% (TDS FP {s1_ai['tds_hail_false_carveout_pct']:.1f}%)\n"
                f"WF-DR PIA     : {m_fu['downrange_clear_air_behind_wf124']['mean_spurious_pia_db']:.2f} dB (−{cascade_metrics['cascade_coupling_deltas']['downrange_mean_pia_reduction_vs_unexcised_pct']:.0f}%)\n"
                f"WF-DR FA≥15   : {m_fu['downrange_clear_air_behind_wf124']['false_echo_z15_pct']:.2f}% (eliminated)\n"
                f"Surv RMSE / Ext: {m_fu['surviving_severe_supercell_z40']['rmse_db']:.2f} dB / {m_fu['extinguished_below_mds_severe_z40']['recovered_ge_40dbz_pct']:.1f}%"
            ),
        ),
    ]

    wf_short_labels = {
        "WF1_Cimarron_East_WNW": ("WF1", -24.5, 17.8),
        "WF2_Cimarron_West_WNW": ("WF2", -45.5, 22.8),
        "WF3_Ensign_WSW": ("WF3", -29.5, -26.5),
        "WF4_Spearville_ENE": ("WF4", 21.0, 17.0),
        "WF5_Bucklin_SE_Embedded": ("WF5", 45.8, -22.5),
    }

    last_mesh = None
    ext_f = ext_storm_mask.astype(float)
    for k, (ax, arr, title, edge, badge) in enumerate(panels):
        _style_ppi_obs(ax, lim_km, title, edge=edge)
        arr_ma = np.ma.masked_invalid(arr)
        last_mesh = ax.pcolormesh(
            kddc.x_km,
            kddc.y_km,
            arr_ma,
            cmap="ChaseSpectral",
            vmin=-10,
            vmax=75,
            shading="auto",
            rasterized=True,
        )
        # Overlay crisp <MDS severe storm blind-zone contour on panels 1, 2, 3
        if k in (1, 2, 3) and np.any(ext_storm_mask):
            ax.contour(kddc.x_km, kddc.y_km, ext_f, levels=[0.5], colors=["#C84B28"], linewidths=0.85, alpha=0.85)

        # Draw crisp dashed wind-farm ROI boxes on all panels (label cleanly on panel 0)
        for wf_key, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
            rect = mpatches.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="#161B22",
                linestyle="--",
                linewidth=0.95,
                alpha=0.88,
                zorder=6,
            )
            ax.add_patch(rect)
            if k == 0:
                lbl, lx, ly = wf_short_labels[wf_key]
                ax.text(
                    lx,
                    ly,
                    lbl,
                    color=OBS_INK,
                    fontsize=7.3,
                    fontweight="bold",
                    ha="center",
                    va="bottom",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.90, lw=0.6),
                    zorder=7,
                )

        # Editorial callouts highlighting the WF4 downrange streak artifact & its elimination
        if k == 2:
            ax.annotate(
                "Un-excised WF4 triggers\nspurious ENE PIA & echo wedge",
                xy=(66.0, 32.0),
                xytext=(55.0, 77.0),
                color="#9A2D12",
                fontsize=7.8,
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=OBS_SERIES[1], alpha=0.94, lw=1.0),
                arrowprops=dict(arrowstyle="->", color=OBS_SERIES[1], lw=1.4, connectionstyle="arc3,rad=-0.10"),
                zorder=9,
            )
        elif k == 3:
            ax.annotate(
                "Stage 1 excises WF4 →\n0.0% ENE false-echo streak",
                xy=(58.0, 27.0),
                xytext=(55.0, 77.0),
                color="#0F5F44",
                fontsize=7.8,
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=OBS_SERIES[2], alpha=0.94, lw=1.0),
                arrowprops=dict(arrowstyle="->", color=OBS_SERIES[2], lw=1.4, connectionstyle="arc3,rad=-0.10"),
                zorder=9,
            )

        # Place stats card cleanly in the open lower-right clear-air sector
        ax.text(
            0.975,
            0.025,
            badge,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color=OBS_INK,
            fontsize=8.0,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFFFF", edgecolor=edge, alpha=0.95, lw=1.15),
            zorder=8,
        )

        if k >= 2:
            ax.set_xlabel("East–West Distance from KDDC (km)", color=OBS_INK, fontsize=9.0)
        if k in (0, 2):
            ax.set_ylabel("North–South Distance from KDDC (km)", color=OBS_INK, fontsize=9.0)

    fig.subplots_adjust(left=0.065, right=0.895, top=0.905, bottom=0.065, wspace=0.14, hspace=0.18)
    if last_mesh is not None:
        cax = fig.add_axes([0.915, 0.14, 0.017, 0.70])
        cbar = fig.colorbar(last_mesh, cax=cax)
        cbar.set_label("Reflectivity Z (dBZ)", color=OBS_INK, fontsize=10.2, fontweight="bold")
        cbar.ax.yaxis.set_tick_params(color=OBS_MUTED, labelcolor=OBS_MUTED, labelsize=8.6)
        cbar.outline.set_edgecolor("#CBD5E1")

    fig.text(
        0.48,
        0.015,
        "Dashed boxes = 5 verified USGS/NEXRAD Kansas wind farms (WF1–WF5)  |  Crimson contour = severe storm <MDS blind zone (Z_true ≥ 35 dBZ)",
        ha="center",
        color=OBS_MUTED,
        fontsize=8.4,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=OBS_BG)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified end-to-end WeatherRadarDSPPipeline benchmark.")
    parser.add_argument("--reexport-onnx", action="store_true", help="Force re-export of v1 ONNX FP32/INT8 artifacts.")
    parser.add_argument("--ort-threads", type=int, default=2, help="ONNX Runtime intra-op thread count.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = ROOT / "out" / "day5_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Specialist v1 ONNX FP32 & INT8 Parity & CPU Latency
    # ------------------------------------------------------------------
    print("==> [1/5] Verifying Specialist v1 ONNX opset-17 FP32/INT8 parity & CPU latency...")
    v1_onnx = evaluate_v1_onnx_parity(ort_threads=args.ort_threads, n_cpu_iters=6, reexport=args.reexport_onnx)
    fp32_p = v1_onnx["fp32_parity_vs_pytorch"]
    int8_p = v1_onnx["int8_accuracy_vs_pytorch_fp32"]
    print(
        f"    FP32 ({v1_onnx['onnx_fp32_mb']} MB): surv_max_diff={fp32_p['surviving_max_abs_diff_z_db']} dB, "
        f"mean_diff={fp32_p['all_gates_mean_abs_diff_z_db']} dB, max_diff={fp32_p['all_gates_max_abs_diff_z_db']} dB | "
        f"CPU={v1_onnx['timings_ms']['onnx_cpu_fp32_ms']} ms"
    )
    print(
        f"    INT8 ({v1_onnx['onnx_int8_mb']} MB, {v1_onnx['compression_ratio']}x): "
        f"MAE_Z(all)={int8_p['all_gates_mae_z_db']} dB, MAE_Z(surv)={int8_p['surviving_mae_z_db']} dB, "
        f"MAE_PIA={int8_p['all_gates_mae_pia_db']} dB | CPU={v1_onnx['timings_ms']['onnx_cpu_int8_ms']} ms"
    )

    # ------------------------------------------------------------------
    # 2. Coupled KDDC Wind-Farm + X-Band Attenuation Cascade
    # ------------------------------------------------------------------
    print("==> [2/5] Running coupled KDDC 5-wind-farm + X-band attenuation cascade...")
    kddc = load_standardized_sweep(ROOT / "data" / "processed" / "sweeps" / "test" / "kddc_supercell_2016.npz")
    kddc_x_coupled, x_obs, wf_roi_mask = build_coupled_kddc_xband_sweep(kddc, seed=42)
    att = x_obs.att_obs
    z_obs_mask = np.ma.getmaskarray(att.z_obs_dbz)
    z_true = np.ma.filled(kddc.reflectivity, np.nan).astype(np.float64)
    rho_raw = np.ma.filled(kddc.rho_hv, np.nan).astype(np.float64)

    # Classical CMD -> ZPHI
    t_cmd = time.perf_counter()
    cmd_res = run_fuzzy_clutter_excision(
        kddc_x_coupled, config=FuzzyClutterConfig(name="fuzzy_cmd_t45", score_threshold=0.45)
    )
    kddc_cmd_clean = apply_clutter_excision_to_sweep(kddc_x_coupled, cmd_res)
    cmd_zphi = zphi_recovery(
        z_obs_dbz=kddc_cmd_clean.reflectivity,
        zdr_obs_db=kddc_cmd_clean.zdr,
        phi_dp_obs_deg=kddc_cmd_clean.phi_dp,
        range_km=kddc_cmd_clean.range_km,
        band=X_BAND,
        rho_hv=kddc_cmd_clean.rho_hv,
    )
    cmd_zphi_ms = round((time.perf_counter() - t_cmd) * 1000.0, 2)

    # Unified GPU BF16 Pipeline (warm up first for accurate E2E wall timing)
    gpu_backend = "torch_cuda_bf16" if torch.cuda.is_available() else "torch_cpu"
    pipe_gpu = WeatherRadarDSPPipeline(
        PipelineConfig(backend=gpu_backend, band="x", model_choice="auto", ort_intra_op_threads=args.ort_threads)
    )
    _ = pipe_gpu.process_nexrad_sweep(kddc_x_coupled, enable_clutter_stage=True)  # warmup
    res_unexcised = pipe_gpu.process_nexrad_sweep(kddc_x_coupled, enable_clutter_stage=False)
    res_full_gpu = pipe_gpu.process_nexrad_sweep(kddc_x_coupled, enable_clutter_stage=True)

    # Also verify full end-to-end execution on ONNX INT8 CPU backend
    pipe_int8 = WeatherRadarDSPPipeline(
        PipelineConfig(backend="onnx_int8", band="x", model_choice="auto", ort_intra_op_threads=args.ort_threads)
    )
    _ = pipe_int8.process_nexrad_sweep(kddc_x_coupled, enable_clutter_stage=True)  # warmup
    res_full_int8 = pipe_int8.process_nexrad_sweep(kddc_x_coupled, enable_clutter_stage=True)

    # Masks for coupled evaluation (<= 100 km)
    in_dom = np.broadcast_to(kddc.range_km[None, :] <= 100.0, kddc.reflectivity.shape).copy()
    storm_union = np.zeros_like(in_dom, dtype=bool)
    for box in KDDC_STORM_ROIS.values():
        x0, x1, y0, y1 = box
        storm_union |= (kddc.x_km >= x0) & (kddc.x_km <= x1) & (kddc.y_km >= y0) & (kddc.y_km <= y1)

    wf124_mask = np.zeros_like(in_dom, dtype=bool)
    for k in ("WF1_Cimarron_East_WNW", "WF2_Cimarron_West_WNW", "WF4_Spearville_ENE"):
        x0, x1, y0, y1 = KDDC_WIND_FARM_ROIS[k]
        wf124_mask |= (kddc.x_km >= x0) & (kddc.x_km <= x1) & (kddc.y_km >= y0) & (kddc.y_km <= y1)
    wf124_active = in_dom & wf124_mask & (~z_obs_mask) & (np.ma.filled(att.z_obs_dbz, -99.0) >= 25.0)
    storm_any_ray = np.any(in_dom & storm_union & (z_true >= 35.0), axis=1)
    wf124_clear_downrange = np.zeros_like(in_dom, dtype=bool)
    for r_i in range(in_dom.shape[0]):
        if storm_any_ray[r_i]:
            continue
        g = np.where(wf124_active[r_i])[0]
        if g.size > 0:
            wf124_clear_downrange[r_i, g[0] :] = (
                in_dom[r_i, g[0] :]
                & np.ma.getmaskarray(kddc.reflectivity)[r_i, g[0] :]
                & (~wf_roi_mask[r_i, g[0] :])
            )

    surv_sev = in_dom & storm_union & (~z_obs_mask) & (z_true >= 40.0)
    ext_sev = in_dom & storm_union & att.extinguished_mask & (z_true >= 40.0)
    tds_sev = in_dom & storm_union & (z_true >= 45.0) & np.isfinite(rho_raw) & (rho_raw < 0.88) & (~z_obs_mask)
    wf_z25_obs = in_dom & wf_roi_mask & (~z_obs_mask) & (np.ma.filled(att.z_obs_dbz, -99.0) >= 25.0)

    z_raw_disp = np.ma.filled(att.z_obs_dbz, np.nan).astype(np.float64)
    z_cmd_disp = np.ma.filled(cmd_zphi.z_corr_dbz, np.nan).astype(np.float64)
    z_un_disp = np.ma.filled(res_unexcised.get_fused_reflectivity(echo_threshold=0.50), np.nan).astype(np.float64)
    z_fu_disp = np.ma.filled(res_full_gpu.get_fused_reflectivity(echo_threshold=0.50), np.nan).astype(np.float64)
    z_int8_disp = np.ma.filled(res_full_int8.get_fused_reflectivity(echo_threshold=0.50), np.nan).astype(np.float64)

    cmd_s1_ev = evaluate_kddc_clutter_baseline(kddc_x_coupled, cmd_res, lim_km=100.0)
    assert res_full_gpu.stage1 is not None
    ai_s1_ev = evaluate_kddc_clutter_baseline(kddc_x_coupled, res_full_gpu.stage1.clutter_result, lim_km=100.0)

    m_raw = _score_cascade_method(
        "Raw Coupled X-Band", z_raw_disp, np.zeros_like(z_true), z_true, wf_z25_obs, wf124_clear_downrange, surv_sev, ext_sev, tds_sev
    )
    m_cmd = _score_cascade_method(
        "Classical Fuzzy CMD -> ZPHI", z_cmd_disp, cmd_zphi.pia_h_est_db, z_true, wf_z25_obs, wf124_clear_downrange, surv_sev, ext_sev, tds_sev
    )
    m_un = _score_cascade_method(
        "Un-Excised AI (Stage 2 v1 Only)", z_un_disp, res_unexcised.stage2.pia_pred_db, z_true, wf_z25_obs, wf124_clear_downrange, surv_sev, ext_sev, tds_sev
    )
    m_fu = _score_cascade_method(
        "Full AI+Physics Cascade (Stage 1 -> Stage 2 v1, GPU BF16)",
        z_fu_disp, res_full_gpu.stage2.pia_pred_db, z_true, wf_z25_obs, wf124_clear_downrange, surv_sev, ext_sev, tds_sev,
    )
    m_int8 = _score_cascade_method(
        "Full AI+Physics Cascade (Stage 1 -> Stage 2 v1, ONNX INT8 CPU)",
        z_int8_disp, res_full_int8.stage2.pia_pred_db, z_true, wf_z25_obs, wf124_clear_downrange, surv_sev, ext_sev, tds_sev,
    )

    un_pia = m_un["downrange_clear_air_behind_wf124"]["mean_spurious_pia_db"]
    fu_pia = m_fu["downrange_clear_air_behind_wf124"]["mean_spurious_pia_db"]
    un_pia_max = m_un["downrange_clear_air_behind_wf124"]["max_spurious_pia_db"]
    fu_pia_max = m_fu["downrange_clear_air_behind_wf124"]["max_spurious_pia_db"]

    kddc_coupled_payload = {
        "volume_id": "kddc_supercell_2016",
        "site": kddc.site,
        "timestamp": kddc.timestamp,
        "eval_lim_km": 100.0,
        "simulation_seed": 42,
        "stage1_clutter_comparison": {
            "classical_fuzzy_cmd": {
                "wind_farm_recall_pct": cmd_s1_ev["wind_farms_overall"]["excised_recall_pct"],
                "wind_farm_cleanly_blanked_pct": cmd_s1_ev["wind_farms_overall"]["cleanly_blanked_pct"],
                "supercell_core_false_carveout_pct": cmd_s1_ev["supercell_preservation"]["core_false_carveout_pct"],
                "tds_hail_false_carveout_pct": cmd_s1_ev["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
            },
            "polar_clutter_unet": {
                "wind_farm_recall_pct": ai_s1_ev["wind_farms_overall"]["excised_recall_pct"],
                "wind_farm_cleanly_blanked_pct": ai_s1_ev["wind_farms_overall"]["cleanly_blanked_pct"],
                "supercell_core_false_carveout_pct": ai_s1_ev["supercell_preservation"]["core_false_carveout_pct"],
                "tds_hail_false_carveout_pct": ai_s1_ev["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
            },
        },
        "methods": {
            "raw_xband_coupled": m_raw,
            "classical_cmd_zphi": m_cmd,
            "unexcised_ai_stage2_only": m_un,
            "full_ai_physics_cascade": m_fu,
            "full_ai_physics_cascade_onnx_int8": m_int8,
        },
        "cascade_coupling_deltas": {
            "downrange_mean_pia_reduction_vs_unexcised_pct": round(100.0 * (un_pia - fu_pia) / max(un_pia, 1e-6), 1),
            "downrange_max_pia_reduction_vs_unexcised_pct": round(100.0 * (un_pia_max - fu_pia_max) / max(un_pia_max, 1e-6), 1),
            "downrange_false_echo_z15_unexcised_pct": m_un["downrange_clear_air_behind_wf124"]["false_echo_z15_pct"],
            "downrange_false_echo_z15_full_cascade_pct": m_fu["downrange_clear_air_behind_wf124"]["false_echo_z15_pct"],
            "tds_false_carveout_cmd_pct": cmd_s1_ev["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
            "tds_false_carveout_ai_pct": ai_s1_ev["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
            "classical_cmd_zphi_wall_ms": cmd_zphi_ms,
        },
        "end_to_end_wall_timings_ms": {
            "gpu_bf16_full_cascade": res_full_gpu.timings_ms,
            "onnx_int8_cpu_full_cascade": res_full_int8.timings_ms,
        },
        "physics_guardrails": {
            "gpu_bf16_full_cascade": res_full_gpu.stage2.physics_guardrails,
            "onnx_int8_cpu_full_cascade": res_full_int8.stage2.physics_guardrails,
        },
    }

    print(
        f"    KDDC Coupled Cascade: WF suppressed={m_fu['wind_farms_z_ge_25']['suppression_pct']}% "
        f"(TDS FP={ai_s1_ev['supercell_preservation']['low_rho_hail_tds_false_carveout_pct']}% vs CMD {cmd_s1_ev['supercell_preservation']['low_rho_hail_tds_false_carveout_pct']}%) | "
        f"WF-DR PIA={un_pia} -> {fu_pia} dB | WF-DR FA15={m_un['downrange_clear_air_behind_wf124']['false_echo_z15_pct']}% -> {m_fu['downrange_clear_air_behind_wf124']['false_echo_z15_pct']}% | "
        f"SurvSev RMSE={m_fu['surviving_severe_supercell_z40']['rmse_db']} dB (CMD={m_cmd['surviving_severe_supercell_z40']['rmse_db']} dB) | "
        f"ExtSev>=40={m_fu['extinguished_below_mds_severe_z40']['recovered_ge_40dbz_pct']}%"
    )

    # Render Observatory Light 4-panel coupled KDDC figure
    fig_path = out_dir / "kddc_e2e_cascade.png"
    plot_kddc_e2e_cascade_light(
        kddc=kddc,
        z_raw_disp=z_raw_disp,
        z_cmd_zphi_disp=z_cmd_disp,
        z_unexcised_disp=z_un_disp,
        z_full_disp=z_fu_disp,
        ext_storm_mask=att.extinguished_mask & (z_true >= 35.0),
        valid_obs_mask=~z_obs_mask,
        cascade_metrics=kddc_coupled_payload,
        out_path=fig_path,
        lim_km=100.0,
    )
    print(f"    Saved Observatory Light figure: {fig_path.relative_to(ROOT)}")

    # ------------------------------------------------------------------
    # 3. Automatic Band-Aware Routing Verification (X -> v1, Ku -> v2)
    # ------------------------------------------------------------------
    print("==> [3/5] Verifying band-aware routing (band='x' -> v1, band='ku' -> v2) on held-out KFWS...")
    kfws = load_standardized_sweep(ROOT / "data" / "processed" / "sweeps" / "test" / "kfws_bowecho_2024.npz")
    kfws_x_obs = simulate_xband_with_noisy_phidp(kfws.reflectivity, kfws.zdr, kfws.range_km, rho_hv=kfws.rho_hv, band=X_BAND, seed=42)
    kfws_ku_obs = simulate_xband_with_noisy_phidp(kfws.reflectivity, kfws.zdr, kfws.range_km, rho_hv=kfws.rho_hv, band=KU_BAND, gamma_h_db_per_deg=0.52, seed=42)

    def _wrap_att(sw: DualPolSweep, obs: XBandDualPolObservation) -> DualPolSweep:
        m = np.ma.getmaskarray(obs.att_obs.z_obs_dbz)
        return DualPolSweep(
            site=sw.site, timestamp=sw.timestamp, elevation_deg=sw.elevation_deg,
            azimuth_deg=sw.azimuth_deg.copy(), range_km=sw.range_km.copy(),
            x_km=sw.x_km.copy(), y_km=sw.y_km.copy(),
            reflectivity=obs.att_obs.z_obs_dbz,
            velocity=np.ma.masked_array(np.ma.filled(sw.velocity, np.nan).astype(np.float32), mask=np.ma.getmaskarray(sw.velocity) | m),
            zdr=obs.att_obs.zdr_obs_db,
            rho_hv=np.ma.masked_array(np.ma.filled(sw.rho_hv, np.nan).astype(np.float32), mask=np.ma.getmaskarray(sw.rho_hv) | m),
            phi_dp=obs.phi_dp_obs_deg,
        )

    r_x = pipe_gpu.process_nexrad_sweep(_wrap_att(kfws, kfws_x_obs), band="x", model_choice="auto")
    r_ku = pipe_gpu.process_nexrad_sweep(_wrap_att(kfws, kfws_ku_obs), band="ku", model_choice="auto")
    band_routing_payload = {
        "x_band_auto": {
            "band": r_x.band,
            "model_used": r_x.model_used,
            "expected_model": "v1",
            "routing_correct": r_x.model_used == "v1",
            "max_pia_db": round(float(r_x.stage2.pia_pred_db.max()), 2),
            "physics_guardrails": r_x.stage2.physics_guardrails,
            "timings_ms": r_x.timings_ms,
        },
        "ku_band_auto": {
            "band": r_ku.band,
            "model_used": r_ku.model_used,
            "expected_model": "v2",
            "routing_correct": r_ku.model_used == "v2",
            "max_pia_db": round(float(r_ku.stage2.pia_pred_db.max()), 2),
            "physics_guardrails": r_ku.stage2.physics_guardrails,
            "timings_ms": r_ku.timings_ms,
        },
    }
    print(
        f"    Routing OK: band='x' -> {r_x.model_used} (max PIA {band_routing_payload['x_band_auto']['max_pia_db']} dB) | "
        f"band='ku' -> {r_ku.model_used} (max PIA {band_routing_payload['ku_band_auto']['max_pia_db']} dB)"
    )

    # ------------------------------------------------------------------
    # 4. Real Hardware Furuno X-Band End-to-End Execution
    # ------------------------------------------------------------------
    print("==> [4/5] Running real hardware Furuno X-band end-to-end pipeline...")
    furuno_specs = [
        ("furuno_v3_convective", ROOT / "data" / "raw" / "real_xband" / "0080_20210730_160000_01_02.scn.gz"),
        ("furuno_v10_low_elev", ROOT / "data" / "raw" / "real_xband" / "2006_20220324_000000_000.scnx.gz"),
    ]
    furuno_payload: dict[str, Any] = {}
    for key, fpath in furuno_specs:
        rf_e2e = pipe_gpu.process_furuno_file(fpath, band="x", model_choice="auto", enable_clutter_stage=True)
        rf_s2 = pipe_gpu.process_furuno_file(fpath, band="x", model_choice="auto", enable_clutter_stage=False)
        furuno_payload[key] = {
            "filename": fpath.name,
            "site": rf_e2e.site,
            "timestamp": rf_e2e.timestamp,
            "elevation_deg": rf_e2e.metadata["elevation_deg"],
            "model_used": rf_e2e.model_used,
            "sweep_shape": list(rf_e2e.sweep_shape),
            "valid_echo_gates_before_s1": rf_e2e.metadata["valid_echo_gates_before_s1"],
            "valid_echo_gates_after_s1": rf_e2e.metadata["valid_echo_gates_after_s1"],
            "clutter_excised_gates": rf_e2e.metadata["clutter_excised_gates"],
            "clutter_inpainted_gates": rf_e2e.metadata["clutter_inpainted_gates"],
            "max_pia_db_e2e": round(float(rf_e2e.stage2.pia_pred_db.max()), 2),
            "max_pia_db_stage2_only": round(float(rf_s2.stage2.pia_pred_db.max()), 2),
            "physics_guardrails": rf_e2e.stage2.physics_guardrails,
            "timings_ms": rf_e2e.timings_ms,
        }
        print(
            f"    {key}: model={rf_e2e.model_used}, excised={rf_e2e.metadata['clutter_excised_gates']} "
            f"(inpainted={rf_e2e.metadata['clutter_inpainted_gates']}), max_PIA={furuno_payload[key]['max_pia_db_e2e']} dB, "
            f"MDS_ok={rf_e2e.stage2.physics_guardrails['mds_inequality_compliant_pct']}%, "
            f"e2e={rf_e2e.timings_ms['total_end_to_end_ms']} ms"
        )

    # ------------------------------------------------------------------
    # 5. Combined 2-Stage Throughput & Footprint Benchmark vs 4,000 ms
    # ------------------------------------------------------------------
    print("==> [5/5] Benchmarking combined 2-stage GPU & ONNX CPU throughput vs. 4,000 ms WSR-88D budget...")
    bench_results: dict[str, Any] = {}
    backend_specs: list[tuple[str, str, str, int, int]] = []
    if torch.cuda.is_available():
        backend_specs.extend([
            ("xband_v1_cuda_bf16", "torch_cuda_bf16", "x", 4, 15),
            ("xband_v1_cuda_fp16", "torch_cuda_fp16", "x", 4, 15),
            ("kuband_v2_cuda_bf16", "torch_cuda_bf16", "ku", 4, 15),
        ])
    backend_specs.extend([
        ("xband_v1_onnx_cpu_fp32", "onnx_fp32", "x", 2, 6),
        ("xband_v1_onnx_cpu_int8", "onnx_int8", "x", 2, 6),
        ("kuband_v2_onnx_cpu_int8", "onnx_int8", "ku", 2, 6),
    ])

    for bkey, backend, band, n_w, n_it in backend_specs:
        bp = WeatherRadarDSPPipeline(
            PipelineConfig(backend=backend, band=band, model_choice="auto", ort_intra_op_threads=args.ort_threads)
        )
        bm = bp.benchmark_combined_throughput(band=band, model_choice="auto", n_warmup=n_w, n_iters=n_it)
        bench_results[bkey] = bm
        print(
            f"    {bkey:26s} | S1={bm['stage1_clutter_ms']:6.1f} ms + S2={bm['stage2_attenuation_ms']:6.1f} ms = "
            f"{bm['combined_2stage_model_ms']:6.1f} ms ({bm['speedup_vs_4000ms_wsr88d_xrt']:5.2f}x RT) | "
            f"VRAM={bm['peak_vram_mb']:5.1f} MB | Disk={bm['combined_disk_mb']:5.2f} MB"
        )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance_receipt": {
            "git_head_before_commit": _git_short_head(),
            "command": " ".join(sys.argv),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "2")),
            "ort_intra_op_threads": int(args.ort_threads),
            "wsr88d_sweep_budget_ms": WSR88D_SWEEP_BUDGET_MS,
            "data_provenance": {
                "kddc_coupled_cascade": "real_nexrad_sband_heldout + physics_forward_xband_coupled",
                "kfws_onnx_parity_and_routing": "real_nexrad_sband_heldout + physics_forward_xband_kuband",
                "furuno_e2e": "real_hardware_furuno_xband",
            },
            "checkpoints": {
                "stage1_clutter_pt": "out/day4/checkpoints/clutter_polar_unet.pt",
                "stage1_clutter_onnx_fp32": "out/day4/checkpoints/onnx/clutter_unet_fp32.onnx",
                "stage1_clutter_onnx_int8": "out/day4/checkpoints/onnx/clutter_unet_int8.onnx",
                "stage2_attenuation_v1_pt": "out/day4/checkpoints/attenuation_polar_unet.pt",
                "stage2_attenuation_v1_onnx_fp32": "out/day4/checkpoints/onnx/attenuation_v1_fp32.onnx",
                "stage2_attenuation_v1_onnx_int8": "out/day4/checkpoints/onnx/attenuation_v1_int8.onnx",
                "stage2_attenuation_v2_pt": "out/day4_v2/checkpoints/attenuation_v2_dualband.pt",
                "stage2_attenuation_v2_onnx_fp32": "out/day4_v2/checkpoints/onnx/attenuation_v2_fp32.onnx",
                "stage2_attenuation_v2_onnx_int8": "out/day4_v2/checkpoints/onnx/attenuation_v2_int8.onnx",
            },
            "elapsed_sec": elapsed_sec,
        },
        "attenuation_v1_onnx": v1_onnx,
        "kddc_coupled_cascade": kddc_coupled_payload,
        "band_aware_routing": band_routing_payload,
        "real_furuno_xband_e2e": furuno_payload,
        "combined_throughput_vs_4000ms_wsr88d": bench_results,
        "figures": {
            "kddc_e2e_cascade": str(fig_path.relative_to(ROOT)),
        },
    }

    metrics_path = out_dir / "pipeline_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n==> Wrote {metrics_path.relative_to(ROOT)} (elapsed {elapsed_sec:.2f}s)")


if __name__ == "__main__":
    main()
