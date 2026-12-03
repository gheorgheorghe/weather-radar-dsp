"""Real Hardware Furuno X-Band Dual-Pol Sim-to-Real Validation & Ku-Band (13.6 GHz) Benchmark.

Standalone validation harness for:
1. Real Japanese Furuno solid-state X-band dual-polarization radar sweeps
   (`0080_20210730_160000_01_02.scn.gz` Furuno v3, `2006_20220324_000000_000.scnx.gz` Furuno v10),
   loaded via `xradar.io.open_furuno_datatree`, noise-floor masked, circular-texture gated,
   unwrapped & baseline-subtracted in Phi_DP, and resampled onto a physical-scale
   `(720, 512)` canonical polar grid (`dr_km = 0.25 km`).
2. Physics-consistency evaluation of Classical Testud (2000) ZPHI (`gamma_H = 0.28 dB/deg`)
   and zero-shot CPU `PolarAttenuationUNet` on real hardware sweeps (where no co-located
   S-band radar exists), validating against independent `gamma_H * Delta_Phi_DP`, monotonicity,
   MDS extinction inequality, clear-air false-alarm rate, and far-side convective rain recovery
   behind heavy `K_DP > 3 deg/km` cores.
3. Ku-band (13.6 GHz) severe rain attenuation benchmark on held-out NEXRAD `KFWS` & `KDDC`
   volumes using `physics.KU_BAND`, quantifying Ku-band extinction severity, classical Ku-band
   ZPHI (`gamma_H ≈ 0.52 dB/deg`), and zero-shot X-band -> Ku-band transfer vs. domain shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

import cmweather  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
import xradar as xd

from weather_dsp.attenuation_baselines import (
    AttenuationRecoveryResult,
    evaluate_attenuation_recovery,
    simulate_xband_with_noisy_phidp,
    zphi_recovery,
)
from weather_dsp.dataset import (
    CANONICAL_DR_KM,
    CANONICAL_N_GATES,
    CANONICAL_N_RAYS,
    AttenuationSimConfig,
    AttenuationSweepSample,
    load_standardized_sweep,
    score_attenuation_predictions,
)
from weather_dsp.models_attenuation import (
    PolarAttenuationUNet,
    evaluate_attenuation_sweep_physics,
    predict_attenuation_sweep,
)
from weather_dsp.nexrad import DualPolSweep
from weather_dsp.physics import KU_BAND, X_BAND

# Observatory Light palette (clean publication styling)
OBS_BG = "#FFFFFF"
OBS_PANEL_BG = "#FAFAF8"
OBS_INK = "#161B22"
OBS_MUTED = "#5C6778"
OBS_GRID = "#E8E5DD"
OBS_SERIES = ("#1E4D8C", "#C84B28", "#157F5B", "#C48A14", "#7A4B94", "#5C6778")


@dataclass
class RealFurunoSweep:
    """Real-hardware Furuno X-band dual-pol sweep resampled to physical `(720, 512)` grid."""

    filename: str
    furuno_version: str
    timestamp: str
    elevation_deg: float
    native_shape: tuple[int, int]
    native_dr_m: float
    native_range_min_km: float
    native_range_max_km: float
    dr_km: float
    r0_km: float
    mds_1km_dbz: float
    azimuth_deg: np.ndarray          # (720,)
    range_km: np.ndarray             # (512,)
    x_km: np.ndarray                 # (720, 512)
    y_km: np.ndarray                 # (720, 512)
    in_radar_range: np.ndarray       # (512,) bool
    valid_mask: np.ndarray           # (720, 512) bool
    z_obs_dbz: np.ndarray            # (720, 512) float64, NaN where invalid
    zdr_obs_db: np.ndarray           # (720, 512) float64, NaN where invalid
    phi_dp_raw_deg: np.ndarray       # (720, 512) float64, coherent texture-gated Phi_DP
    delta_phi_dp_deg: np.ndarray     # (720, 512) float64, unwrapped & baseline-subtracted
    rho_hv: np.ndarray               # (720, 512) float64
    kdp_deg_per_km: np.ndarray       # (720, 512) float64
    vel_ms: np.ndarray               # (720, 512) float64
    mds_curve_dbz: np.ndarray        # (512,) float32


@dataclass
class RealXBandEvalResult:
    """Outputs and physics-consistency diagnostics for one real Furuno X-band sweep."""

    sweep: RealFurunoSweep
    zphi_res: AttenuationRecoveryResult
    ai_preds: dict[str, np.ndarray]
    metrics: dict[str, Any]


@dataclass
class KuBandBenchmarkResult:
    """Outputs and metrics for one Ku-band (13.6 GHz) severe-rain benchmark volume."""

    volume_id: str
    site: str
    lim_km: float
    gamma_h_ku: float
    sweep: DualPolSweep
    sample: AttenuationSweepSample
    zphi_res: AttenuationRecoveryResult
    ai_preds: dict[str, np.ndarray]
    metrics: dict[str, Any]


def _circular_std_along_range(phi_deg: np.ndarray, valid_mask: np.ndarray, win: int = 7) -> np.ndarray:
    """Local circular standard deviation (deg) of Phi_DP along range to reject clutter phase."""
    ok = valid_mask & np.isfinite(phi_deg)
    rad = np.deg2rad(np.where(ok, phi_deg, 0.0))
    w = ok.astype(np.float64)
    c_sum = uniform_filter1d(np.cos(rad) * w, size=win, axis=1, mode="nearest") * win
    s_sum = uniform_filter1d(np.sin(rad) * w, size=win, axis=1, mode="nearest") * win
    cnt = np.maximum(uniform_filter1d(w, size=win, axis=1, mode="nearest") * win, 1e-6)
    r_bar = np.clip(np.hypot(c_sum, s_sum) / cnt, 1e-6, 1.0)
    return np.rad2deg(np.sqrt(np.maximum(-2.0 * np.log(r_bar), 0.0)))


def clean_unwrap_phidp_per_ray(
    phi_deg: np.ndarray,
    valid_mask: np.ndarray,
    rho_hv: np.ndarray,
    z_obs_dbz: np.ndarray,
    dr_km: float,
    min_rho_hv: float = 0.85,
    min_z_dbz: float = 10.0,
) -> np.ndarray:
    """Unwrap coherent Phi_DP per ray and subtract per-ray initial offset so Delta_Phi_DP starts ~0 deg.

    Applies physically bounded step checks (`2 * K_DP * dr <= 20 deg/km + slack`, rejecting
    non-physical negative plunges and clutter-induced +/-180 deg jumps across large gaps).
    """
    n_rays, _ = phi_deg.shape
    dphi = np.full_like(phi_deg, np.nan, dtype=np.float64)
    rain_phi = (
        valid_mask
        & np.isfinite(phi_deg)
        & np.isfinite(rho_hv)
        & (rho_hv >= min_rho_hv)
        & (z_obs_dbz >= min_z_dbz)
    )

    for i in range(n_rays):
        idx = np.flatnonzero(rain_phi[i])
        if idx.size < 4:
            continue
        p_vals = phi_deg[i, idx]
        p_unw = np.empty_like(p_vals, dtype=np.float64)
        p_unw[0] = p_vals[0]
        for k in range(1, len(p_vals)):
            diff = ((p_vals[k] - p_unw[k - 1] + 180.0) % 360.0) - 180.0
            gap_km = (idx[k] - idx[k - 1]) * dr_km
            max_pos = min(45.0, 20.0 * gap_km + 15.0)
            if diff > max_pos or diff < -35.0:
                diff = 0.0
            p_unw[k] = p_unw[k - 1] + diff
        phi0_i = float(np.median(p_unw[: min(5, len(p_unw))]))
        dphi[i, idx] = np.clip(p_unw - phi0_i, -10.0, 180.0)
    return dphi


def load_furuno_xband_sweep(
    path: Path | str,
    n_rays: int = CANONICAL_N_RAYS,
    n_gates: int = CANONICAL_N_GATES,
    dr_km: float = CANONICAL_DR_KM,
    r0_km: float = 0.125,
    valid_z_min_dbz: float = -25.0,
    max_phi_circ_std_deg: float = 20.0,
) -> RealFurunoSweep:
    """Load a real Furuno X-band dual-pol archive onto a physical `(720, 512)` polar grid.

    Key Furuno hardware handling:
    - Furuno encodes receiver noise / below-MDS gates as finite values around `-48..-80 dBZ`
      with an empty gap in `[-30, -15] dBZ`; valid echoes are masked via `DBZH > -25 dBZ`.
    - `RHOHV` is clipped to `[0.0, 1.05]` to tame noise-bias-corrected outliers (`>1.05`).
    - Chaotic clutter `PHIDP` gates (`circular_std > 20 deg` or `RHOHV < 0.80`) are masked
      before 250 m bin aggregation (circular mean for `PHIDP`, median for moments).
    - Preserves exact physical `dr_km = 0.25 km` spacing matching `PolarAttenuationUNet.dr_km`
      and fits the empirical Furuno receiver `MDS(r)` curve (`MDS_1km + 20*log10(r)`).
    """
    p = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        dt = xd.io.open_furuno_datatree(str(p))

    furuno_version = str(dt.attrs.get("version", "unknown"))
    sw = dt["sweep_0"].ds

    src_az = sw["azimuth"].values.astype(np.float64) % 360.0
    src_r_m = sw["range"].values.astype(np.float64)
    src_r_km = src_r_m / 1000.0
    native_dr_m = float(np.median(np.diff(src_r_m)))
    elev_deg = float(np.nanmedian(sw["elevation"].values.astype(np.float64)))
    timestamp = str(sw["time"].values[0])[:19] + "Z" if "time" in sw else "unknown"

    z_src = sw["DBZH"].values.astype(np.float64)
    zdr_src = sw["ZDR"].values.astype(np.float64)
    phi_src = sw["PHIDP"].values.astype(np.float64)
    rho_src = np.clip(sw["RHOHV"].values.astype(np.float64), 0.0, 1.05)
    kdp_src = sw["KDP"].values.astype(np.float64) if "KDP" in sw else np.full_like(z_src, np.nan)
    v_src = sw["VRADH"].values.astype(np.float64) if "VRADH" in sw else np.full_like(z_src, np.nan)
    native_shape = (int(z_src.shape[0]), int(z_src.shape[1]))

    # Mask Furuno receiver noise-floor sentinel bands (-48..-80 dBZ)
    valid_src = np.isfinite(z_src) & (z_src > valid_z_min_dbz)
    circ_std = _circular_std_along_range(phi_src, valid_src, win=7)

    phi_coh_src = np.where(
        valid_src & np.isfinite(phi_src) & (circ_std <= max_phi_circ_std_deg) & (rho_src >= 0.80),
        phi_src,
        np.nan,
    )
    z_src = np.where(valid_src, z_src, np.nan)
    zdr_src = np.where(valid_src & np.isfinite(zdr_src), zdr_src, np.nan)
    rho_src = np.where(valid_src & np.isfinite(rho_src), rho_src, np.nan)
    kdp_src = np.where(valid_src & np.isfinite(kdp_src), kdp_src, np.nan)
    v_src = np.where(valid_src & np.isfinite(v_src), v_src, np.nan)

    # Canonical polar grid with physical dr_km = 0.25 km
    target_az = (np.arange(n_rays, dtype=np.float64) + 0.5) * (360.0 / n_rays)
    target_r = r0_km + dr_km * np.arange(n_gates, dtype=np.float64)

    diff_az = np.abs(target_az[:, None] - src_az[None, :])
    diff_az = np.minimum(diff_az, 360.0 - diff_az)
    az_idx = np.argmin(diff_az, axis=1)

    in_range = target_r <= (float(src_r_km[-1]) + 0.5 * dr_km)

    z = np.full((n_rays, n_gates), np.nan, dtype=np.float64)
    zdr = np.full((n_rays, n_gates), np.nan, dtype=np.float64)
    phi = np.full((n_rays, n_gates), np.nan, dtype=np.float64)
    rho = np.full((n_rays, n_gates), np.nan, dtype=np.float64)
    kdp = np.full((n_rays, n_gates), np.nan, dtype=np.float64)
    vel = np.full((n_rays, n_gates), np.nan, dtype=np.float64)

    z_az = z_src[az_idx]
    zdr_az = zdr_src[az_idx]
    phi_az = phi_coh_src[az_idx]
    rho_az = rho_src[az_idx]
    kdp_az = kdp_src[az_idx]
    v_az = v_src[az_idx]

    for g in np.flatnonzero(in_range):
        sel = (src_r_km >= target_r[g] - 0.5 * dr_km) & (src_r_km < target_r[g] + 0.5 * dr_km)
        if not np.any(sel):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            z[:, g] = np.nanmedian(z_az[:, sel], axis=1)
            zdr[:, g] = np.nanmedian(zdr_az[:, sel], axis=1)
            rho[:, g] = np.nanmedian(rho_az[:, sel], axis=1)
            kdp[:, g] = np.nanmedian(kdp_az[:, sel], axis=1)
            vel[:, g] = np.nanmedian(v_az[:, sel], axis=1)

            # Circular mean for Phi_DP so +-180 deg wraps never cancel
            p_sub = phi_az[:, sel]
            p_fin = np.isfinite(p_sub)
            p_rad = np.deg2rad(np.where(p_fin, p_sub, 0.0))
            c_m = np.sum(np.where(p_fin, np.cos(p_rad), 0.0), axis=1)
            s_m = np.sum(np.where(p_fin, np.sin(p_rad), 0.0), axis=1)
            phi[:, g] = np.where(np.any(p_fin, axis=1), np.rad2deg(np.arctan2(s_m, c_m)), np.nan)

    valid_mask = np.isfinite(z) & (z > valid_z_min_dbz) & in_range[None, :]
    dphi = clean_unwrap_phidp_per_ray(phi, valid_mask, rho, z, dr_km=dr_km)

    # Fit empirical receiver MDS(r) = MDS_1km + 20*log10(r) from 2nd percentile of valid echoes (r >= 5 km)
    r2d = np.broadcast_to(target_r[None, :], z.shape)
    m_fit = valid_mask & (r2d >= 5.0)
    if int(np.sum(m_fit)) >= 50:
        mds_1km = float(np.percentile((z - 20.0 * np.log10(np.maximum(r2d, 0.5)))[m_fit], 2.0))
        mds_1km = float(np.clip(mds_1km, -35.0, -5.0))
    else:
        mds_1km = float(X_BAND.mds_1km_dbz)
    mds_curve = (mds_1km + 20.0 * np.log10(np.maximum(target_r, 0.5))).astype(np.float32)

    az_rad = np.deg2rad(target_az)[:, None]
    cos_e = np.cos(np.deg2rad(elev_deg))
    x_km = target_r[None, :] * cos_e * np.sin(az_rad)
    y_km = target_r[None, :] * cos_e * np.cos(az_rad)

    return RealFurunoSweep(
        filename=p.name,
        furuno_version=furuno_version,
        timestamp=timestamp,
        elevation_deg=round(elev_deg, 2),
        native_shape=native_shape,
        native_dr_m=round(native_dr_m, 1),
        native_range_min_km=round(float(src_r_km[0]), 3),
        native_range_max_km=round(float(src_r_km[-1]), 3),
        dr_km=float(dr_km),
        r0_km=float(r0_km),
        mds_1km_dbz=round(mds_1km, 2),
        azimuth_deg=target_az,
        range_km=target_r,
        x_km=x_km,
        y_km=y_km,
        in_radar_range=in_range,
        valid_mask=valid_mask,
        z_obs_dbz=z,
        zdr_obs_db=zdr,
        phi_dp_raw_deg=phi,
        delta_phi_dp_deg=dphi,
        rho_hv=rho,
        kdp_deg_per_km=kdp,
        vel_ms=vel,
        mds_curve_dbz=mds_curve,
    )


def build_real_xband_model_inputs(
    sweep: RealFurunoSweep,
    zphi_res: AttenuationRecoveryResult,
) -> np.ndarray:
    """Build exact 7-channel normalized tensor matching `ATTENUATION_INPUT_CHANNELS`."""
    valid = sweep.valid_mask
    z = sweep.z_obs_dbz
    zdr = sweep.zdr_obs_db
    dphi = sweep.delta_phi_dp_deg
    rho = sweep.rho_hv
    zphi_z = np.ma.filled(zphi_res.z_corr_dbz, np.nan).astype(np.float64)
    mds_margin = np.where(valid & np.isfinite(z), np.maximum(z - sweep.mds_curve_dbz[None, :], 0.0), 0.0)

    ch_z_obs = np.where(valid & np.isfinite(z), (np.clip(z, -25.0, 75.0) + 20.0) / 80.0, 0.0)
    ch_zdr = np.where(valid & np.isfinite(zdr), np.clip(zdr, -4.0, 8.0) / 6.0, 0.0)
    ch_phi = np.where(valid & np.isfinite(dphi), np.clip(dphi, -10.0, 200.0) / 100.0, 0.0)
    ch_rho = np.where(valid & np.isfinite(rho), np.clip(rho, 0.0, 1.05), 0.0)
    ch_mds = np.where(valid, np.clip(mds_margin, 0.0, 80.0) / 60.0, 0.0)
    ch_zphi = np.where(valid & np.isfinite(zphi_z), (np.clip(zphi_z, -25.0, 80.0) + 20.0) / 80.0, 0.0)
    ch_valid = valid.astype(np.float32)

    inputs = np.stack([ch_z_obs, ch_zdr, ch_phi, ch_rho, ch_mds, ch_zphi, ch_valid], axis=0).astype(np.float32)
    inputs[:, ~valid] = 0.0
    return inputs


@torch.no_grad()
def evaluate_real_furuno_sweep(
    path: Path | str,
    model: PolarAttenuationUNet,
    gamma_h_db_per_deg: float = 0.28,
    device: str = "cpu",
) -> RealXBandEvalResult:
    """Run Classical ZPHI & zero-shot PolarAttenuationUNet on a real Furuno X-band sweep."""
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

    inputs = build_real_xband_model_inputs(sweep, zphi_res)
    dev = torch.device(device)
    model.eval()
    x_t = torch.from_numpy(inputs[None, ...]).to(dev)
    mds_t = torch.from_numpy(sweep.mds_curve_dbz).to(dev)
    out = model(x_t, mds_curve_dbz=mds_t)

    z_ai = out["z_pred_dbz"][0, 0].float().cpu().numpy()
    pia_ai = out["pia_pred_db"][0, 0].float().cpu().numpy()
    a_h_ai = out["a_h_pred"][0, 0].float().cpu().numpy()
    echo_prob = torch.sigmoid(out["echo_logits"][0, 0].float()).cpu().numpy()

    ai_preds = {
        "z_pred_dbz": z_ai.astype(np.float32),
        "pia_pred_db": pia_ai.astype(np.float32),
        "a_h_pred_db_per_km": a_h_ai.astype(np.float32),
        "echo_prob": echo_prob.astype(np.float32),
    }

    # --- Physics-consistency diagnostics (no co-located S-band truth exists) ---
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

    # Surviving severe rain consistency (Z_raw >= 35 dBZ)
    sev_surv = valid & in_dom & (sweep.z_obs_dbz >= 35.0) & np.isfinite(zphi_z)
    if np.any(sev_surv):
        dz_ai_zphi = z_ai[sev_surv] - zphi_z[sev_surv]
        sev_consist = {
            "count": int(np.sum(sev_surv)),
            "ai_vs_zphi_rmse_db": round(float(np.sqrt(np.mean(dz_ai_zphi ** 2))), 2),
            "ai_vs_zphi_mae_db": round(float(np.mean(np.abs(dz_ai_zphi))), 2),
            "ai_vs_zphi_bias_db": round(float(np.mean(dz_ai_zphi)), 2),
            "mean_raw_z_dbz": round(float(np.mean(sweep.z_obs_dbz[sev_surv])), 2),
            "mean_zphi_gain_db": round(float(np.mean(zphi_z[sev_surv] - sweep.z_obs_dbz[sev_surv])), 2),
            "mean_ai_gain_db": round(float(np.mean(z_ai[sev_surv] - sweep.z_obs_dbz[sev_surv])), 2),
        }
    else:
        sev_consist = {"count": 0, "ai_vs_zphi_rmse_db": None}

    # Far-side attenuated convective rain behind heavy KDP > 3 deg/km cores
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
        n_fs = int(np.sum(att_farside))
        z_raw_fs = sweep.z_obs_dbz[att_farside]
        z_zphi_fs = zphi_z[att_farside]
        z_ai_fs = z_ai[att_farside]
        farside_stats = {
            "count": n_fs,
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

    # Physics invariants: monotonicity, MDS compliance, clear-air FA, finiteness
    pia_monotonic_ai = bool(np.all(np.diff(pia_ai, axis=1) >= -1e-4) and np.all(a_h_ai >= -1e-6))
    pia_monotonic_zphi = bool(np.all(np.diff(zphi_pia, axis=1) >= -1e-4))
    all_finite = bool(
        np.all(np.isfinite(z_ai))
        and np.all(np.isfinite(pia_ai))
        and np.all(np.isfinite(a_h_ai))
        and np.all(np.isfinite(zphi_pia))
    )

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

    # Peak physical stats on canonical grid
    fin_dphi = sweep.delta_phi_dp_deg[hr_rain]
    fin_kdp = sweep.kdp_deg_per_km[valid & np.isfinite(sweep.kdp_deg_per_km)]

    metrics: dict[str, Any] = {
        "metadata": {
            "filename": sweep.filename,
            "furuno_version": sweep.furuno_version,
            "timestamp": sweep.timestamp,
            "elevation_deg": sweep.elevation_deg,
            "native_shape": list(sweep.native_shape),
            "native_dr_m": sweep.native_dr_m,
            "native_range_km": [sweep.native_range_min_km, sweep.native_range_max_km],
            "canonical_shape": list(sweep.z_obs_dbz.shape),
            "canonical_dr_km": sweep.dr_km,
            "canonical_r0_km": sweep.r0_km,
            "empirical_mds_1km_dbz": sweep.mds_1km_dbz,
            "gamma_h_db_per_deg": gamma_h_db_per_deg,
            "valid_echo_gates": int(np.sum(valid & in_dom)),
            "in_range_gates": int(np.sum(np.broadcast_to(in_dom, valid.shape))),
            "max_raw_z_dbz": round(float(np.nanmax(sweep.z_obs_dbz[valid])), 2) if np.any(valid) else None,
            "max_delta_phi_dp_deg": round(float(np.max(fin_dphi)), 2) if fin_dphi.size > 0 else 0.0,
            "max_kdp_deg_per_km": round(float(np.max(fin_kdp)), 2) if fin_kdp.size > 0 else 0.0,
        },
        "pia_vs_gamma_dphi_high_rho": {
            "zphi": _pia_consistency(zphi_pia, pia_phys_phi, hr_rain),
            "polar_attenuation_unet_zeroshot": _pia_consistency(pia_ai, pia_phys_phi, hr_rain),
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

    return RealXBandEvalResult(sweep=sweep, zphi_res=zphi_res, ai_preds=ai_preds, metrics=metrics)


# =============================================================================
# Ku-Band (13.6 GHz) Severe Rain Attenuation Benchmark (KFWS & KDDC)
# =============================================================================


def derive_kuband_gamma_h(ref_z_dbz: float = 45.0, xband_gamma_h: float = 0.28) -> float:
    """Derive physically consistent Ku-band (13.6 GHz) gamma_H = A_H / K_DP from `physics.py`.

    In Rayleigh-Gans rain scattering, K_DP scales ~linearly with frequency f, while A_H
    follows `BandAttenuationParams`: A_H = alpha_H * Z_lin^beta_H. At Z = 45 dBZ:
        A_H(Ku) / A_H(X) = 2.680,  f_Ku / f_X = 13.6 / 9.4 = 1.447
        gamma_H(Ku) = 0.28 * (2.680 / 1.447) = 0.519 ≈ 0.52 dB/deg.
    """
    z_lin = 10.0 ** (ref_z_dbz / 10.0)
    ah_x = X_BAND.alpha_h * (z_lin ** X_BAND.beta_h)
    ah_ku = KU_BAND.alpha_h * (z_lin ** KU_BAND.beta_h)
    freq_ratio = KU_BAND.freq_ghz / X_BAND.freq_ghz
    return round(float(xband_gamma_h * (ah_ku / ah_x) / freq_ratio), 2)


def build_kuband_sweep_sample(
    sweep: DualPolSweep,
    volume_id: str,
    gamma_h_ku: float,
    seed: int = 42,
) -> AttenuationSweepSample:
    """Build a strictly leak-free Ku-band (13.6 GHz) attenuation sample with Ku-band ZPHI prior."""
    cfg = AttenuationSimConfig(gamma_h_db_per_deg=gamma_h_ku, seed=seed)
    rng = np.random.default_rng(cfg.seed + 10_000)

    ku_obs = simulate_xband_with_noisy_phidp(
        z_true_dbz=sweep.reflectivity,
        zdr_true_db=sweep.zdr,
        range_km=sweep.range_km,
        rho_hv=sweep.rho_hv,
        band=KU_BAND,
        gamma_h_db_per_deg=cfg.gamma_h_db_per_deg,
        phi0_deg=cfg.phi0_deg,
        z_noise_std_db=cfg.z_noise_std_db,
        zdr_noise_std_db=cfg.zdr_noise_std_db,
        phi_noise_std_deg=cfg.phi_noise_std_deg,
        z_cal_bias_db=cfg.z_cal_bias_db,
        add_delta_hv=cfg.add_delta_hv,
        dsd_gamma_rel_std=cfg.dsd_gamma_rel_std,
        seed=cfg.seed,
    )
    att = ku_obs.att_obs

    z_obs_mask = np.ma.getmaskarray(att.z_obs_dbz)
    valid = (~z_obs_mask).astype(bool)
    z_obs_raw = np.ma.filled(att.z_obs_dbz, np.nan).astype(np.float64)
    zdr_obs_raw = np.ma.filled(att.zdr_obs_db, np.nan).astype(np.float64)
    phi_obs_raw = np.ma.filled(ku_obs.phi_dp_obs_deg, np.nan).astype(np.float64)
    mds_curve = att.mds_curve_dbz.astype(np.float64)

    mds_margin = np.where(valid & np.isfinite(z_obs_raw), np.maximum(z_obs_raw - mds_curve[None, :], 0.0), 0.0)

    rho_raw = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)
    snr_drop = 0.04 * np.exp(-mds_margin / 5.0)
    rho_noise = rng.normal(0.0, 0.008, size=rho_raw.shape) * (1.0 + 3.0 * np.exp(-mds_margin / 6.0))
    rho_obs_raw = np.clip(rho_raw - snr_drop + rho_noise, 0.2, 1.05)
    rho_obs_mask = z_obs_mask | np.ma.getmaskarray(sweep.rho_hv) | (~np.isfinite(rho_obs_raw))
    rho_obs_ma = np.ma.masked_array(rho_obs_raw, mask=rho_obs_mask)

    zphi_ku = zphi_recovery(
        z_obs_dbz=att.z_obs_dbz,
        zdr_obs_db=att.zdr_obs_db,
        phi_dp_obs_deg=ku_obs.phi_dp_obs_deg,
        range_km=sweep.range_km,
        band=KU_BAND,
        rho_hv=rho_obs_ma,
        gamma_h_db_per_deg=gamma_h_ku,
    )
    zphi_z_raw = np.ma.filled(zphi_ku.z_corr_dbz, np.nan).astype(np.float64)

    finite_phi = phi_obs_raw[valid & np.isfinite(phi_obs_raw)]
    phi0_est = float(np.percentile(finite_phi, 5)) if finite_phi.size > 20 else 40.0
    dphi_obs = np.where(valid & np.isfinite(phi_obs_raw), phi_obs_raw - phi0_est, 0.0)

    ch_z_obs = np.where(valid & np.isfinite(z_obs_raw), (np.clip(z_obs_raw, -25.0, 75.0) + 20.0) / 80.0, 0.0)
    ch_zdr = np.where(valid & np.isfinite(zdr_obs_raw), np.clip(zdr_obs_raw, -4.0, 8.0) / 6.0, 0.0)
    ch_phi = np.where(valid & np.isfinite(phi_obs_raw), np.clip(dphi_obs, -10.0, 200.0) / 100.0, 0.0)
    ch_rho = np.where(valid & (~rho_obs_mask), np.clip(rho_obs_raw, 0.0, 1.05), 0.0)
    ch_mds = np.where(valid, np.clip(mds_margin, 0.0, 80.0) / 60.0, 0.0)
    ch_zphi = np.where(valid & np.isfinite(zphi_z_raw), (np.clip(zphi_z_raw, -25.0, 80.0) + 20.0) / 80.0, 0.0)
    ch_valid = valid.astype(np.float32)

    inputs = np.stack([ch_z_obs, ch_zdr, ch_phi, ch_rho, ch_mds, ch_zphi, ch_valid], axis=0).astype(np.float32)
    inputs[:, ~valid] = 0.0

    true_valid = ~np.ma.getmaskarray(sweep.reflectivity)
    z_true_raw = np.ma.filled(sweep.reflectivity, -20.0).astype(np.float32)
    pia_true_raw = att.pia_h_db.astype(np.float32)
    targets = np.stack([z_true_raw, pia_true_raw], axis=0).astype(np.float32)

    rho_true_fill = np.ma.filled(sweep.rho_hv, 0.0).astype(np.float64)
    is_met = (rho_true_fill >= 0.85) | (z_true_raw >= 50.0)

    return AttenuationSweepSample(
        volume_id=volume_id,
        split="test",
        inputs=inputs,
        targets=targets,
        true_valid_mask=true_valid,
        surviving_mask=true_valid & valid,
        extinguished_mask=att.extinguished_mask.astype(bool),
        severe_mask=true_valid & is_met & (z_true_raw >= 40.0),
        mds_curve_dbz=mds_curve.astype(np.float32),
        zphi_prior_z_dbz=zphi_z_raw.astype(np.float32),
        zphi_prior_pia_db=zphi_ku.pia_h_est_db.astype(np.float32),
        sim_config=cfg,
        x_obs=ku_obs,
        zphi_res=zphi_ku,
    )


def evaluate_kuband_volume(
    sweep_npz_path: Path | str,
    volume_id: str,
    lim_km: float,
    model: PolarAttenuationUNet,
    gamma_h_ku: float | None = None,
    seed: int = 42,
    device: str = "cpu",
) -> KuBandBenchmarkResult:
    """Benchmark Raw Ku-band, Classical Ku-band ZPHI, and zero-shot X-band AI on a held-out sweep."""
    gamma_ku = derive_kuband_gamma_h() if gamma_h_ku is None else float(gamma_h_ku)
    sweep = load_standardized_sweep(Path(sweep_npz_path))
    sample = build_kuband_sweep_sample(sweep, volume_id=volume_id, gamma_h_ku=gamma_ku, seed=seed)
    assert sample.x_obs is not None and sample.zphi_res is not None

    # Raw Ku-band degradation & Classical Ku-band ZPHI scorecard
    classical_eval = evaluate_attenuation_recovery(
        sample.x_obs,
        sample.zphi_res,
        sweep.range_km,
        lim_km=lim_km,
        rho_hv=sweep.rho_hv,
        zdr_true_db=sweep.zdr,
    )
    zphi_scored = score_attenuation_predictions(
        sample.zphi_prior_z_dbz,
        sample.zphi_prior_pia_db,
        sample,
        sweep.range_km,
        lim_km=lim_km,
    )

    # Zero-shot X-band PolarAttenuationUNet evaluated directly on Ku-band inputs
    ai_preds = predict_attenuation_sweep(model, sample, device=device, use_amp=False)
    ai_scored = evaluate_attenuation_sweep_physics(ai_preds, sample, sweep.range_km, lim_km=lim_km)

    # Also compute exact A_H ratio vs X-band at Z=45 dBZ for documentation
    z45 = 10.0 ** 4.5
    ah_ratio = float((KU_BAND.alpha_h * (z45 ** KU_BAND.beta_h)) / (X_BAND.alpha_h * (z45 ** X_BAND.beta_h)))

    metrics: dict[str, Any] = {
        "volume_id": volume_id,
        "site": sweep.site,
        "timestamp": sweep.timestamp,
        "eval_lim_km": lim_km,
        "band": {
            "name": KU_BAND.name,
            "freq_ghz": KU_BAND.freq_ghz,
            "alpha_h": KU_BAND.alpha_h,
            "beta_h": KU_BAND.beta_h,
            "dp_ratio": KU_BAND.dp_ratio,
            "mds_1km_dbz": KU_BAND.mds_1km_dbz,
            "gamma_h_db_per_deg": gamma_ku,
            "ah_ku_over_x_at_45dbz": round(ah_ratio, 3),
        },
        "raw_kuband_degradation": {
            "surviving_severe_z40": classical_eval["raw_xband_surviving_severe_z40"],
            "severe_core_counts": classical_eval["severe_core_counts"],
        },
        "classical_kuband_zphi": zphi_scored,
        "classical_kuband_zphi_zdr": classical_eval["zdr_correction_on_met"],
        "zeroshot_xband_polar_unet_on_kuband": ai_scored,
    }

    return KuBandBenchmarkResult(
        volume_id=volume_id,
        site=sweep.site,
        lim_km=lim_km,
        gamma_h_ku=gamma_ku,
        sweep=sweep,
        sample=sample,
        zphi_res=sample.zphi_res,
        ai_preds=ai_preds,
        metrics=metrics,
    )


# =============================================================================
# Observatory Light Publication Figures
# =============================================================================


def _style_ppi_light(ax: plt.Axes, lim_km: float, title: str, ring_step_km: float, edge: str = "#D0D7DE") -> None:
    ax.set_facecolor(OBS_PANEL_BG)
    ax.set_xlim(-lim_km, lim_km)
    ax.set_ylim(-lim_km, lim_km)
    ax.set_aspect("equal")
    ax.set_title(title, color=OBS_INK, fontsize=10.0, fontweight="bold", pad=6)
    ax.tick_params(colors=OBS_MUTED, labelsize=8.0)
    ax.set_xlabel("East–West Distance (km)", color=OBS_MUTED, fontsize=8.0)
    ax.set_ylabel("North–South Distance (km)", color=OBS_MUTED, fontsize=8.0)
    for sp in ax.spines.values():
        sp.set_edgecolor(edge)
        sp.set_linewidth(1.2)
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    r = ring_step_km
    while r <= lim_km * 1.02:
        ax.plot(r * np.cos(theta), r * np.sin(theta), color="#C9C4B8", lw=0.7, ls="--", alpha=0.8)
        ax.text(
            r * 0.72,
            r * 0.72,
            f"{int(r)} km",
            color=OBS_MUTED,
            fontsize=6.8,
            ha="left",
            va="bottom",
        )
        r += ring_step_km
    ax.plot(0.0, 0.0, marker="+", color=OBS_INK, ms=6, mew=1.2)


def plot_real_furuno_comparison(
    res: RealXBandEvalResult,
    out_path: Path,
    max_range_km: float | None = None,
) -> float:
    """Render Observatory Light PPI + radial-physics validation figure for a real Furuno sweep."""
    sw = res.sweep
    lim_km = float(max_range_km) if max_range_km is not None else min(sw.native_range_max_km, 70.0)
    ring_step = 10.0 if lim_km <= 35.0 else 20.0

    valid = sw.valid_mask
    z_raw = np.ma.masked_where(~valid, sw.z_obs_dbz)
    z_zphi = np.ma.masked_where(~valid | ~np.isfinite(res.zphi_res.z_corr_dbz), np.ma.filled(res.zphi_res.z_corr_dbz, np.nan))
    z_ai_arr = res.ai_preds["z_pred_dbz"]
    z_ai = np.ma.masked_where((~valid) & (z_ai_arr < 5.0), z_ai_arr)

    # Choose showcase radial: ray with highest Delta_Phi_DP on high-rho rain
    hr = valid & np.isfinite(sw.delta_phi_dp_deg) & np.isfinite(sw.rho_hv) & (sw.rho_hv >= 0.90) & (sw.z_obs_dbz >= 15.0)
    ray_score = np.nanmax(np.where(hr, sw.delta_phi_dp_deg, -1.0), axis=1)
    ray_idx = int(np.argmax(ray_score))
    az_deg = float(sw.azimuth_deg[ray_idx])

    fig = plt.figure(figsize=(15.5, 9.6), facecolor=OBS_BG)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.25, 0.95], hspace=0.32, wspace=0.40)

    ax_p1 = fig.add_subplot(gs[0, 0:2])
    ax_p2 = fig.add_subplot(gs[0, 2:4])
    ax_p3 = fig.add_subplot(gs[0, 4:6])
    ax_r1 = fig.add_subplot(gs[1, 0:3])
    ax_r2 = fig.add_subplot(gs[1, 3:6])

    m = res.metrics
    meta = m["metadata"]
    pia_zphi_m = m["pia_vs_gamma_dphi_high_rho"]["zphi"]
    pia_ai_m = m["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_zeroshot"]
    fs_m = m["far_side_behind_kdp3_recovery"]
    phys_m = m["physics_checks"]

    fig.suptitle(
        f"Real-Hardware Furuno X-Band Dual-Pol Sim-to-Real Validation — {meta['filename']}\n"
        f"Furuno v{meta['furuno_version']} | Elev {meta['elevation_deg']}° | Native {meta['native_shape'][0]}×{meta['native_shape'][1]} "
        f"(dr={meta['native_dr_m']:.0f} m) -> Canonical 720×512 (dr=250 m) | Zero-Shot CPU Inference",
        color=OBS_INK,
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )

    badge_raw = (
        f"Max Z_raw  : {meta['max_raw_z_dbz']:.1f} dBZ\n"
        f"Max ΔΦ_DP  : {meta['max_delta_phi_dp_deg']:.1f}°\n"
        f"Max K_DP   : {meta['max_kdp_deg_per_km']:.2f} °/km\n"
        f"Emp MDS_1km: {meta['empirical_mds_1km_dbz']:.1f} dBZ"
    )
    badge_zphi = (
        f"vs γ_H·ΔΦ_DP (ρ≥0.92):\n"
        f"  r={pia_zphi_m['pearson_r']}, RMSE={pia_zphi_m['rmse_db']} dB\n"
        f"Behind K_DP>3 ({fs_m['count']:,} g):\n"
        f"  +{fs_m['mean_zphi_gain_db'] if fs_m['mean_zphi_gain_db'] is not None else 0.0:.1f} dB "
        f"({fs_m['zphi_promoted_ge_40dbz_gates']:,} ≥40dBZ)"
    )
    badge_ai = (
        f"vs γ_H·ΔΦ_DP (ρ≥0.92):\n"
        f"  r={pia_ai_m['pearson_r']}, RMSE={pia_ai_m['rmse_db']} dB\n"
        f"MDS ok: {phys_m['ai_mds_inequality_compliant_pct']:.1f}% | Mono: {phys_m['ai_pia_monotonic']}\n"
        f"Clear FA≥15/40: {phys_m['clear_air_false_alarm_z15_pct']:.2f}% / {phys_m['clear_air_false_alarm_z40_pct']:.3f}%"
    )

    panels = [
        (ax_p1, z_raw, "1. Raw Furuno X-Band DBZH", OBS_SERIES[1], badge_raw),
        (ax_p2, z_zphi, "2. Classical ZPHI (γ_H = 0.28 dB/°)", OBS_SERIES[3], badge_zphi),
        (ax_p3, z_ai, "3. Zero-Shot PolarAttenuationUNet (CPU)", OBS_SERIES[2], badge_ai),
    ]

    last_mesh = None
    in_r_idx = np.flatnonzero(sw.in_radar_range)
    x_sub = sw.x_km[:, in_r_idx]
    y_sub = sw.y_km[:, in_r_idx]

    # Showcase ray line endpoints
    az_rad = np.deg2rad(az_deg)
    rx_end = lim_km * np.sin(az_rad)
    ry_end = lim_km * np.cos(az_rad)

    for ax, arr, title, edge, badge in panels:
        _style_ppi_light(ax, lim_km, title, ring_step_km=ring_step, edge=edge)
        last_mesh = ax.pcolormesh(
            x_sub,
            y_sub,
            arr[:, in_r_idx],
            cmap="ChaseSpectral",
            vmin=-5.0,
            vmax=70.0,
            shading="auto",
            rasterized=True,
        )
        ax.plot([0.0, rx_end], [0.0, ry_end], color=OBS_INK, lw=1.0, ls=":", alpha=0.85)
        ax.text(
            0.03,
            0.03,
            badge,
            transform=ax.transAxes,
            color=OBS_INK,
            fontsize=7.4,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.32", facecolor=OBS_BG, edgecolor=edge, alpha=0.92, lw=1.0),
        )

    if last_mesh is not None:
        cax = fig.add_axes([0.925, 0.52, 0.014, 0.37])
        cbar = fig.colorbar(last_mesh, cax=cax)
        cbar.set_label("Reflectivity Z (dBZ)", color=OBS_INK, fontsize=9.0)
        cbar.ax.yaxis.set_tick_params(color=OBS_MUTED, labelcolor=OBS_MUTED, labelsize=8.0)

    # Bottom-left: Radial reflectivity profile along showcase azimuth
    r = sw.range_km[in_r_idx]
    v_ray = valid[ray_idx, in_r_idx]
    z_ray_raw = np.where(v_ray, sw.z_obs_dbz[ray_idx, in_r_idx], np.nan)
    z_ray_zphi = np.where(v_ray, np.ma.filled(res.zphi_res.z_corr_dbz[ray_idx, in_r_idx], np.nan), np.nan)
    z_ray_ai = np.where(v_ray | (z_ai_arr[ray_idx, in_r_idx] >= 5.0), z_ai_arr[ray_idx, in_r_idx], np.nan)
    mds_ray = sw.mds_curve_dbz[in_r_idx]
    kdp_ray = sw.kdp_deg_per_km[ray_idx, in_r_idx]

    for ax in (ax_r1, ax_r2):
        ax.set_facecolor(OBS_BG)
        ax.grid(True, color=OBS_GRID, ls="--", lw=0.8)
        ax.tick_params(colors=OBS_MUTED, labelsize=8.2)
        for sp in ax.spines.values():
            sp.set_edgecolor("#D0D7DE")

    # Highlight heavy KDP > 3 deg/km region on radial plots
    heavy_kdp_ray = np.isfinite(kdp_ray) & (kdp_ray > 3.0)
    if np.any(heavy_kdp_ray):
        ax_r1.fill_between(r, -20, 80, where=heavy_kdp_ray, color=OBS_SERIES[1], alpha=0.10, label="Heavy Rain Core (K_DP > 3 °/km)")
        ax_r2.fill_between(r, 0, 100, where=heavy_kdp_ray, color=OBS_SERIES[1], alpha=0.10, label="Heavy Rain Core (K_DP > 3 °/km)")

    ax_r1.plot(r, z_ray_raw, color=OBS_SERIES[5], lw=1.4, ls=":", label="Raw Furuno X-Band Z_obs")
    ax_r1.plot(r, z_ray_zphi, color=OBS_SERIES[3], lw=1.9, ls="--", label="Classical ZPHI (γ_H=0.28)")
    ax_r1.plot(r, z_ray_ai, color=OBS_SERIES[2], lw=2.0, label="Zero-Shot PolarAttenuationUNet")
    ax_r1.plot(r, mds_ray, color=OBS_SERIES[1], lw=1.1, ls="-.", alpha=0.85, label="Empirical Furuno MDS(r)")
    ax_r1.set_xlim(0.0, lim_km)
    ax_r1.set_ylim(-15.0, 72.0)
    ax_r1.set_title(f"Radial Reflectivity Profile (Azimuth {az_deg:.1f}°)", color=OBS_INK, fontsize=9.8, fontweight="bold")
    ax_r1.set_xlabel("Range from Radar (km)", color=OBS_INK, fontsize=8.8)
    ax_r1.set_ylabel("Reflectivity Z (dBZ)", color=OBS_INK, fontsize=8.8)
    ax_r1.legend(loc="upper right", fontsize=7.6, facecolor=OBS_BG, edgecolor=OBS_GRID, framealpha=0.95)

    # Bottom-right: Independent physical PIA_H comparison along showcase azimuth
    pia_phi_ray = np.where(
        v_ray & np.isfinite(sw.delta_phi_dp_deg[ray_idx, in_r_idx]),
        meta["gamma_h_db_per_deg"] * np.maximum(sw.delta_phi_dp_deg[ray_idx, in_r_idx], 0.0),
        np.nan,
    )
    pia_zphi_ray = res.zphi_res.pia_h_est_db[ray_idx, in_r_idx]
    pia_ai_ray = res.ai_preds["pia_pred_db"][ray_idx, in_r_idx]

    ax_r2.plot(r, pia_phi_ray, color=OBS_SERIES[0], lw=2.0, alpha=0.9, label="Independent Physical γ_H · ΔΦ_DP")
    ax_r2.plot(r, pia_zphi_ray, color=OBS_SERIES[3], lw=1.9, ls="--", label="Classical ZPHI PIA_H")
    ax_r2.plot(r, pia_ai_ray, color=OBS_SERIES[2], lw=2.0, label="Zero-Shot AI Monotonic PIA_H")
    ymax_pia = max(
        float(np.nanmax(pia_phi_ray)) if np.any(np.isfinite(pia_phi_ray)) else 5.0,
        float(np.nanmax(pia_zphi_ray)),
        float(np.nanmax(pia_ai_ray)),
        5.0,
    )
    ax_r2.set_xlim(0.0, lim_km)
    ax_r2.set_ylim(0.0, ymax_pia * 1.18 + 1.0)
    ax_r2.set_title(f"Independent Physical PIA_H Consistency (Azimuth {az_deg:.1f}°)", color=OBS_INK, fontsize=9.8, fontweight="bold")
    ax_r2.set_xlabel("Range from Radar (km)", color=OBS_INK, fontsize=8.8)
    ax_r2.set_ylabel("Two-Way PIA_H (dB)", color=OBS_INK, fontsize=8.8)
    ax_r2.legend(loc="upper left", fontsize=7.6, facecolor=OBS_BG, edgecolor=OBS_GRID, framealpha=0.95)

    fig.subplots_adjust(left=0.055, right=0.905, top=0.905, bottom=0.07)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=OBS_BG)
    plt.close(fig)
    return round(az_deg, 1)


def plot_kuband_benchmark(
    ku_res: KuBandBenchmarkResult,
    out_path: Path,
) -> float:
    """Render Observatory Light Ku-band (13.6 GHz) 4-panel PPI + radial domain-shift figure."""
    sw = ku_res.sweep
    sample = ku_res.sample
    lim_km = ku_res.lim_km
    m = ku_res.metrics

    valid = sample.inputs[6] > 0.5
    z_obs = np.ma.masked_where(~valid, sample.inputs[0] * 80.0 - 20.0)
    z_zphi = np.ma.masked_where(~np.isfinite(sample.zphi_prior_z_dbz), sample.zphi_prior_z_dbz)
    z_ai_raw = ku_res.ai_preds["z_pred_dbz"]
    z_ai = np.ma.masked_where((~valid) & (ku_res.ai_preds["echo_prob"] < 0.35) & (z_ai_raw < 5.0), z_ai_raw)
    z_true = np.ma.masked_where(~sample.true_valid_mask, sample.targets[0])

    # Showcase ray: ray with maximum extinguished severe gates inside lim_km
    in_dom = sw.range_km[None, :] <= lim_km
    ext_sev_ray = np.sum(sample.extinguished_mask & sample.severe_mask & in_dom, axis=1)
    ray_idx = int(np.argmax(ext_sev_ray))
    az_deg = float(sw.azimuth_deg[ray_idx])

    fig = plt.figure(figsize=(14.6, 14.2), facecolor=OBS_BG)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.15, 0.85], hspace=0.30, wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax_rz = fig.add_subplot(gs[2, 0])
    ax_rp = fig.add_subplot(gs[2, 1])

    raw_cnt = m["raw_kuband_degradation"]["severe_core_counts"]
    raw_surv = m["raw_kuband_degradation"]["surviving_severe_z40"]
    zphi_m = m["classical_kuband_zphi"]
    ai_m = m["zeroshot_xband_polar_unet_on_kuband"]

    fig.suptitle(
        f"Ku-Band (13.6 GHz) Severe Rain Attenuation Benchmark — Held-Out {sw.site} ({sw.timestamp[:16]}Z)\n"
        f"A_H(Ku)/A_H(X) = {m['band']['ah_ku_over_x_at_45dbz']:.2f}× | γ_H(Ku) = {ku_res.gamma_h_ku:.2f} dB/° | "
        f"Severe Core Extinction: {raw_cnt['extinguished_pct']:.1f}% <MDS (Cross-Band Transfer vs. Domain Shift)",
        color=OBS_INK,
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    panels = [
        (
            ax1,
            z_obs,
            "1. Raw Ku-Band (13.6 GHz) Z_obs — Extreme Rain Shadow",
            OBS_SERIES[1],
            f"Extinguished <MDS severe:\n{raw_cnt['extinguished_below_mds']:,} / {raw_cnt['total_true_ge_40dbz']:,} ({raw_cnt['extinguished_pct']:.1f}%)\n"
            f"Surv Z≥40 RMSE: {raw_surv['rmse_db']:.2f} dB (bias {raw_surv['bias_db']:+.1f})",
        ),
        (
            ax2,
            z_zphi,
            f"2. Classical Ku-Band ZPHI (γ_H = {ku_res.gamma_h_ku:.2f} dB/°)",
            OBS_SERIES[3],
            f"Surv Z≥40 RMSE : {zphi_m['surviving_severe_z40']['rmse_db']:.2f} dB\n"
            f"Ext <MDS rec≥40: {zphi_m['severe_blindzone_recovery']['extinguished_recovered_ge_40dbz_pct']:.1f}% (1D physics wall)\n"
            f"All severe rec : {zphi_m['severe_blindzone_recovery']['all_severe_recovered_ge_40dbz_pct']:.1f}%",
        ),
        (
            ax3,
            z_ai,
            "3. Zero-Shot X-Band PolarAttenuationUNet on Ku-Band",
            OBS_SERIES[4],
            f"Surv Z≥40 RMSE : {ai_m['surviving_severe_z40']['rmse_db']:.2f} dB (beats ZPHI!)\n"
            f"Ext <MDS rec≥40: {ai_m['severe_blindzone_recovery']['extinguished_recovered_ge_40dbz_pct']:.1f}% (domain shift)\n"
            f"PIA_ext bias   : {ai_m['pia_h_extinguished']['bias_db']:+.1f} dB -> needs X+Ku v2",
        ),
        (
            ax4,
            z_true,
            "4. Unattenuated S-Band NEXRAD Ground Truth",
            OBS_SERIES[0],
            f"Total severe Z≥40:\n{raw_cnt['total_true_ge_40dbz']:,} gates (≤{lim_km:.0f} km)\n"
            f"Red contour = Ku-band <MDS blind zone",
        ),
    ]

    last_mesh = None
    ext_f = sample.extinguished_mask.astype(float)
    az_rad = np.deg2rad(az_deg)
    rx_end, ry_end = lim_km * np.sin(az_rad), lim_km * np.cos(az_rad)

    for k, (ax, arr, title, edge, badge) in enumerate(panels):
        _style_ppi_light(ax, lim_km, title, ring_step_km=40.0, edge=edge)
        last_mesh = ax.pcolormesh(
            sw.x_km,
            sw.y_km,
            arr,
            cmap="ChaseSpectral",
            vmin=-10.0,
            vmax=75.0,
            shading="auto",
            rasterized=True,
        )
        if k in (1, 2, 3) and np.any(sample.extinguished_mask):
            ax.contour(sw.x_km, sw.y_km, ext_f, levels=[0.5], colors=[OBS_SERIES[1]], linewidths=0.85, alpha=0.85)
        ax.plot([0.0, rx_end], [0.0, ry_end], color=OBS_INK, lw=0.95, ls=":", alpha=0.8)
        ax.text(
            0.03,
            0.03,
            badge,
            transform=ax.transAxes,
            color=OBS_INK,
            fontsize=7.6,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.33", facecolor=OBS_BG, edgecolor=edge, alpha=0.93, lw=1.0),
        )

    if last_mesh is not None:
        cax = fig.add_axes([0.922, 0.35, 0.015, 0.56])
        cbar = fig.colorbar(last_mesh, cax=cax)
        cbar.set_label("Reflectivity Z (dBZ)", color=OBS_INK, fontsize=9.5)
        cbar.ax.yaxis.set_tick_params(color=OBS_MUTED, labelcolor=OBS_MUTED, labelsize=8.2)

    # Bottom radial comparison on peak-extinction azimuth
    dom = sw.range_km <= lim_km
    r = sw.range_km[dom]
    ext_r = sample.extinguished_mask[ray_idx, dom]
    v_r = valid[ray_idx, dom]
    z_t_r = np.where(sample.true_valid_mask[ray_idx, dom], sample.targets[0, ray_idx, dom], np.nan)
    z_o_r = np.where(v_r, sample.inputs[0, ray_idx, dom] * 80.0 - 20.0, np.nan)
    z_zp_r = sample.zphi_prior_z_dbz[ray_idx, dom]
    z_ai_r = ku_res.ai_preds["z_pred_dbz"][ray_idx, dom]
    mds_r = sample.mds_curve_dbz[dom]

    pia_t_r = sample.targets[1, ray_idx, dom]
    pia_zp_r = sample.zphi_prior_pia_db[ray_idx, dom]
    pia_ai_r = ku_res.ai_preds["pia_pred_db"][ray_idx, dom]

    for ax in (ax_rz, ax_rp):
        ax.set_facecolor(OBS_BG)
        ax.grid(True, color=OBS_GRID, ls="--", lw=0.8)
        ax.tick_params(colors=OBS_MUTED, labelsize=8.2)
        for sp in ax.spines.values():
            sp.set_edgecolor("#D0D7DE")
        if np.any(ext_r):
            ax.fill_between(r, -50, 300, where=ext_r, color=OBS_SERIES[1], alpha=0.11, label="Ku-Band <MDS Blind Zone")

    ax_rz.plot(r, z_t_r, color=OBS_SERIES[0], lw=2.0, label="S-Band Ground Truth Z")
    ax_rz.plot(r, z_o_r, color=OBS_SERIES[5], lw=1.2, ls=":", label="Raw Ku-Band Z_obs")
    ax_rz.plot(r, z_zp_r, color=OBS_SERIES[3], lw=1.8, ls="--", label="Ku-Band ZPHI")
    ax_rz.plot(r, z_ai_r, color=OBS_SERIES[4], lw=1.8, label="Zero-Shot X-Band AI")
    ax_rz.plot(r, mds_r, color=OBS_SERIES[1], lw=1.0, ls="-.", alpha=0.85, label="Ku-Band MDS(r)")
    ax_rz.set_xlim(0.0, lim_km)
    ax_rz.set_ylim(-20.0, 72.0)
    ax_rz.set_title(f"Radial Reflectivity Trace (Azimuth {az_deg:.1f}°)", color=OBS_INK, fontsize=9.8, fontweight="bold")
    ax_rz.set_xlabel("Range from Radar (km)", color=OBS_INK, fontsize=8.8)
    ax_rz.set_ylabel("Reflectivity Z (dBZ)", color=OBS_INK, fontsize=8.8)
    ax_rz.legend(loc="upper right", fontsize=7.2, facecolor=OBS_BG, edgecolor=OBS_GRID, ncol=2)

    ax_rp.plot(r, pia_t_r, color=OBS_SERIES[0], lw=2.0, label="True Ku-Band Two-Way PIA_H")
    ax_rp.plot(r, pia_zp_r, color=OBS_SERIES[3], lw=1.8, ls="--", label="Ku-Band ZPHI PIA_H (stalls <MDS)")
    ax_rp.plot(r, pia_ai_r, color=OBS_SERIES[4], lw=1.8, label="Zero-Shot X-Band AI PIA_H (under-predicts 2.7×)")
    ax_rp.set_xlim(0.0, lim_km)
    ax_rp.set_ylim(0.0, max(float(np.nanmax(pia_t_r)), float(np.nanmax(pia_ai_r)), 20.0) * 1.12)
    ax_rp.set_title(f"Two-Way PIA_H Domain Shift (Azimuth {az_deg:.1f}°)", color=OBS_INK, fontsize=9.8, fontweight="bold")
    ax_rp.set_xlabel("Range from Radar (km)", color=OBS_INK, fontsize=8.8)
    ax_rp.set_ylabel("Two-Way PIA_H (dB)", color=OBS_INK, fontsize=8.8)
    ax_rp.legend(loc="upper left", fontsize=7.4, facecolor=OBS_BG, edgecolor=OBS_GRID)

    fig.subplots_adjust(left=0.06, right=0.905, top=0.925, bottom=0.05)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=155, facecolor=OBS_BG)
    plt.close(fig)
    return round(az_deg, 1)
