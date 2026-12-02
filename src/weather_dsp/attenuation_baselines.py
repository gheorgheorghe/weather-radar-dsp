"""Classical X-band rain attenuation recovery baselines:
1. Forward simulation of realistic noisy X-band differential phase (Phi_DP,X)
   coupled with `physics.simulate_band_attenuation`.
2. Hitschfeld-Bordan (1954) forward-marching attenuation correction (demonstrates
   classic numerical instability under calibration/DSD/hail perturbations).
3. ZPHI (Testud et al. 2000) Phi_DP-constrained attenuation recovery + Z_DR
   differential attenuation correction.
4. Quantitative benchmarking on surviving vs. extinguished (below-MDS) gates.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import median_filter

from weather_dsp.physics import (
    AttenuatedObservation,
    BandAttenuationParams,
    X_BAND,
    simulate_band_attenuation,
)

# Exact exponential attenuation constant: 10^(-0.2 * int A ds) = exp(-Q_ATT * int A ds)
Q_ATT = 0.2 * np.log(10.0)  # ~0.4605170185988092


@dataclass
class XBandDualPolObservation:
    """Attenuated X-band observation paired with realistic noisy Phi_DP."""

    att_obs: AttenuatedObservation
    phi_dp_true_deg: np.ndarray        # noiseless two-way propagation Phi_DP (deg)
    phi_dp_obs_deg: np.ma.MaskedArray  # noisy observed Phi_DP (masked below MDS)
    kdp_true_deg_per_km: np.ndarray    # true specific differential phase K_DP,X (deg/km)
    gamma_h_true_db_per_deg: float     # nominal A_H / K_DP ratio (dB/deg)
    z_cal_bias_db: float               # simulated radar calibration bias (dB)


@dataclass
class AttenuationRecoveryResult:
    """Recovered reflectivity, Z_DR, specific attenuation, and diagnostic flags."""

    method: str
    z_corr_dbz: np.ma.MaskedArray
    zdr_corr_db: np.ma.MaskedArray
    a_h_est_db_per_km: np.ndarray
    pia_h_est_db: np.ndarray
    pia_dp_est_db: np.ndarray
    unstable_mask: np.ndarray          # True where algorithm diverged / hit singularity
    n_unstable_rays: int
    phi_dp_filtered_deg: np.ndarray | None = None


def simulate_xband_with_noisy_phidp(
    z_true_dbz: np.ma.MaskedArray,
    zdr_true_db: np.ma.MaskedArray,
    range_km: np.ndarray,
    rho_hv: np.ma.MaskedArray | None = None,
    band: BandAttenuationParams = X_BAND,
    gamma_h_db_per_deg: float = 0.28,
    phi0_deg: float = 40.0,
    z_noise_std_db: float = 0.5,
    zdr_noise_std_db: float = 0.2,
    phi_noise_std_deg: float = 2.0,
    z_cal_bias_db: float = 0.8,
    add_delta_hv: bool = True,
    dsd_gamma_rel_std: float = 0.08,
    seed: int = 42,
) -> XBandDualPolObservation:
    """
    Simulate realistic X-band observations (Z_obs, Z_DR_obs, Phi_DP_obs) from S-band truth.

    Physics modeled:
    - Two-way rain attenuation PIA_H and range-dependent MDS via `simulate_band_attenuation`.
    - Specific differential phase K_DP,X(r) = A_H(r) / gamma_true(r), with optional
      per-ray DSD variability in gamma_true around `gamma_h_db_per_deg`.
    - Two-way propagation phase Phi_DP,true(r) = phi0 + 2 * integral_0^r K_DP,X(s) ds.
    - Optional Mie backscatter differential phase bump delta_hv (2-5 deg in Z > 45 dBZ).
    - SNR-dependent Phi_DP phase noise (increases as Z_obs approaches MDS) and
      masking wherever Z_obs falls below MDS.
    - Optional radar reflectivity calibration bias `z_cal_bias_db` (classic ~0.5-1.0 dB
      engineering tolerance that triggers Hitschfeld-Bordan instability while leaving
      ZPHI invariant).
    """
    rng = np.random.default_rng(seed)
    dr_km = float(np.median(np.diff(range_km)))

    att_obs = simulate_band_attenuation(
        z_true_dbz=z_true_dbz,
        zdr_true_db=zdr_true_db,
        range_km=range_km,
        band=band,
        rho_hv=rho_hv,
        rng=rng,
        noise_std_db=z_noise_std_db,
    )

    n_rays, n_gates = att_obs.a_h_db_per_km.shape

    # Mild ray-to-ray DSD variation in A_H / K_DP around gamma_h_db_per_deg
    if dsd_gamma_rel_std > 0.0:
        gamma_ray = gamma_h_db_per_deg * np.clip(
            1.0 + rng.normal(0.0, dsd_gamma_rel_std, size=(n_rays, 1)), 0.75, 1.30
        )
    else:
        gamma_ray = np.full((n_rays, 1), gamma_h_db_per_deg, dtype=np.float64)

    kdp_true = att_obs.a_h_db_per_km / gamma_ray
    phi_dp_true = phi0_deg + 2.0 * np.cumsum(kdp_true, axis=1) * dr_km

    # Add optional Mie backscatter differential phase delta_hv in heavy rain/hail
    z_true_fill = np.ma.filled(z_true_dbz, -999.0).astype(np.float64)
    delta_hv = np.zeros_like(phi_dp_true)
    if add_delta_hv:
        # Smooth ramp: 0 deg at 42 dBZ -> ~4.5 deg at 60+ dBZ
        heavy = np.clip((z_true_fill - 42.0) / 18.0, 0.0, 1.0)
        delta_hv = 4.5 * (heavy ** 1.5)

    # Apply calibration bias to observed Z (simulates realistic +/- 1 dB radar cal uncertainty)
    z_obs_mask = np.ma.getmaskarray(att_obs.z_obs_dbz)
    z_obs_raw = np.ma.filled(att_obs.z_obs_dbz, np.nan).astype(np.float64) + z_cal_bias_db
    z_obs_biased = np.ma.masked_array(z_obs_raw, mask=z_obs_mask)

    zdr_obs_mask = np.ma.getmaskarray(att_obs.zdr_obs_db)
    zdr_obs_raw = np.ma.filled(att_obs.zdr_obs_db, np.nan).astype(np.float64)
    if zdr_noise_std_db > 0.0:
        zdr_obs_raw = zdr_obs_raw + rng.normal(0.0, zdr_noise_std_db, size=zdr_obs_raw.shape)
    zdr_obs_noisy = np.ma.masked_array(zdr_obs_raw, mask=zdr_obs_mask)

    # SNR-dependent Phi_DP noise: nominal sigma at SNR >= 15 dB, rising near MDS floor
    snr_margin_db = np.maximum(z_obs_raw - att_obs.mds_curve_dbz[None, :], 0.0)
    snr_scale = 1.0 + 2.5 * np.exp(-snr_margin_db / 6.0)
    if phi_noise_std_deg > 0.0:
        phi_noise = rng.normal(0.0, phi_noise_std_deg, size=phi_dp_true.shape) * snr_scale
    else:
        phi_noise = np.zeros_like(phi_dp_true)

    phi_obs_raw = phi_dp_true + delta_hv + phi_noise
    phi_obs = np.ma.masked_array(phi_obs_raw, mask=z_obs_mask)

    att_obs_updated = AttenuatedObservation(
        band=att_obs.band,
        z_true_dbz=att_obs.z_true_dbz,
        z_obs_dbz=z_obs_biased,
        zdr_obs_db=zdr_obs_noisy,
        a_h_db_per_km=att_obs.a_h_db_per_km,
        pia_h_db=att_obs.pia_h_db,
        pia_dp_db=att_obs.pia_dp_db,
        mds_curve_dbz=att_obs.mds_curve_dbz,
        extinguished_mask=att_obs.extinguished_mask,
    )

    return XBandDualPolObservation(
        att_obs=att_obs_updated,
        phi_dp_true_deg=phi_dp_true,
        phi_dp_obs_deg=phi_obs,
        kdp_true_deg_per_km=kdp_true,
        gamma_h_true_db_per_deg=gamma_h_db_per_deg,
        z_cal_bias_db=z_cal_bias_db,
    )


def hitschfeld_bordan_recovery(
    z_obs_dbz: np.ma.MaskedArray,
    zdr_obs_db: np.ma.MaskedArray,
    range_km: np.ndarray,
    band: BandAttenuationParams = X_BAND,
    rho_hv: np.ma.MaskedArray | None = None,
    min_rho_hv_rain: float = 0.85,
    max_pia_cap_db: float = 60.0,
    min_denom: float = 1e-3,
    cap_z_input_dbz: float | None = None,
) -> AttenuationRecoveryResult:
    """
    Classical Hitschfeld-Bordan (1954) forward-marching attenuation correction.

    Analytical solution for A_H = alpha * Z^beta:
        I_HB(r)   = q * beta * alpha * integral_0^r Z_m(s)^beta ds
        PIA_HB(r) = -(10 / beta) * log10(1 - I_HB(r))
        A_H(r)    = alpha * Z_m(r)^beta / (1 - I_HB(r))

    Famously unstable: any small positive calibration bias, DSD mismatch, or
    hail-inflated Z drives `1 - I_HB(r) <= 0` (pole singularity / exponential blowup).
    Gates where `1 - I_HB(r) <= min_denom` are flagged in `unstable_mask` and
    clamped to `max_pia_cap_db` so downstream plotting and RMSE diagnostics remain finite.
    """
    dr_km = float(np.median(np.diff(range_km)))
    z_mask = np.ma.getmaskarray(z_obs_dbz)
    z_valid = ~z_mask
    z_fill = np.ma.filled(z_obs_dbz, -999.0).astype(np.float64)

    if rho_hv is not None:
        rho_fill = np.ma.filled(rho_hv, 0.0).astype(np.float64)
        is_met = (rho_fill >= min_rho_hv_rain) | (z_fill >= 50.0)
    else:
        is_met = np.ones_like(z_valid, dtype=bool)

    z_for_int = z_fill if cap_z_input_dbz is None else np.minimum(z_fill, cap_z_input_dbz)
    z_lin = np.where(z_valid & is_met & (z_fill > 5.0), 10.0 ** (np.clip(z_for_int, -30.0, 80.0) / 10.0), 0.0)
    z_beta = np.power(z_lin, band.beta_h)

    # Integral I_HB(r) = q * beta * alpha * cumsum(Z_m^beta * dr)
    i_hb = Q_ATT * band.beta_h * band.alpha_h * np.cumsum(z_beta, axis=1) * dr_km
    denom = 1.0 - i_hb

    unstable_mask = (denom <= min_denom) & z_valid
    n_unstable_rays = int(np.sum(np.any(denom <= min_denom, axis=1)))

    denom_safe = np.maximum(denom, min_denom)
    pia_h = -(10.0 / band.beta_h) * np.log10(denom_safe)
    pia_h = np.clip(pia_h, 0.0, max_pia_cap_db)
    a_h = np.minimum(band.alpha_h * z_beta / denom_safe, 25.0)
    pia_dp = band.dp_ratio * pia_h

    z_corr = np.ma.masked_array(z_fill + pia_h, mask=z_mask)
    zdr_mask = np.ma.getmaskarray(zdr_obs_db)
    zdr_fill = np.ma.filled(zdr_obs_db, np.nan).astype(np.float64)
    zdr_corr = np.ma.masked_array(zdr_fill + pia_dp, mask=zdr_mask)

    return AttenuationRecoveryResult(
        method="hitschfeld_bordan",
        z_corr_dbz=z_corr,
        zdr_corr_db=zdr_corr,
        a_h_est_db_per_km=a_h,
        pia_h_est_db=pia_h,
        pia_dp_est_db=pia_dp,
        unstable_mask=unstable_mask,
        n_unstable_rays=n_unstable_rays,
    )


def _pav_nondecreasing(y: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators (isotonic regression) for non-decreasing 1D sequence."""
    n = len(y)
    if n <= 1:
        return y.copy()
    # Stack of blocks: (sum_val, count)
    sums = np.empty(n, dtype=np.float64)
    counts = np.empty(n, dtype=np.int64)
    top = 0
    for val in y:
        sums[top] = val
        counts[top] = 1
        top += 1
        while top >= 2 and (sums[top - 2] / counts[top - 2]) > (sums[top - 1] / counts[top - 1]):
            sums[top - 2] += sums[top - 1]
            counts[top - 2] += counts[top - 1]
            top -= 1
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for k in range(top):
        c = counts[k]
        out[pos : pos + c] = sums[k] / c
        pos += c
    return out


def _filter_phidp_radial(
    phi_ray: np.ndarray,
    rain_mask: np.ndarray,
    median_win: int = 9,
) -> tuple[np.ndarray, float, int, int]:
    """
    Denoise 1D Phi_DP along rain gates of a single radial via median filtering +
    isotonic (monotonically non-decreasing) projection.

    Returns (phi_filtered_full, delta_phi_deg, idx_first, idx_last).
    """
    n_gates = len(phi_ray)
    phi_filt = np.full(n_gates, np.nan, dtype=np.float64)
    idx = np.flatnonzero(rain_mask & np.isfinite(phi_ray))
    if idx.size < 4:
        return phi_filt, 0.0, -1, -1

    vals = phi_ray[idx]
    win = min(median_win, idx.size if idx.size % 2 == 1 else max(1, idx.size - 1))
    if win >= 3:
        vals_med = median_filter(vals, size=win, mode="nearest")
    else:
        vals_med = vals.copy()

    vals_mono = _pav_nondecreasing(vals_med)
    phi_filt[idx] = vals_mono

    # Because vals_mono is already median-filtered and isotonic, endpoint values
    # preserve the full rain-path span without clipping boundary gates.
    phi_start = float(vals_mono[0])
    phi_end = float(vals_mono[-1])
    delta_phi = max(0.0, phi_end - phi_start)
    return phi_filt, delta_phi, int(idx[0]), int(idx[-1])


def zphi_recovery(
    z_obs_dbz: np.ma.MaskedArray,
    zdr_obs_db: np.ma.MaskedArray,
    phi_dp_obs_deg: np.ma.MaskedArray,
    range_km: np.ndarray,
    band: BandAttenuationParams = X_BAND,
    rho_hv: np.ma.MaskedArray | None = None,
    gamma_h_db_per_deg: float = 0.28,
    min_rho_hv_rain: float = 0.85,
    min_delta_phi_deg: float = 1.5,
    median_win: int = 9,
    hail_z_cap_dbz: float = 55.0,
) -> AttenuationRecoveryResult:
    """
    Classical ZPHI attenuation recovery (Testud et al. 2000, JAOT).

    Uses the radial differential phase span Delta_Phi_DP across surviving rain gates
    as a boundary constraint to solve the attenuation integral unconditionally stably
    and independently of radar calibration constant alpha:

        PIA_tot   = gamma_H * Delta_Phi_DP
        I(r, r1)  = q * b * integral_r^r1 Z_m(s)^b ds
        C         = 10^(0.1 * b * PIA_tot) - 1
        A_H(r)    = Z_m(r)^b * C / (I(r0, r1) + C * I(r, r1))

    Limitations exposed by this baseline:
    - Gates extinguished below MDS have neither Z_m nor Phi_DP -> unrecoverable.
    - Noisy Phi_DP / Mie delta_hv near the extinction edge injects radial streaks.
    - Fixed gamma_H ignores spatial DSD variability; hail cores violate liquid A_H(Z).
    """
    dr_km = float(np.median(np.diff(range_km)))
    z_mask = np.ma.getmaskarray(z_obs_dbz)
    z_valid = ~z_mask
    z_fill = np.ma.filled(z_obs_dbz, -999.0).astype(np.float64)
    phi_mask = np.ma.getmaskarray(phi_dp_obs_deg)
    phi_fill = np.ma.filled(phi_dp_obs_deg, np.nan).astype(np.float64)

    n_rays, n_gates = z_fill.shape
    b = band.beta_h

    if rho_hv is not None:
        rho_fill = np.ma.filled(rho_hv, 0.0).astype(np.float64)
        is_met = (rho_fill >= min_rho_hv_rain) | (z_fill >= 45.0)
    else:
        is_met = np.ones_like(z_valid, dtype=bool)

    # Keep heavily attenuated surviving rain gates above MDS (Z_obs can drop below +5 dBZ
    # near extinction while still carrying valid Phi_DP).
    rain_mask = z_valid & (~phi_mask) & is_met & (z_fill > -15.0)

    a_h_est = np.zeros((n_rays, n_gates), dtype=np.float64)
    pia_h_est = np.zeros((n_rays, n_gates), dtype=np.float64)
    phi_filtered = np.full((n_rays, n_gates), np.nan, dtype=np.float64)

    for i in range(n_rays):
        rmask_i = rain_mask[i]
        phi_f, delta_phi, r0, r1 = _filter_phidp_radial(
            phi_fill[i], rmask_i, median_win=median_win
        )
        phi_filtered[i] = phi_f

        if r0 < 0 or delta_phi < min_delta_phi_deg:
            # Below phase-noise floor: tiny light-rain fallback using forward A_H = alpha*Z_m^b
            if np.any(rmask_i):
                z_cap = np.clip(z_fill[i, rmask_i], -30.0, hail_z_cap_dbz)
                a_light = band.alpha_h * np.power(10.0 ** (z_cap / 10.0), b)
                a_h_est[i, rmask_i] = np.minimum(a_light, 0.3)
                pia_h_est[i] = 2.0 * np.cumsum(a_h_est[i]) * dr_km
            continue

        pia_tot = gamma_h_db_per_deg * delta_phi
        seg_slice = slice(r0, r1 + 1)
        seg_mask = rmask_i[seg_slice]

        # Measured Z^b profile along [r0, r1] (hail-capped to limit hot-spot artifacts)
        z_seg = np.where(seg_mask, np.clip(z_fill[i, seg_slice], -30.0, hail_z_cap_dbz), -999.0)
        zb = np.where(seg_mask, np.power(10.0 ** (z_seg / 10.0), b), 0.0)

        # Mid-gate reverse cumulative integral I(r, r1) = q*b * int_r^r1 Z_m^b ds
        # Reverse cumsum minus half current gate gives second-order midpoint quadrature
        rev_cum = np.cumsum(zb[::-1])[::-1]
        i_r_to_r1 = Q_ATT * b * (rev_cum - 0.5 * zb) * dr_km
        i_tot = Q_ATT * b * float(np.sum(zb)) * dr_km

        if i_tot <= 1e-12:
            continue

        # Work in log-safe form when pia_tot is large to prevent float overflow in 10^(0.1*b*pia)
        # Divide numerator & denominator by 10^(0.1*b*pia_tot):
        #   A_H(r) = Z_m(r)^b * (1 - e_inv) / (e_inv * I_tot + (1 - e_inv) * I(r, r1))
        e_inv = 10.0 ** (-0.1 * b * pia_tot)
        one_minus_e = 1.0 - e_inv
        denom = e_inv * i_tot + one_minus_e * i_r_to_r1
        a_seg = np.where(seg_mask & (denom > 0.0), zb * one_minus_e / np.maximum(denom, 1e-30), 0.0)

        # Exact discrete conservation of total path attenuation: 2 * sum(A_H) * dr = PIA_tot
        seg_pia_raw = 2.0 * float(np.sum(a_seg)) * dr_km
        if seg_pia_raw > 1e-9:
            a_seg = a_seg * (pia_tot / seg_pia_raw)

        a_h_est[i, seg_slice] = a_seg
        pia_h_est[i] = 2.0 * np.cumsum(a_h_est[i]) * dr_km

    pia_dp_est = band.dp_ratio * pia_h_est
    z_corr = np.ma.masked_array(z_fill + pia_h_est, mask=z_mask)

    zdr_mask = np.ma.getmaskarray(zdr_obs_db)
    zdr_fill = np.ma.filled(zdr_obs_db, np.nan).astype(np.float64)
    zdr_corr = np.ma.masked_array(zdr_fill + pia_dp_est, mask=zdr_mask)

    return AttenuationRecoveryResult(
        method="zphi",
        z_corr_dbz=z_corr,
        zdr_corr_db=zdr_corr,
        a_h_est_db_per_km=a_h_est,
        pia_h_est_db=pia_h_est,
        pia_dp_est_db=pia_dp_est,
        unstable_mask=np.zeros_like(z_valid, dtype=bool),
        n_unstable_rays=0,
        phi_dp_filtered_deg=phi_filtered,
    )


def evaluate_attenuation_recovery(
    x_obs: XBandDualPolObservation,
    rec: AttenuationRecoveryResult,
    range_km: np.ndarray,
    lim_km: float,
    rho_hv: np.ma.MaskedArray | None = None,
    zdr_true_db: np.ma.MaskedArray | None = None,
    min_rho_hv_rain: float = 0.85,
) -> dict:
    """
    Quantify reflectivity, PIA_H, and Z_DR recovery against S-band ground truth within `lim_km`.

    Explicitly separates:
    - Surviving meteorological gates (where classical 1D radial methods operate)
    - Surviving severe-core gates (Z_true >= 40 dBZ and above MDS)
    - All severe-core gates including extinguished below-MDS gates (exposing the
      hard physics ceiling of 1D classical recovery that 2D AI+physics can attack)
    """
    att = x_obs.att_obs
    in_dom = range_km[None, :] <= lim_km
    z_true_valid = (~np.ma.getmaskarray(att.z_true_dbz)) & in_dom
    z_true = np.ma.filled(att.z_true_dbz, np.nan).astype(np.float64)
    z_obs = np.ma.filled(att.z_obs_dbz, np.nan).astype(np.float64)
    z_rec = np.ma.filled(rec.z_corr_dbz, np.nan).astype(np.float64)

    if rho_hv is not None:
        rho_fill = np.ma.filled(rho_hv, 0.0).astype(np.float64)
        is_met = (rho_fill >= min_rho_hv_rain) | (z_true >= 50.0)
    else:
        is_met = np.ones_like(z_true_valid, dtype=bool)

    surv_mask = z_true_valid & (~att.extinguished_mask) & (~np.ma.getmaskarray(rec.z_corr_dbz))
    met_surv = surv_mask & is_met & (z_true >= 15.0)
    sev_all = z_true_valid & is_met & (z_true >= 40.0)
    sev_surv = sev_all & (~att.extinguished_mask) & (~np.ma.getmaskarray(rec.z_corr_dbz))
    sev_ext = sev_all & att.extinguished_mask

    def _err_stats(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict:
        if not np.any(mask):
            return {"count": 0, "rmse_db": None, "mae_db": None, "bias_db": None, "p95_abs_err_db": None}
        err = pred[mask] - truth[mask]
        return {
            "count": int(np.sum(mask)),
            "rmse_db": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "mae_db": round(float(np.mean(np.abs(err))), 2),
            "bias_db": round(float(np.mean(err)), 2),
            "p95_abs_err_db": round(float(np.percentile(np.abs(err), 95)), 2),
        }

    # Severe-core recovery fraction: fraction of ALL true severe gates (Z>=40 dBZ)
    # recovered back to >= 40 dBZ (and within 5 dB of truth)
    n_sev_all = int(np.sum(sev_all))
    n_sev_surv = int(np.sum(sev_surv))
    n_sev_ext = int(np.sum(sev_ext))
    sev_detected_rec = int(np.sum(sev_surv & (z_rec >= 40.0)))
    sev_within_5db_rec = int(np.sum(sev_surv & (np.abs(z_rec - z_true) <= 5.0)))

    # PIA_H and PIA_DP estimation error (independent of radar Z calibration bias)
    pia_h_err = rec.pia_h_est_db[met_surv] - att.pia_h_db[met_surv] if np.any(met_surv) else np.array([0.0])
    pia_dp_err = rec.pia_dp_est_db[met_surv] - att.pia_dp_db[met_surv] if np.any(met_surv) else np.array([0.0])

    zdr_stats: dict[str, float | None] = {
        "pia_dp_rmse_db": round(float(np.sqrt(np.mean(pia_dp_err ** 2))), 3),
        "raw_zdr_rmse_db": None,
        "corr_zdr_rmse_db": None,
        "corr_zdr_bias_db": None,
    }
    if zdr_true_db is not None:
        zdr_valid = (
            met_surv
            & (~np.ma.getmaskarray(zdr_true_db))
            & (~np.ma.getmaskarray(att.zdr_obs_db))
            & (~np.ma.getmaskarray(rec.zdr_corr_db))
        )
        if np.any(zdr_valid):
            zdr_t = np.ma.filled(zdr_true_db, np.nan).astype(np.float64)[zdr_valid]
            zdr_o = np.ma.filled(att.zdr_obs_db, np.nan).astype(np.float64)[zdr_valid]
            zdr_c = np.ma.filled(rec.zdr_corr_db, np.nan).astype(np.float64)[zdr_valid]
            zdr_stats["raw_zdr_rmse_db"] = round(float(np.sqrt(np.mean((zdr_o - zdr_t) ** 2))), 3)
            zdr_stats["corr_zdr_rmse_db"] = round(float(np.sqrt(np.mean((zdr_c - zdr_t) ** 2))), 3)
            zdr_stats["corr_zdr_bias_db"] = round(float(np.mean(zdr_c - zdr_t)), 3)

    # Unstable gates count in domain
    n_unstable_gates = int(np.sum(rec.unstable_mask & in_dom))

    return {
        "method": rec.method,
        "surviving_weather_z15": _err_stats(z_rec, z_true, met_surv),
        "surviving_severe_z40": _err_stats(z_rec, z_true, sev_surv),
        "raw_xband_surviving_severe_z40": _err_stats(z_obs, z_true, sev_surv),
        "pia_h_est_on_met": {
            "rmse_db": round(float(np.sqrt(np.mean(pia_h_err ** 2))), 2),
            "bias_db": round(float(np.mean(pia_h_err)), 2),
        },
        "zdr_correction_on_met": zdr_stats,
        "severe_core_counts": {
            "total_true_ge_40dbz": n_sev_all,
            "surviving_above_mds": n_sev_surv,
            "extinguished_below_mds": n_sev_ext,
            "extinguished_pct": round(100.0 * n_sev_ext / max(n_sev_all, 1), 1),
            "recovered_ge_40dbz_of_surviving_pct": round(100.0 * sev_detected_rec / max(n_sev_surv, 1), 1),
            "recovered_ge_40dbz_of_all_pct": round(100.0 * sev_detected_rec / max(n_sev_all, 1), 1),
            "recovered_within_5db_of_surviving_pct": round(100.0 * sev_within_5db_rec / max(n_sev_surv, 1), 1),
            "recovered_within_5db_of_all_pct": round(100.0 * sev_within_5db_rec / max(n_sev_all, 1), 1),
        },
        "stability": {
            "unstable_rays": rec.n_unstable_rays,
            "unstable_gates_in_domain": n_unstable_gates,
        },
    }
