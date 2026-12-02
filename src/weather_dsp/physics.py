"""Forward physics models: S-band ground truth -> X/Ku-band rain attenuation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BandAttenuationParams:
    """Power-law specific attenuation parameters A_H = alpha * Z_lin^beta (dB/km)."""

    name: str
    freq_ghz: float
    alpha_h: float          # dB / km / (mm^6 m^-3)^beta_h
    beta_h: float
    dp_ratio: float         # A_DP / A_H (approx differential attenuation ratio)
    mds_1km_dbz: float      # Minimum detectable signal at 1 km (dBZ)


# Standard Bringi & Chandrasekar / Park et al. (2005) / Ryzhkov (2014) rain relations
X_BAND = BandAttenuationParams(
    name="X-band",
    freq_ghz=9.4,
    alpha_h=1.37e-4,
    beta_h=0.779,
    dp_ratio=0.145,
    mds_1km_dbz=-32.0,
)

KU_BAND = BandAttenuationParams(
    name="Ku-band",
    freq_ghz=13.6,
    alpha_h=3.45e-4,
    beta_h=0.785,
    dp_ratio=0.165,
    mds_1km_dbz=-30.0,
)


@dataclass
class AttenuatedObservation:
    band: BandAttenuationParams
    z_true_dbz: np.ma.MaskedArray
    z_obs_dbz: np.ma.MaskedArray
    zdr_obs_db: np.ma.MaskedArray
    a_h_db_per_km: np.ndarray      # one-way specific attenuation (dB/km)
    pia_h_db: np.ndarray           # two-way path-integrated attenuation (dB)
    pia_dp_db: np.ndarray          # two-way differential attenuation (dB)
    mds_curve_dbz: np.ndarray      # range-dependent MDS floor (dBZ)
    extinguished_mask: np.ndarray  # True where true weather fell below MDS


def simulate_band_attenuation(
    z_true_dbz: np.ma.MaskedArray,
    zdr_true_db: np.ma.MaskedArray,
    range_km: np.ndarray,
    band: BandAttenuationParams = X_BAND,
    rho_hv: np.ma.MaskedArray | None = None,
    min_rho_hv_rain: float = 0.85,
    max_z_for_att_dbz: float = 55.0,
    rng: np.random.Generator | None = None,
    noise_std_db: float = 0.0,
) -> AttenuatedObservation:
    """
    Forward-model two-way rain attenuation from unattenuated S-band reflectivity.

    Notes
    -----
    - When `rho_hv` is supplied, restricts liquid-water attenuation to meteorological
      gates (`rho_hv >= min_rho_hv_rain` or strong hail/convective core `Z >= 50 dBZ`),
      so wind farms and clear-air biological clutter do not create false rain shadows.
    - Caps Z used inside A_H(Z) at `max_z_for_att_dbz` (default 55 dBZ) so dry hail
      cores don't unrealistically blow up liquid-water attenuation.
    - Integrates two-way PIA along each radial: PIA(r) = 2 * integral_0^r A_H(s) ds.
    - Applies range-dependent minimum detectable signal: MDS(r) = MDS_1km + 20*log10(r_km).
    """
    dr_km = float(np.median(np.diff(range_km)))
    z_valid = ~np.ma.getmaskarray(z_true_dbz)
    z_fill = np.ma.filled(z_true_dbz, -999.0).astype(np.float64)

    if rho_hv is not None:
        rho_fill = np.ma.filled(rho_hv, 0.0).astype(np.float64)
        is_met = (rho_fill >= min_rho_hv_rain) | (z_fill >= 50.0)
    else:
        is_met = np.ones_like(z_valid, dtype=bool)

    # Liquid-rain specific attenuation A_H (dB/km)
    z_eff_dbz = np.clip(z_fill, -30.0, max_z_for_att_dbz)
    z_lin = np.where(z_valid & is_met & (z_fill > 5.0), 10.0 ** (z_eff_dbz / 10.0), 0.0)
    a_h = band.alpha_h * np.power(z_lin, band.beta_h)

    # Two-way Path-Integrated Attenuation (PIA) in dB
    pia_h = 2.0 * np.cumsum(a_h, axis=1) * dr_km
    pia_dp = band.dp_ratio * pia_h

    # Range-dependent minimum detectable signal (1/R^2 radar equation)
    r_safe = np.maximum(range_km, 0.5)
    mds_curve = band.mds_1km_dbz + 20.0 * np.log10(r_safe)

    z_obs_raw = z_fill - pia_h
    zdr_fill = np.ma.filled(zdr_true_db, np.nan).astype(np.float64)
    zdr_obs_raw = zdr_fill - pia_dp

    if noise_std_db > 0.0:
        gen = rng if rng is not None else np.random.default_rng(42)
        z_obs_raw = z_obs_raw + gen.normal(0.0, noise_std_db, size=z_obs_raw.shape)

    below_mds = z_obs_raw < mds_curve[None, :]
    extinguished = z_valid & below_mds

    obs_mask = (~z_valid) | below_mds
    z_obs = np.ma.masked_array(z_obs_raw, mask=obs_mask)
    zdr_mask = np.ma.getmaskarray(zdr_true_db) | obs_mask | np.isnan(zdr_obs_raw)
    zdr_obs = np.ma.masked_array(zdr_obs_raw, mask=zdr_mask)

    return AttenuatedObservation(
        band=band,
        z_true_dbz=z_true_dbz,
        z_obs_dbz=z_obs,
        zdr_obs_db=zdr_obs,
        a_h_db_per_km=a_h,
        pia_h_db=pia_h,
        pia_dp_db=pia_dp,
        mds_curve_dbz=mds_curve,
        extinguished_mask=extinguished,
    )
