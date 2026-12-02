"""Classical dual-pol fuzzy-logic wind-farm & non-meteorological clutter excision.

Modeled after operational NEXRAD Dual-Pol HCA (Park et al. 2009, WAF) and NCAR
Clutter Mitigation Decision / CMD (Hubbert et al. 2009, JAOT):
1. Polar local texture extraction (azimuth-wrapped):
   - SD(Z)       : local reflectivity texture (TDBZ analog, dB)
   - SD(Z_DR)    : local differential reflectivity texture (dB)
   - SD(Phi_DP)  : local circular standard deviation of differential phase (deg)
   - |v|, SD(v)  : near-zero tower clutter & erratic spinning-blade Doppler variance (m/s)
2. Trapezoidal fuzzy-logic membership aggregation -> clutter likelihood S in [0, 1].
3. Classical spatial Gaussian inpainting across storm-embedded excised holes while
   keeping clear-air wind-farm clusters cleanly blanked.
4. Quantitative KDDC benchmark contrasting 5 real Kansas wind-farm clusters against
   adjacent 71 dBZ supercell cores and low-rho_hv hail / tornado debris signatures (TDS).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from weather_dsp.nexrad import DualPolSweep


@dataclass
class DualPolTextures:
    """Polar-grid local dual-pol and Doppler texture features."""

    sd_z_db: np.ndarray
    sd_zdr_db: np.ndarray
    sd_phi_deg: np.ndarray
    abs_vel_ms: np.ndarray
    sd_vel_ms: np.ndarray


@dataclass(frozen=True)
class FuzzyClutterConfig:
    """Weights and threshold for classical dual-pol fuzzy-logic clutter classifier."""

    name: str = "fuzzy_cmd_dualpol"
    az_win: int = 3
    range_win: int = 5
    w_rho_hv: float = 1.0
    w_sd_z: float = 0.9
    w_sd_zdr: float = 0.8
    w_sd_phi: float = 0.8
    w_vel: float = 0.5
    score_threshold: float = 0.50
    min_z_dbz_to_eval: float = -10.0


@dataclass
class ClutterExcisionResult:
    """Outputs of classical clutter detection, excision, and spatial inpainting."""

    config: FuzzyClutterConfig
    textures: DualPolTextures
    clutter_score: np.ndarray              # [0, 1] fuzzy likelihood (NaN where Z masked)
    clutter_mask: np.ndarray               # True where classified as clutter
    inpainted_mask: np.ndarray             # True where excised gate was spatially inpainted
    z_excised_dbz: np.ma.MaskedArray       # Z with clutter gates masked out
    z_inpainted_dbz: np.ma.MaskedArray     # Z with storm-embedded holes inpainted


# Verified real Kansas wind-farm and supercell ROIs around KDDC (Dodge City, KS,
# 2016-05-24 23:28Z) in radar-centered Cartesian km (x=East, y=North).
KDDC_WIND_FARM_ROIS: dict[str, tuple[float, float, float, float]] = {
    "WF1_Cimarron_East_WNW": (-32.0, -22.0, 8.5, 16.0),
    "WF2_Cimarron_West_WNW": (-41.5, -32.0, 8.5, 20.5),
    "WF3_Ensign_WSW": (-36.0, -21.0, -19.0, -12.0),
    "WF4_Spearville_ENE": (15.5, 26.0, 4.5, 15.0),
    "WF5_Bucklin_SE_Embedded": (42.5, 49.0, -30.5, -25.0),
}

KDDC_STORM_ROIS: dict[str, tuple[float, float, float, float]] = {
    "Central_Tornadic_Supercell": (-22.0, 10.0, -16.0, 6.0),
    "Northern_71dBZ_Supercell": (-28.0, 12.0, 32.0, 95.0),
    "Southwestern_Supercell": (-85.0, -45.0, -85.0, -40.0),
}


def _pad_polar(arr: np.ndarray, pad_az: int, pad_rng: int) -> np.ndarray:
    """Pad polar (n_rays, n_gates) with circular azimuth wrap and nearest range."""
    p = np.pad(arr, ((pad_az, pad_az), (0, 0)), mode="wrap")
    if pad_rng > 0:
        p = np.pad(p, ((0, 0), (pad_rng, pad_rng)), mode="edge")
    return p


def _polar_local_std(arr: np.ndarray, az_win: int = 3, range_win: int = 5, min_count: int = 4) -> np.ndarray:
    """Compute local standard deviation on polar grid with circular azimuth wrap."""
    pad_az = az_win // 2
    pad_rng = range_win // 2
    area = float(az_win * range_win)

    valid = np.isfinite(arr).astype(np.float64)
    vals = np.where(np.isfinite(arr), arr, 0.0)

    v_pad = _pad_polar(valid, pad_az, pad_rng)
    x_pad = _pad_polar(vals, pad_az, pad_rng)
    x2_pad = _pad_polar(vals * vals, pad_az, pad_rng)

    cnt = uniform_filter(v_pad, size=(az_win, range_win), mode="nearest") * area
    s1 = uniform_filter(x_pad, size=(az_win, range_win), mode="nearest") * area
    s2 = uniform_filter(x2_pad, size=(az_win, range_win), mode="nearest") * area

    sl_az = slice(pad_az, pad_az + arr.shape[0])
    sl_rng = slice(pad_rng, pad_rng + arr.shape[1])
    cnt = cnt[sl_az, sl_rng]
    s1 = s1[sl_az, sl_rng]
    s2 = s2[sl_az, sl_rng]

    safe_cnt = np.maximum(cnt, 1.0)
    mean = s1 / safe_cnt
    var = np.maximum(s2 / safe_cnt - mean * mean, 0.0)
    out = np.sqrt(var)
    out[cnt < min_count] = np.nan
    return out


def _polar_circular_std_deg(
    phi_deg: np.ndarray, az_win: int = 3, range_win: int = 5, min_count: int = 4
) -> np.ndarray:
    """Compute circular standard deviation (deg) of Phi_DP on polar grid (handles 0/360 wrap)."""
    pad_az = az_win // 2
    pad_rng = range_win // 2
    area = float(az_win * range_win)

    valid = np.isfinite(phi_deg).astype(np.float64)
    rad = np.deg2rad(np.where(np.isfinite(phi_deg), phi_deg, 0.0))
    sin_p = np.where(valid > 0.5, np.sin(rad), 0.0)
    cos_p = np.where(valid > 0.5, np.cos(rad), 0.0)

    cnt = uniform_filter(_pad_polar(valid, pad_az, pad_rng), size=(az_win, range_win), mode="nearest") * area
    ms = uniform_filter(_pad_polar(sin_p, pad_az, pad_rng), size=(az_win, range_win), mode="nearest") * area
    mc = uniform_filter(_pad_polar(cos_p, pad_az, pad_rng), size=(az_win, range_win), mode="nearest") * area

    sl_az = slice(pad_az, pad_az + phi_deg.shape[0])
    sl_rng = slice(pad_rng, pad_rng + phi_deg.shape[1])
    cnt = cnt[sl_az, sl_rng]
    safe_cnt = np.maximum(cnt, 1.0)
    r_bar = np.clip(np.hypot(ms[sl_az, sl_rng] / safe_cnt, mc[sl_az, sl_rng] / safe_cnt), 1e-6, 1.0)
    sd_deg = np.rad2deg(np.sqrt(-2.0 * np.log(r_bar)))
    sd_deg[cnt < min_count] = np.nan
    return sd_deg


def extract_dualpol_textures(
    sweep: DualPolSweep, az_win: int = 3, range_win: int = 5
) -> DualPolTextures:
    """Compute local polar texture features used by classical dual-pol clutter filters."""
    z = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    zdr = np.ma.filled(sweep.zdr, np.nan).astype(np.float64)
    phi = np.ma.filled(sweep.phi_dp, np.nan).astype(np.float64)
    vel = np.ma.filled(sweep.velocity, np.nan).astype(np.float64)

    return DualPolTextures(
        sd_z_db=_polar_local_std(z, az_win=az_win, range_win=range_win),
        sd_zdr_db=_polar_local_std(zdr, az_win=az_win, range_win=range_win),
        sd_phi_deg=_polar_circular_std_deg(phi, az_win=az_win, range_win=range_win),
        abs_vel_ms=np.abs(vel),
        sd_vel_ms=_polar_local_std(vel, az_win=az_win, range_win=range_win),
    )


def _ramp_up(x: np.ndarray, x0: float, x1: float) -> np.ndarray:
    """Piecewise-linear membership rising from 0 at x0 to 1 at x1."""
    return np.clip((x - x0) / max(x1 - x0, 1e-9), 0.0, 1.0)


def _ramp_down(x: np.ndarray, x0: float, x1: float) -> np.ndarray:
    """Piecewise-linear membership falling from 1 at x0 to 0 at x1."""
    return np.clip((x1 - x) / max(x1 - x0, 1e-9), 0.0, 1.0)


def inpaint_clutter_polar(
    z_dbz: np.ma.MaskedArray,
    clutter_mask: np.ndarray,
    sigma_az: float = 2.0,
    sigma_range: float = 3.0,
    min_weather_support: float = 0.35,
    min_neighbor_z_dbz: float = 15.0,
) -> tuple[np.ma.MaskedArray, np.ndarray]:
    """
    Classical polar Gaussian-weighted spatial inpainting of excised clutter gates.

    - Excised gates surrounded predominantly by clear air (`support < min_weather_support`)
      remain masked/blanked (clean wind-farm removal).
    - Excised gates embedded inside precipitation (`support >= min_weather_support`) are
      filled by normalized Gaussian interpolation of surviving meteorological neighbors.
    """
    z_orig_mask = np.ma.getmaskarray(z_dbz)
    z_fill = np.ma.filled(z_dbz, np.nan).astype(np.float64)

    # Surviving valid meteorological gates (non-clutter)
    surv_valid = (~z_orig_mask) & (~clutter_mask) & np.isfinite(z_fill)
    surv_met = surv_valid & (z_fill >= min_neighbor_z_dbz)

    pad_az = int(np.ceil(3.0 * sigma_az))
    pad_rng = int(np.ceil(3.0 * sigma_range))

    w_pad = _pad_polar(surv_met.astype(np.float64), pad_az, pad_rng)
    wz_pad = _pad_polar(np.where(surv_met, z_fill, 0.0), pad_az, pad_rng)

    w_smooth = gaussian_filter(w_pad, sigma=(sigma_az, sigma_range), mode="nearest")
    wz_smooth = gaussian_filter(wz_pad, sigma=(sigma_az, sigma_range), mode="nearest")

    sl_az = slice(pad_az, pad_az + z_fill.shape[0])
    sl_rng = slice(pad_rng, pad_rng + z_fill.shape[1])
    support = w_smooth[sl_az, sl_rng]
    z_interp = wz_smooth[sl_az, sl_rng] / np.maximum(support, 1e-9)

    inpainted_mask = clutter_mask & (~z_orig_mask) & (support >= min_weather_support)

    z_out = z_fill.copy()
    z_out[inpainted_mask] = z_interp[inpainted_mask]
    out_mask = z_orig_mask | (clutter_mask & (~inpainted_mask))
    return np.ma.masked_array(z_out, mask=out_mask), inpainted_mask


def run_fuzzy_clutter_excision(
    sweep: DualPolSweep,
    config: FuzzyClutterConfig | None = None,
    textures: DualPolTextures | None = None,
) -> ClutterExcisionResult:
    """
    Run classical dual-pol fuzzy-logic clutter detection + spatial inpainting on a sweep.
    """
    cfg = config if config is not None else FuzzyClutterConfig()
    tex = textures if textures is not None else extract_dualpol_textures(
        sweep, az_win=cfg.az_win, range_win=cfg.range_win
    )

    z_mask = np.ma.getmaskarray(sweep.reflectivity)
    z_fill = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    rho = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)

    # Individual fuzzy membership functions M_k in [0, 1]
    m_rho = _ramp_down(rho, 0.78, 0.94)
    m_sd_z = _ramp_up(tex.sd_z_db, 4.0, 10.0)
    m_sd_zdr = _ramp_up(tex.sd_zdr_db, 1.2, 3.0)
    m_sd_phi = _ramp_up(tex.sd_phi_deg, 12.0, 35.0)

    # Doppler membership captures BOTH near-zero tower clutter AND spinning-blade variance
    m_zero_v = _ramp_down(tex.abs_vel_ms, 1.5, 5.0)
    m_var_v = _ramp_up(tex.sd_vel_ms, 4.0, 10.0)
    m_vel = np.where(
        np.isfinite(m_zero_v) & np.isfinite(m_var_v),
        np.maximum(m_zero_v, m_var_v),
        np.where(np.isfinite(m_zero_v), m_zero_v, m_var_v),
    )

    # Weighted average over finite features at each gate
    terms = [
        (cfg.w_rho_hv, m_rho),
        (cfg.w_sd_z, m_sd_z),
        (cfg.w_sd_zdr, m_sd_zdr),
        (cfg.w_sd_phi, m_sd_phi),
        (cfg.w_vel, m_vel),
    ]
    num = np.zeros_like(z_fill, dtype=np.float64)
    den = np.zeros_like(z_fill, dtype=np.float64)
    for w, m in terms:
        if w <= 0.0:
            continue
        ok = np.isfinite(m)
        num += np.where(ok, w * m, 0.0)
        den += np.where(ok, w, 0.0)

    score = np.where((~z_mask) & (den > 0.0), num / np.maximum(den, 1e-9), np.nan)
    clutter_mask = (~z_mask) & (z_fill >= cfg.min_z_dbz_to_eval) & np.isfinite(score) & (score >= cfg.score_threshold)

    z_excised = np.ma.masked_array(z_fill, mask=z_mask | clutter_mask)
    z_inpainted, inpainted_mask = inpaint_clutter_polar(sweep.reflectivity, clutter_mask)

    return ClutterExcisionResult(
        config=cfg,
        textures=tex,
        clutter_score=score,
        clutter_mask=clutter_mask,
        inpainted_mask=inpainted_mask,
        z_excised_dbz=z_excised,
        z_inpainted_dbz=z_inpainted,
    )


def run_naive_rhohv_clutter_excision(
    sweep: DualPolSweep,
    rho_threshold: float = 0.88,
    textures: DualPolTextures | None = None,
) -> ClutterExcisionResult:
    """Simple rho_hv-only clutter baseline for contrasting against fuzzy-logic CMD."""
    cfg = FuzzyClutterConfig(
        name=f"naive_rhohv_lt_{rho_threshold:.2f}",
        w_rho_hv=1.0,
        w_sd_z=0.0,
        w_sd_zdr=0.0,
        w_sd_phi=0.0,
        w_vel=0.0,
        score_threshold=0.5,
    )
    tex = textures if textures is not None else extract_dualpol_textures(sweep)
    z_mask = np.ma.getmaskarray(sweep.reflectivity)
    z_fill = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    rho = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)

    score = np.where((~z_mask) & np.isfinite(rho), 1.0 - np.clip(rho, 0.0, 1.0), np.nan)
    clutter_mask = (~z_mask) & np.isfinite(rho) & (rho < rho_threshold)
    z_excised = np.ma.masked_array(z_fill, mask=z_mask | clutter_mask)
    z_inpainted, inpainted_mask = inpaint_clutter_polar(sweep.reflectivity, clutter_mask)

    return ClutterExcisionResult(
        config=cfg,
        textures=tex,
        clutter_score=score,
        clutter_mask=clutter_mask,
        inpainted_mask=inpainted_mask,
        z_excised_dbz=z_excised,
        z_inpainted_dbz=z_inpainted,
    )


def _roi_mask(sweep: DualPolSweep, box: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = box
    return (
        (sweep.x_km >= x0)
        & (sweep.x_km <= x1)
        & (sweep.y_km >= y0)
        & (sweep.y_km <= y1)
    )


def evaluate_kddc_clutter_baseline(
    sweep: DualPolSweep,
    res: ClutterExcisionResult,
    lim_km: float = 100.0,
) -> dict:
    """
    Benchmark clutter excision on KDDC across:
    - 5 real Kansas wind farms (clutter recall on Z >= 25 dBZ turbine echoes)
    - 3 supercell severe cores (false-carveout rate on Z >= 45 dBZ meteorological cores)
    - Low-rho_hv meteorological edge cases (Tornado Debris Signature / giant hail:
      Z >= 45 dBZ & rho_hv < 0.88 inside the supercells), quantifying exactly where
      classical dual-pol clutter filters fail!
    """
    z_valid = (~np.ma.getmaskarray(sweep.reflectivity)) & (sweep.range_km[None, :] <= lim_km)
    z = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    rho = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)
    z_inp = np.ma.filled(res.z_inpainted_dbz, np.nan).astype(np.float64)

    wf_per_site = {}
    wf_total_gates = 0
    wf_total_excised = 0
    wf_total_blanked = 0
    for name, box in KDDC_WIND_FARM_ROIS.items():
        m = z_valid & _roi_mask(sweep, box) & (z >= 25.0)
        n = int(np.sum(m))
        exc = int(np.sum(m & res.clutter_mask))
        blanked = int(np.sum(m & res.clutter_mask & (~res.inpainted_mask)))
        wf_total_gates += n
        wf_total_excised += exc
        wf_total_blanked += blanked
        wf_per_site[name] = {
            "gates_z_ge_25": n,
            "excised_pct": round(100.0 * exc / max(n, 1), 1),
            "cleanly_blanked_pct": round(100.0 * blanked / max(n, 1), 1),
            "max_z_before_dbz": round(float(np.nanmax(z[m])), 1) if n else None,
            "max_z_after_excision_dbz": (
                round(float(np.nanmax(z[m & (~res.clutter_mask)])), 1)
                if np.any(m & (~res.clutter_mask))
                else None
            ),
        }

    storm_union = np.zeros_like(z_valid, dtype=bool)
    storm_per_cell = {}
    for name, box in KDDC_STORM_ROIS.items():
        rm = _roi_mask(sweep, box)
        storm_union |= rm
        core = z_valid & rm & (z >= 45.0)
        tds_hail = core & np.isfinite(rho) & (rho < 0.88)
        n_core = int(np.sum(core))
        n_core_carved = int(np.sum(core & res.clutter_mask))
        n_tds = int(np.sum(tds_hail))
        n_tds_carved = int(np.sum(tds_hail & res.clutter_mask))
        # Peak reflectivity drop after inpainting inside falsely carved core gates
        carved_inp = core & res.inpainted_mask & np.isfinite(z_inp)
        mean_bias_carved = (
            round(float(np.mean(z_inp[carved_inp] - z[carved_inp])), 2)
            if np.any(carved_inp)
            else 0.0
        )
        storm_per_cell[name] = {
            "core_gates_z_ge_45": n_core,
            "core_false_carveout_pct": round(100.0 * n_core_carved / max(n_core, 1), 1),
            "low_rho_hail_tds_gates": n_tds,
            "low_rho_hail_tds_false_carveout_pct": round(100.0 * n_tds_carved / max(n_tds, 1), 1),
            "inpainted_core_bias_db": mean_bias_carved,
        }

    all_core = z_valid & storm_union & (z >= 45.0)
    all_tds_hail = all_core & np.isfinite(rho) & (rho < 0.88)
    n_all_core = int(np.sum(all_core))
    n_all_tds = int(np.sum(all_tds_hail))

    # Clear-air / biological clutter suppression across entire domain (Z < 25 & rho < 0.85)
    bio_clutter = z_valid & (~storm_union) & (z < 25.0) & np.isfinite(rho) & (rho < 0.85)
    n_bio = int(np.sum(bio_clutter))
    n_bio_exc = int(np.sum(bio_clutter & res.clutter_mask))

    return {
        "method": res.config.name,
        "threshold": res.config.score_threshold,
        "wind_farms_overall": {
            "total_gates_z_ge_25": wf_total_gates,
            "excised_recall_pct": round(100.0 * wf_total_excised / max(wf_total_gates, 1), 1),
            "cleanly_blanked_pct": round(100.0 * wf_total_blanked / max(wf_total_gates, 1), 1),
        },
        "wind_farms_by_site": wf_per_site,
        "supercell_preservation": {
            "total_core_gates_z_ge_45": n_all_core,
            "core_false_carveout_pct": round(100.0 * float(np.sum(all_core & res.clutter_mask)) / max(n_all_core, 1), 1),
            "low_rho_hail_tds_gates": n_all_tds,
            "low_rho_hail_tds_false_carveout_pct": round(
                100.0 * float(np.sum(all_tds_hail & res.clutter_mask)) / max(n_all_tds, 1), 1
            ),
            "by_cell": storm_per_cell,
        },
        "clear_air_bio_clutter": {
            "gates": n_bio,
            "excised_pct": round(100.0 * n_bio_exc / max(n_bio, 1), 1),
        },
    }


def evaluate_generic_clutter_summary(
    sweep: DualPolSweep,
    res: ClutterExcisionResult,
    lim_km: float = 120.0,
) -> dict:
    """Domain-wide clutter excision vs. severe-core preservation summary for any sweep."""
    z_valid = (~np.ma.getmaskarray(sweep.reflectivity)) & (sweep.range_km[None, :] <= lim_km)
    z = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    rho = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)

    sev_core = z_valid & (z >= 45.0)
    sev_low_rho = sev_core & np.isfinite(rho) & (rho < 0.88)
    nonmet_low_rho = z_valid & (z >= 15.0) & (z < 45.0) & np.isfinite(rho) & (rho < 0.85)

    return {
        "method": res.config.name,
        "total_valid_gates_in_domain": int(np.sum(z_valid)),
        "total_excised_pct": round(100.0 * float(np.sum(z_valid & res.clutter_mask)) / max(int(np.sum(z_valid)), 1), 1),
        "nonmet_low_rho_excised_pct": round(
            100.0 * float(np.sum(nonmet_low_rho & res.clutter_mask)) / max(int(np.sum(nonmet_low_rho)), 1), 1
        ),
        "severe_z45_false_carveout_pct": round(
            100.0 * float(np.sum(sev_core & res.clutter_mask)) / max(int(np.sum(sev_core)), 1), 1
        ),
        "severe_low_rho_false_carveout_pct": round(
            100.0 * float(np.sum(sev_low_rho & res.clutter_mask)) / max(int(np.sum(sev_low_rho)), 1), 1
        ),
    }
