"""Unit and regression tests for Day 2 classical DSP baselines:
- X-band attenuation recovery (Hitschfeld-Bordan vs. ZPHI + Z_DR correction)
- Dual-pol fuzzy-logic wind-farm clutter excision & spatial inpainting
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.nexrad import DualPolSweep, load_nexrad_sweep
from weather_dsp.physics import X_BAND
from weather_dsp.attenuation_baselines import (
    evaluate_attenuation_recovery,
    hitschfeld_bordan_recovery,
    simulate_xband_with_noisy_phidp,
    zphi_recovery,
)
from weather_dsp.clutter_baselines import (
    FuzzyClutterConfig,
    evaluate_kddc_clutter_baseline,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
    run_naive_rhohv_clutter_excision,
)


def _make_synthetic_rain_slab(n_rays: int = 8) -> tuple[np.ndarray, np.ma.MaskedArray, np.ma.MaskedArray]:
    rng_km = np.arange(0.5, 100.5, 0.25)
    z = np.ma.masked_all((n_rays, len(rng_km)), dtype=np.float64)
    zdr = np.ma.masked_all((n_rays, len(rng_km)), dtype=np.float64)
    in_rain = (rng_km >= 20.0) & (rng_km <= 50.0)
    z[:, in_rain] = 48.0
    zdr[:, in_rain] = 2.0
    return rng_km, z, zdr


def test_zphi_recovers_noiseless_slab_and_is_calibration_bias_invariant() -> None:
    rng_km, z, zdr = _make_synthetic_rain_slab()

    obs_unbiased = simulate_xband_with_noisy_phidp(
        z,
        zdr,
        rng_km,
        z_noise_std_db=0.0,
        zdr_noise_std_db=0.0,
        phi_noise_std_deg=0.0,
        z_cal_bias_db=0.0,
        add_delta_hv=False,
        dsd_gamma_rel_std=0.0,
    )
    obs_biased = simulate_xband_with_noisy_phidp(
        z,
        zdr,
        rng_km,
        z_noise_std_db=0.0,
        zdr_noise_std_db=0.0,
        phi_noise_std_deg=0.0,
        z_cal_bias_db=2.0,
        add_delta_hv=False,
        dsd_gamma_rel_std=0.0,
    )

    zp_unbiased = zphi_recovery(
        obs_unbiased.att_obs.z_obs_dbz,
        obs_unbiased.att_obs.zdr_obs_db,
        obs_unbiased.phi_dp_obs_deg,
        rng_km,
        median_win=1,
    )
    zp_biased = zphi_recovery(
        obs_biased.att_obs.z_obs_dbz,
        obs_biased.att_obs.zdr_obs_db,
        obs_biased.phi_dp_obs_deg,
        rng_km,
        median_win=1,
    )

    # Exact Testud (2000) invariance: PIA_H estimated by ZPHI is independent of Z calibration bias
    assert np.allclose(zp_unbiased.pia_h_est_db, zp_biased.pia_h_est_db, atol=1e-6)
    assert zp_unbiased.n_unstable_rays == 0
    assert zp_biased.n_unstable_rays == 0

    m = evaluate_attenuation_recovery(obs_unbiased, zp_unbiased, rng_km, lim_km=100.0, zdr_true_db=zdr)
    assert m["surviving_severe_z40"]["rmse_db"] < 1.0
    assert m["zdr_correction_on_met"]["corr_zdr_rmse_db"] < 0.25
    assert m["zdr_correction_on_met"]["raw_zdr_rmse_db"] > 2.5

    # Under +2.0 dB calibration bias, Hitschfeld-Bordan must exhibit its classic pole instability
    hb_biased = hitschfeld_bordan_recovery(
        obs_biased.att_obs.z_obs_dbz,
        obs_biased.att_obs.zdr_obs_db,
        rng_km,
        band=X_BAND,
    )
    assert hb_biased.n_unstable_rays == z.shape[0]
    assert np.any(hb_biased.unstable_mask)


def test_real_kfws_and_kddc_attenuation_baselines() -> None:
    raw_dir = ROOT / "data" / "raw"
    cases = [
        ("KFWS20240528_112131_V06", 120.0, 20.0),
        ("KDDC20160524_232840_V06.gz", 100.0, 12.0),
    ]
    for fname, lim_km, min_ext_pct in cases:
        sweep = load_nexrad_sweep(raw_dir / fname, target_elev_deg=0.5)
        x_obs = simulate_xband_with_noisy_phidp(
            sweep.reflectivity, sweep.zdr, sweep.range_km, rho_hv=sweep.rho_hv, seed=42
        )
        hb = hitschfeld_bordan_recovery(
            x_obs.att_obs.z_obs_dbz, x_obs.att_obs.zdr_obs_db, sweep.range_km, rho_hv=sweep.rho_hv
        )
        zp = zphi_recovery(
            x_obs.att_obs.z_obs_dbz,
            x_obs.att_obs.zdr_obs_db,
            x_obs.phi_dp_obs_deg,
            sweep.range_km,
            rho_hv=sweep.rho_hv,
        )

        hb_m = evaluate_attenuation_recovery(x_obs, hb, sweep.range_km, lim_km, rho_hv=sweep.rho_hv, zdr_true_db=sweep.zdr)
        zp_m = evaluate_attenuation_recovery(x_obs, zp, sweep.range_km, lim_km, rho_hv=sweep.rho_hv, zdr_true_db=sweep.zdr)

        # Hitschfeld-Bordan blows up on heavy radials; ZPHI stays 100% stable and cuts RMSE sharply
        assert hb_m["stability"]["unstable_rays"] > 100
        assert zp_m["stability"]["unstable_rays"] == 0
        assert zp_m["surviving_severe_z40"]["rmse_db"] < 3.0
        assert zp_m["surviving_severe_z40"]["rmse_db"] < 0.25 * hb_m["surviving_severe_z40"]["rmse_db"]
        assert zp_m["surviving_severe_z40"]["rmse_db"] < 0.15 * zp_m["raw_xband_surviving_severe_z40"]["rmse_db"]
        assert zp_m["zdr_correction_on_met"]["corr_zdr_rmse_db"] < zp_m["zdr_correction_on_met"]["raw_zdr_rmse_db"]
        # Expose MDS blind zone
        assert zp_m["severe_core_counts"]["extinguished_pct"] >= min_ext_pct


def test_fuzzy_clutter_discriminates_synthetic_windfarm_from_azimuth_seam_rain() -> None:
    rng = np.random.default_rng(7)
    n_rays, n_gates = 180, 120
    az = np.linspace(0.0, 358.0, n_rays)
    rng_km = np.arange(0.5, 0.5 + 0.25 * n_gates, 0.25)
    az_rad = np.deg2rad(az)[:, None]
    x_km = rng_km[None, :] * np.sin(az_rad)
    y_km = rng_km[None, :] * np.cos(az_rad)

    z = np.ma.masked_all((n_rays, n_gates), dtype=np.float64)
    vel = np.ma.masked_all((n_rays, n_gates), dtype=np.float64)
    zdr = np.ma.masked_all((n_rays, n_gates), dtype=np.float64)
    rho = np.ma.masked_all((n_rays, n_gates), dtype=np.float64)
    phi = np.ma.masked_all((n_rays, n_gates), dtype=np.float64)

    # Smooth rain storm straddling the 0/360 azimuth wrap seam (rays 0..14 and 165..179)
    rain_mask = np.zeros((n_rays, n_gates), dtype=bool)
    rain_mask[:15, 40:80] = True
    rain_mask[-15:, 40:80] = True
    z[rain_mask] = 48.0 + rng.normal(0.0, 1.0, size=int(rain_mask.sum()))
    vel[rain_mask] = 14.0 + rng.normal(0.0, 0.7, size=int(rain_mask.sum()))
    zdr[rain_mask] = 1.8 + rng.normal(0.0, 0.25, size=int(rain_mask.sum()))
    rho[rain_mask] = np.clip(0.985 + rng.normal(0.0, 0.008, size=int(rain_mask.sum())), 0.94, 1.0)
    phi[rain_mask] = (60.0 + rng.normal(0.0, 3.0, size=int(rain_mask.sum()))) % 360.0

    # Isolated spiky wind-farm clutter cluster in clear air (rays 80..95, gates 50..66)
    wf_mask = np.zeros((n_rays, n_gates), dtype=bool)
    wf_mask[80:95, 50:66] = True
    z[wf_mask] = 40.0 + rng.normal(0.0, 12.0, size=int(wf_mask.sum()))
    vel[wf_mask] = rng.normal(0.0, 8.0, size=int(wf_mask.sum()))
    zdr[wf_mask] = rng.normal(0.5, 3.5, size=int(wf_mask.sum()))
    rho[wf_mask] = np.clip(0.70 + rng.normal(0.0, 0.12, size=int(wf_mask.sum())), 0.3, 0.90)
    phi[wf_mask] = rng.uniform(0.0, 360.0, size=int(wf_mask.sum()))

    sweep = DualPolSweep(
        site="SYNTH",
        timestamp="2026-01-01T00:00:00Z",
        elevation_deg=0.5,
        azimuth_deg=az,
        range_km=rng_km,
        x_km=x_km,
        y_km=y_km,
        reflectivity=z,
        velocity=vel,
        zdr=zdr,
        rho_hv=rho,
        phi_dp=phi,
    )

    res = run_fuzzy_clutter_excision(sweep, FuzzyClutterConfig(score_threshold=0.45))
    wf_recall = float(np.mean(res.clutter_mask[wf_mask]))
    wf_blanked = float(np.mean(res.clutter_mask[wf_mask] & (~res.inpainted_mask[wf_mask])))
    rain_false_pos = float(np.mean(res.clutter_mask[rain_mask]))

    assert wf_recall >= 0.85
    assert wf_blanked >= 0.80
    assert rain_false_pos <= 0.02


def test_real_kddc_fuzzy_clutter_beats_naive_and_exposes_tds_gap() -> None:
    sweep = load_nexrad_sweep(ROOT / "data/raw/KDDC20160524_232840_V06.gz", target_elev_deg=0.5)
    tex = extract_dualpol_textures(sweep)

    naive_res = run_naive_rhohv_clutter_excision(sweep, rho_threshold=0.88, textures=tex)
    fuzzy_res = run_fuzzy_clutter_excision(sweep, FuzzyClutterConfig(score_threshold=0.45), textures=tex)

    naive_m = evaluate_kddc_clutter_baseline(sweep, naive_res, lim_km=100.0)
    fuzzy_m = evaluate_kddc_clutter_baseline(sweep, fuzzy_res, lim_km=100.0)

    # Fuzzy-logic CMD catches >=85% of the 5 wind farms and beats naive rho_hv on BOTH recall and storm preservation
    assert fuzzy_m["wind_farms_overall"]["excised_recall_pct"] >= 85.0
    assert fuzzy_m["wind_farms_overall"]["cleanly_blanked_pct"] >= 80.0
    assert fuzzy_m["wind_farms_overall"]["excised_recall_pct"] > naive_m["wind_farms_overall"]["excised_recall_pct"] + 15.0
    assert (
        fuzzy_m["supercell_preservation"]["core_false_carveout_pct"]
        < naive_m["supercell_preservation"]["core_false_carveout_pct"] * 0.5
    )

    # Honest classical baseline gap: low-rho_hv Tornado Debris / hail gates still suffer >15% false carveout
    assert fuzzy_m["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"] >= 15.0
