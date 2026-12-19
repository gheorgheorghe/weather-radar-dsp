"""Unit and physics tests for weather_dsp.clutter_modulation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from weather_dsp.clutter_modulation import (
    ClutterSceneCube,
    RadarCoherentConfig,
    TurbineParams,
    _interpolate_surrounding_weather_fields,
    compute_43earth_beam_height_m,
    compute_rdm,
    compute_turbine_beam_weighted_ze_dbz,
    estimate_moments_pulse_pair,
    load_kddc_empirical_moments,
    simulate_kddc_clutter_modulated_ppi,
    synthesize_gaussian_iq,
    synthesize_ground_clutter_iq,
    synthesize_scene_cube,
    synthesize_turbine_iq,
)


def test_radar_config_constants():
    cfg = RadarCoherentConfig()
    assert cfg.v_nyquist_ms == pytest.approx(32.7099, abs=0.01)
    assert cfg.sigma_v_scan_ms == pytest.approx(0.2686, abs=0.005)
    assert cfg.sigma_v_scan_distributed_ms() == pytest.approx(
        cfg.sigma_v_scan_ms / math.sqrt(2.0), rel=1e-12
    )
    assert cfg.sigma_v_scan_distributed_ms() == pytest.approx(0.190, abs=0.005)


def test_sign_convention_tone_pulse_pair_and_rdm():
    """Receding target v > 0 must yield +v in both pulse-pair and ascending RDM."""
    cfg = RadarCoherentConfig(n_pulses=128)
    v_target = 14.5
    p_lin = 10.0

    iq = synthesize_gaussian_iq(
        n_pulses=cfg.n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=p_lin,
        mean_vel_ms=v_target,
        sigma_v_ms=0.0,
        n_gates=1,
        seed=7,
    )
    assert iq.dtype == np.complex128
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(p_lin, rel=1e-12)

    mom = estimate_moments_pulse_pair(iq, cfg.prf_hz, cfg.wavelength_m)
    assert mom["velocity_ms"][0] == pytest.approx(v_target, abs=1e-9)
    assert mom["spectrum_width_ms"][0] == pytest.approx(0.0, abs=1e-6)
    assert mom["power_lin"][0] == pytest.approx(p_lin, rel=1e-12)

    # Approaching target v < 0
    iq_neg = synthesize_gaussian_iq(
        n_pulses=cfg.n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=p_lin,
        mean_vel_ms=-18.2,
        sigma_v_ms=0.0,
        n_gates=1,
        seed=9,
    )
    mom_neg = estimate_moments_pulse_pair(iq_neg, cfg.prf_hz, cfg.wavelength_m)
    assert mom_neg["velocity_ms"][0] == pytest.approx(-18.2, abs=1e-9)

    rdm = compute_rdm(iq, cfg.prf_hz, cfg.wavelength_m, np.array([10.0]), window="rect")
    assert np.all(np.diff(rdm["vel_axis_ms"]) > 0.0)
    # Baseband DFT Doppler frequency: receding v > 0 maps to negative f_d = -2*v/lambda
    assert np.all(np.diff(rdm["doppler_hz"]) < 0.0)
    assert np.allclose(rdm["doppler_hz"], -2.0 * rdm["vel_axis_ms"] / cfg.wavelength_m, rtol=1e-12)
    peak_idx = int(np.argmax(rdm["rdm_lin"][0]))
    v_peak = float(rdm["vel_axis_ms"][peak_idx])
    dv = float(rdm["vel_axis_ms"][1] - rdm["vel_axis_ms"][0])
    assert abs(v_peak - v_target) <= dv


def test_sign_convention_gaussian_psd_branch():
    """Regression: Gaussian PSD branch (sigma_v > 0) must match tone sign convention."""
    cfg = RadarCoherentConfig(n_pulses=256)
    for v_target in (12.5, -12.5):
        iq = synthesize_gaussian_iq(
            n_pulses=cfg.n_pulses,
            prf_hz=cfg.prf_hz,
            wavelength_m=cfg.wavelength_m,
            power_lin=10.0,
            mean_vel_ms=v_target,
            sigma_v_ms=1.5,
            n_gates=64,
            seed=42,
        )
        mom = estimate_moments_pulse_pair(iq, cfg.prf_hz, cfg.wavelength_m)
        assert float(np.mean(mom["velocity_ms"])) == pytest.approx(v_target, abs=0.4)
        assert float(np.mean(mom["spectrum_width_ms"])) == pytest.approx(1.5, abs=0.25)

        rdm = compute_rdm(
            iq,
            cfg.prf_hz,
            cfg.wavelength_m,
            np.arange(64, dtype=np.float64) * 0.25,
            window="blackman",
        )
        mean_psd = np.mean(rdm["rdm_lin"], axis=0)
        v_peak = float(rdm["vel_axis_ms"][int(np.argmax(mean_psd))])
        assert v_peak == pytest.approx(v_target, abs=1.0)


def test_parseval_energy_conservation_all_windows():
    cfg = RadarCoherentConfig(n_pulses=128)
    iq = synthesize_gaussian_iq(
        n_pulses=cfg.n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=4.2,
        mean_vel_ms=6.0,
        sigma_v_ms=2.5,
        n_gates=8,
        seed=11,
    )
    r_km = np.arange(8, dtype=np.float64) * 0.25

    for win in ("rect", "hann", "blackman", "blackman_harris"):
        rdm = compute_rdm(iq, cfg.prf_hz, cfg.wavelength_m, r_km, window=win)
        spec_e = np.sum(rdm["rdm_lin"], axis=-1)
        if win == "rect":
            time_e = np.sum(np.abs(iq) ** 2, axis=-1)
            rel_err = np.max(np.abs(spec_e - time_e) / time_e)
            assert rel_err < 1e-12
        else:
            # Verify Parseval on the exact power-normalized windowed sequence
            from weather_dsp.clutter_modulation import _get_analysis_window

            w = _get_analysis_window(cfg.n_pulses, win)
            w_norm = w / math.sqrt(float(np.mean(w ** 2)))
            time_e = np.sum(np.abs(iq * w_norm[None, :]) ** 2, axis=-1)
            rel_err = np.max(np.abs(spec_e - time_e) / time_e)
            assert rel_err < 1e-12


def test_gaussian_and_ground_clutter_power_and_width():
    cfg = RadarCoherentConfig(n_pulses=256)
    p_lin = 100.0
    sigma_int = 0.25
    sigma_exp = math.hypot(cfg.sigma_v_scan_ms, sigma_int)

    iq = synthesize_ground_clutter_iq(
        cfg=cfg,
        power_lin=p_lin,
        sigma_v_int_ms=sigma_int,
        n_gates=256,
        seed=123,
        distributed_scan=False,
    )
    assert iq.shape == (256, 256)
    assert iq.dtype == np.complex128
    mean_p = float(np.mean(np.abs(iq) ** 2))
    assert mean_p == pytest.approx(p_lin, rel=0.05)

    mom = estimate_moments_pulse_pair(iq, cfg.prf_hz, cfg.wavelength_m)
    assert abs(float(np.mean(mom["velocity_ms"]))) < 0.08
    # Ensemble-averaged autocorrelation width check (D&Z Eq. 6.26)
    r0_m = float(np.mean(mom["r0"]))
    r1_m = np.mean(mom["r1"])
    sw_est = (math.sqrt(2.0) * cfg.v_nyquist_ms / math.pi) * math.sqrt(
        max(math.log(r0_m / abs(r1_m)), 0.0)
    )
    assert abs(sw_est - sigma_exp) / sigma_exp < 0.10

    # K-distributed texture preserves expected power and increases variance
    iq_k = synthesize_ground_clutter_iq(
        cfg=cfg,
        power_lin=p_lin,
        sigma_v_int_ms=sigma_int,
        n_gates=2000,
        seed=321,
        texture_shape_nu=1.5,
    )
    gate_p_g = np.mean(
        np.abs(
            synthesize_ground_clutter_iq(
                cfg=cfg, power_lin=p_lin, sigma_v_int_ms=sigma_int, n_gates=2000, seed=321
            )
        )
        ** 2,
        axis=1,
    )
    gate_p_k = np.mean(np.abs(iq_k) ** 2, axis=1)
    assert float(np.mean(gate_p_k)) == pytest.approx(p_lin, rel=0.10)
    assert float(np.std(gate_p_k)) > 1.5 * float(np.std(gate_p_g))


def test_windowed_zero_doppler_leakage_monotonic():
    cfg = RadarCoherentConfig(n_pulses=128)
    # Scanning clutter (sigma_v = 0.27 m/s) exhibits realistic finite-width leakage
    iq = synthesize_gaussian_iq(
        n_pulses=cfg.n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=1e5,
        mean_vel_ms=0.0,
        sigma_v_ms=cfg.sigma_v_scan_ms,
        n_gates=1,
        seed=5,
    )
    r_km = np.array([10.0])
    floors_db = {}
    for win in ("rect", "hann", "blackman", "blackman_harris"):
        rdm = compute_rdm(iq, cfg.prf_hz, cfg.wavelength_m, r_km, window=win)
        p = rdm["rdm_lin"][0]
        v = rdm["vel_axis_ms"]
        far = (np.abs(v) >= 10.0) & (np.abs(v) <= 25.0)
        floors_db[win] = float(10.0 * np.log10(np.max(p[far]) / np.max(p)))

    assert floors_db["rect"] > floors_db["hann"] > floors_db["blackman"] > floors_db["blackman_harris"]
    assert floors_db["blackman_harris"] < -85.0
    assert floors_db["rect"] > -45.0

    # Off-bin stationary tone (half-bin offset) also shows classic sidelobe hierarchy
    dv = 2.0 * cfg.v_nyquist_ms / cfg.n_pulses
    iq_off = synthesize_gaussian_iq(
        n_pulses=cfg.n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=1e5,
        mean_vel_ms=0.5 * dv,
        sigma_v_ms=0.0,
        n_gates=1,
        seed=5,
    )
    off_db = {}
    for win in ("rect", "hann", "blackman", "blackman_harris"):
        rdm = compute_rdm(iq_off, cfg.prf_hz, cfg.wavelength_m, r_km, window=win)
        p = rdm["rdm_lin"][0]
        v = rdm["vel_axis_ms"]
        far = (np.abs(v) >= 10.0) & (np.abs(v) <= 25.0)
        off_db[win] = float(10.0 * np.log10(np.max(p[far]) / np.max(p)))
    assert off_db["rect"] > off_db["hann"] > off_db["blackman"] > off_db["blackman_harris"]
    assert off_db["blackman_harris"] < -85.0
    assert off_db["rect"] > -45.0


def test_turbine_micro_doppler_power_and_flash():
    cfg = RadarCoherentConfig(n_pulses=128)

    # 1. Power normalization & metadata
    tp_op = TurbineParams(rotor_radius_m=54.0, n_blades=3, rpm=14.0, yaw_deg=90.0, tower_rcs_ratio=0.55)
    res_op = synthesize_turbine_iq(cfg, tp_op, total_power_lin=1000.0, seed=1)
    assert res_op["iq_total"].shape == (cfg.n_pulses,)
    assert res_op["iq_total"].dtype == np.complex128
    assert float(np.mean(np.abs(res_op["iq_blade"]) ** 2)) == pytest.approx(450.0, rel=1e-12)
    assert res_op["tower_power_lin"] == pytest.approx(550.0, rel=1e-12)
    assert res_op["blade_power_lin"] == pytest.approx(450.0, rel=1e-12)
    assert res_op["v_tip_max_radial_ms"] == pytest.approx(2.0 * math.pi * 14.0 / 60.0 * 54.0, rel=1e-9)
    assert res_op["flash_freq_hz"] == pytest.approx(3.0 * 14.0 / 60.0, rel=1e-9)

    # Operational broadside aliased blades drive broad pulse-pair spectrum width
    mom_op = estimate_moments_pulse_pair(res_op["iq_blade"], cfg.prf_hz, cfg.wavelength_m)
    assert float(mom_op["spectrum_width_ms"]) > 4.0

    # 2. Face-on (yaw=0): all blade energy sits at DC
    tp_face = TurbineParams(rotor_radius_m=54.0, n_blades=3, rpm=14.0, yaw_deg=0.0, tower_rcs_ratio=0.5)
    res_face = synthesize_turbine_iq(cfg, tp_face, total_power_lin=1000.0, seed=2)
    rdm_face = compute_rdm(res_face["iq_blade"], cfg.prf_hz, cfg.wavelength_m, np.array([10.0]), window="rect")
    p_face = rdm_face["rdm_lin"][0]
    dc_frac = float(np.sum(p_face[np.abs(rdm_face["vel_axis_ms"]) <= 1.0]) / np.sum(p_face))
    assert dc_frac > 0.99

    # 3. Low-RPM unaliased (rpm=3, yaw=90 -> v_tip ~ 16.96 m/s < v_a)
    tp_slow = TurbineParams(rotor_radius_m=54.0, n_blades=3, rpm=3.0, yaw_deg=90.0, tower_rcs_ratio=0.5)
    res_slow = synthesize_turbine_iq(cfg, tp_slow, total_power_lin=1000.0, seed=3)
    rdm_slow = compute_rdm(res_slow["iq_blade"], cfg.prf_hz, cfg.wavelength_m, np.array([10.0]), window="blackman")
    p_slow = rdm_slow["rdm_lin"][0]
    v_tip = res_slow["v_tip_max_radial_ms"]
    in_band = float(np.sum(p_slow[np.abs(rdm_slow["vel_axis_ms"]) <= 1.15 * v_tip]) / np.sum(p_slow))
    assert in_band >= 0.98

    # 4. Deterministic seed reproducibility
    res_op_2 = synthesize_turbine_iq(cfg, tp_op, total_power_lin=1000.0, seed=1)
    assert np.array_equal(res_op["iq_total"], res_op_2["iq_total"])


def test_scene_cube_ground_turbine_and_mixed():
    cfg = RadarCoherentConfig(n_pulses=128)
    for ctype in ("ground", "turbine", "mixed"):
        cube = synthesize_scene_cube(
            cfg=cfg,
            n_gates=48,
            weather_z_dbz=35.0,
            weather_vel_ms=12.0,
            weather_sw_ms=2.0,
            clutter_type=ctype,
            clutter_gates=(15, 21),
            csr_db=25.0,
            seed=17,
        )
        assert isinstance(cube, ClutterSceneCube)
        assert cube.iq_total.shape == (48, 128)
        assert np.allclose(cube.iq_total, cube.iq_weather + cube.iq_clutter + cube.iq_noise)
        assert cube.meta["weather_power_lin"] == pytest.approx(10.0 ** ((35.0 - 5.0) / 10.0), rel=1e-12)
        assert cube.meta["clutter_power_lin"] == pytest.approx(
            cube.meta["weather_power_lin"] * 10.0 ** (25.0 / 10.0), rel=1e-12
        )
        if ctype == "ground":
            assert int(np.sum(cube.clutter_mask)) == 6
        else:
            # Multipath tails extend beyond gate 20
            assert np.any(cube.clutter_mask[21:24])
            assert int(np.sum(cube.meta["multipath_tail_mask"])) > 0


def test_kddc_empirical_loader_and_turbine_ppi_simulation():
    kddc = load_kddc_empirical_moments(max_range_km=128.0)
    assert kddc["provenance"] == "Empirical/Measured"
    assert kddc["reflectivity_dbz"].shape == kddc["velocity_ms"].shape == kddc["spectrum_width_ms"].shape
    assert np.all(np.diff(kddc["azimuth_deg"]) >= 0.0)
    assert float(kddc["range_km"][-1]) <= 128.0
    assert kddc["nyquist_velocity_ms"] == pytest.approx(32.71, abs=0.1)
    assert len(kddc["turbines"]) > 400
    for key in (
        "WF1_Cimarron_East_WNW",
        "WF2_Cimarron_West_WNW",
        "WF3_Ensign_WSW",
        "WF4_Spearville_ENE",
        "WF5_Bucklin_SE_Embedded",
        "Central_Tornadic_Supercell",
        "Near_Radar_Clutter",
    ):
        assert key in kddc["roi_masks"]
        assert int(np.sum(kddc["roi_masks"][key])) > 0

    sim = simulate_kddc_clutter_modulated_ppi(kddc, seed=42, n_pulses_ppi=64)
    assert sim["provenance"] == "Physics Simulation"
    assert sim["storm_reference_provenance"] == "Empirical-Seeded Reference"
    assert sim["roi_z_ref_offset_db"] == pytest.approx(5.0)
    assert sim["noise_power_lin"] == pytest.approx(1.0)
    assert sim["reflectivity_dbz"].shape == kddc["reflectivity_dbz"].shape
    assert int(np.sum(sim["clutter_mask"])) > 200
    assert int(np.sum(sim["turbine_gate_count"])) > 100
    for wf_key in (
        "WF1_Cimarron_East_WNW",
        "WF2_Cimarron_West_WNW",
        "WF3_Ensign_WSW",
        "WF4_Spearville_ENE",
        "WF5_Bucklin_SE_Embedded",
    ):
        assert wf_key in sim["roi_iq_samples"]
        arr = sim["roi_iq_samples"][wf_key]
        assert arr.dtype == np.complex128
        assert arr.ndim == 2
        assert 0 < arr.shape[0] <= 150
        assert arr.shape[1] == 64
    for rkey in ("WF1_Cimarron_East_WNW", "WF4_Spearville_ENE", "WF5_Bucklin_SE_Embedded"):
        assert rkey in sim["rdm_slices"]
        rdm = sim["rdm_slices"][rkey]
        assert np.all(np.diff(rdm["vel_axis_ms"]) > 0.0)
        assert rdm["rdm_db"].shape == (40, 128)

    # Qualitative physics check: turbine-contaminated WF gates have wider median SW than supercell
    wf_sw = sim["spectrum_width_ms"][kddc["roi_masks"]["WF1_Cimarron_East_WNW"] & sim["clutter_mask"]]
    sc_sw = sim["spectrum_width_ms"][kddc["roi_masks"]["Central_Tornadic_Supercell"]]
    wf_sw = wf_sw[np.isfinite(wf_sw)]
    sc_sw = sc_sw[np.isfinite(sc_sw)]
    assert float(np.median(wf_sw)) > float(np.median(sc_sw)) + 1.5
    assert sim["rcs_model"] == "four_thirds_earth_terrain"
    assert "beam_height_diagnostics" in sim
    assert sim["beam_height_diagnostics"]["WF5_Bucklin_SE_Embedded"]["median_beam_height_m"] > 550.0
    # Real Kansas High Plains slope: WF1/WF2 sit uphill (>0 m), WF5 sits downhill (<0 m)
    assert sim["beam_height_diagnostics"]["WF1_Cimarron_East_WNW"]["median_terrain_delta_m"] > 20.0
    assert sim["beam_height_diagnostics"]["WF5_Bucklin_SE_Embedded"]["median_terrain_delta_m"] < -40.0


def test_four_thirds_earth_beam_height_and_turbine_ze_weighting():
    cfg = RadarCoherentConfig()
    h22 = compute_43earth_beam_height_m(22_000.0, elevation_deg=0.4834, antenna_height_m=30.0)
    h53 = compute_43earth_beam_height_m(53_000.0, elevation_deg=0.4834, antenna_height_m=30.0)
    assert 230.0 < h22 < 265.0
    assert 615.0 < h53 < 670.0
    assert h53 > h22

    near = compute_turbine_beam_weighted_ze_dbz(22_000.0, 80.0, 54.0, cfg, elevation_deg=0.4834, sigma_ref_m2=2.5)
    far = compute_turbine_beam_weighted_ze_dbz(53_000.0, 80.0, 54.0, cfg, elevation_deg=0.4834, sigma_ref_m2=2.5)
    # Two-way elevation beam weighting attenuates distant turbines more strongly
    assert far["g_total_db"] < near["g_total_db"]
    assert far["ze_dbz"] < near["ze_dbz"]
    # Upper rotor tips sit higher into the beam than the tower base -> g_rotor > g_tower
    assert near["g_rotor_db"] > near["g_tower_db"]
    assert far["g_rotor_db"] > far["g_tower_db"]
    assert near["tower_rcs_ratio_eff"] < 0.45

    # Terrain relief test: uphill ridge (+50 m) climbs into beam -> higher gain/Ze; downhill (-60 m) -> lower
    uphill = compute_turbine_beam_weighted_ze_dbz(
        30_000.0, 80.0, 54.0, cfg, elevation_deg=0.4834, sigma_ref_m2=2.5,
        radar_feedhorn_msl_m=813.0, turbine_ground_msl_m=787.5 + 50.0,
    )
    flat = compute_turbine_beam_weighted_ze_dbz(
        30_000.0, 80.0, 54.0, cfg, elevation_deg=0.4834, sigma_ref_m2=2.5,
        radar_feedhorn_msl_m=813.0, turbine_ground_msl_m=787.5,
    )
    downhill = compute_turbine_beam_weighted_ze_dbz(
        30_000.0, 80.0, 54.0, cfg, elevation_deg=0.4834, sigma_ref_m2=2.5,
        radar_feedhorn_msl_m=813.0, turbine_ground_msl_m=787.5 - 60.0,
    )
    assert uphill["g_total_db"] > flat["g_total_db"] > downhill["g_total_db"]
    assert uphill["ze_dbz"] > flat["ze_dbz"] > downhill["ze_dbz"]


def test_spatial_ring_interpolation_is_strictly_zero_leakage():
    """Corrupting every gate inside a wind-farm ROI must not change interpolated background."""
    from weather_dsp.clutter_baselines import KDDC_WIND_FARM_ROIS

    kddc = load_kddc_empirical_moments(max_range_km=128.0)
    box = KDDC_WIND_FARM_ROIS["WF4_Spearville_ENE"]
    z0, v0, sw0 = _interpolate_surrounding_weather_fields(kddc, box)

    # Corrupt all inside-ROI empirical fields to extreme values
    corrupted = dict(kddc)
    mask = kddc["roi_masks"]["WF4_Spearville_ENE"]
    for fld, val in (("reflectivity_dbz", 999.0), ("velocity_ms", -999.0), ("spectrum_width_ms", 99.0)):
        arr = kddc[fld].copy()
        arr[mask] = val
        corrupted[fld] = arr

    z1, v1, sw1 = _interpolate_surrounding_weather_fields(corrupted, box)
    assert np.array_equal(z0, z1)
    assert np.array_equal(v0, v1)
    assert np.array_equal(sw0, sw1)
    # Must capture genuine spatial storm gradient across WF4 (> 8 dB p90-p10 span)
    assert float(np.percentile(z0, 90) - np.percentile(z0, 10)) > 8.0
