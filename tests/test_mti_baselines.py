"""Tests for classical MTI, elliptic IIR, Legendre regression, and GMAP clutter filters."""

from __future__ import annotations

import numpy as np
import pytest

from weather_dsp.mti_baselines import (
    MTIFilterResult,
    apply_binomial_mti,
    apply_elliptic_iir_clutter_filter,
    apply_gmap_spectral_filter,
    apply_legendre_regression_filter,
    evaluate_clutter_suppression,
    run_all_mti_baselines,
)


PRF_HZ = 1222.8
WAVELENGTH_M = 0.107
V_A = WAVELENGTH_M * PRF_HZ / 4.0  # ~32.7099 m/s
N_PULSES = 128


def _synth_gaussian_iq(
    n_gates: int,
    n_pulses: int,
    power_lin: float,
    mean_vel_ms: float,
    sigma_v_ms: float,
    seed: int = 0,
) -> np.ndarray:
    """Self-contained Zrnić (1975) Gaussian I/Q generator (receding v > 0 -> exp(-j*4*pi*v*t/lam))."""
    rng = np.random.default_rng(seed)
    if sigma_v_ms == 0.0:
        t = np.arange(n_pulses, dtype=np.float64) / PRF_HZ
        phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_gates, 1))
        return np.sqrt(power_lin) * np.exp(
            -1j * 4.0 * np.pi * mean_vel_ms * t[np.newaxis, :] / WAVELENGTH_M + 1j * phi
        )
    v_axis = np.fft.fftfreq(n_pulses, d=1.0 / PRF_HZ) * (WAVELENGTH_M / 2.0)
    dv = (v_axis - mean_vel_ms + V_A) % (2.0 * V_A) - V_A
    psd = np.exp(-0.5 * (dv / sigma_v_ms) ** 2)
    psd /= np.sum(psd)
    z = (rng.standard_normal((n_gates, n_pulses)) + 1j * rng.standard_normal((n_gates, n_pulses))) / np.sqrt(2.0)
    # Receding v > 0 has negative frequency in FFT domain, so forward fft() synthesizes exp(-j*4*pi*v*t/lam).
    return np.fft.fft(z * np.sqrt(psd * power_lin * n_pulses), axis=-1) / np.sqrt(n_pulses)


def _synth_noise_iq(n_gates: int, n_pulses: int, noise_power_lin: float = 1.0, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sqrt(noise_power_lin / 2.0) * (
        rng.standard_normal((n_gates, n_pulses)) + 1j * rng.standard_normal((n_gates, n_pulses))
    )


def _synth_broadside_turbine_iq(n_gates: int, n_pulses: int, power_lin: float, seed: int = 7) -> np.ndarray:
    """Self-contained 3-blade broadside rotating turbine micro-Doppler test signal."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_pulses, dtype=np.float64) / PRF_HZ
    omega = 2.0 * np.pi * 14.0 / 60.0  # 14 RPM
    radii = np.linspace(5.0, 54.0, 20)
    psi_b = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    out = np.zeros((n_gates, n_pulses), dtype=np.complex128)
    for g in range(n_gates):
        phi0 = rng.uniform(0.0, 2.0 * np.pi)
        sig = np.zeros(n_pulses, dtype=np.complex128)
        for pb in psi_b:
            ang = omega * t + pb + phi0
            flash = 0.35 + 0.65 * (np.abs(np.cos(ang)) ** 4)
            r_los = radii[:, np.newaxis] * np.sin(ang)[np.newaxis, :]
            sig += np.sum(flash[np.newaxis, :] * np.exp(-1j * 4.0 * np.pi * r_los / WAVELENGTH_M), axis=0)
        sig *= np.sqrt(power_lin / max(float(np.mean(np.abs(sig) ** 2)), 1e-30))
        out[g] = sig
    return out


def test_api_contract_shapes_and_1d_promotion():
    iq_1d = _synth_gaussian_iq(1, N_PULSES, 100.0, 15.0, 1.5, seed=1)[0]
    iq_2d = _synth_gaussian_iq(12, N_PULSES, 100.0, 15.0, 1.5, seed=2)

    results_1d = run_all_mti_baselines(iq_1d, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0)
    results_2d = run_all_mti_baselines(iq_2d, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0)

    expected_keys = ["mti_2pulse", "mti_3pulse", "elliptic_iir", "legendre_reg", "gmap_spectral"]
    assert list(results_1d.keys()) == expected_keys
    assert list(results_2d.keys()) == expected_keys

    for key, res in results_2d.items():
        assert isinstance(res, MTIFilterResult)
        assert res.method == key
        assert res.iq_filtered.dtype == np.complex128
        assert res.iq_filtered.shape[0] == 12
        assert np.all(np.isfinite(res.iq_filtered))
        assert set(res.moments.keys()) == {"power_lin", "power_db", "velocity_ms", "spectrum_width_ms"}
        for m_name, m_arr in res.moments.items():
            assert m_arr.shape == (12,), f"{key}.{m_name} wrong shape"
            assert np.all(np.isfinite(m_arr)), f"{key}.{m_name} contains non-finite values"
        assert set(res.complexity.keys()) == {
            "big_o",
            "flops_per_gate",
            "memory_bytes_per_gate",
            "description",
        }
        assert res.notch_width_ms >= 0.0
        if key == "gmap_spectral":
            assert res.spectrum_filtered_lin is not None
            assert res.spectrum_filtered_lin.shape == (12, N_PULSES)
            assert res.spectrum_filtered_lin.dtype == np.float64
        else:
            assert res.spectrum_filtered_lin is None

    assert results_2d["mti_2pulse"].iq_filtered.shape == (12, N_PULSES - 1)
    assert results_2d["mti_3pulse"].iq_filtered.shape == (12, N_PULSES - 2)
    assert results_1d["legendre_reg"].iq_filtered.shape == (1, N_PULSES)

    # Exact peak-relative -3 dB notch half-widths (MTI-2: v_a/2, MTI-3: ~0.636*v_a).
    assert abs(results_2d["mti_2pulse"].notch_width_ms - V_A / 2.0) < 0.05
    assert abs(results_2d["mti_3pulse"].notch_width_ms - 20.80) < 0.1


def test_cached_legendre_faster_than_elliptic_and_gate_ca_metrics():
    import time

    wx = _synth_gaussian_iq(128, N_PULSES, 100.0, 12.0, 2.0, seed=101)
    cl = _synth_gaussian_iq(128, N_PULSES, 100.0 * 10.0 ** 5.0, 0.0, 0.37, seed=102)
    ns = _synth_noise_iq(128, N_PULSES, 1.0, seed=103)

    # Warm caches first, then verify steady-state Legendre apply < Elliptic IIR apply.
    apply_legendre_regression_filter(wx, PRF_HZ, WAVELENGTH_M)
    apply_elliptic_iir_clutter_filter(wx, PRF_HZ, WAVELENGTH_M)
    t_leg = []
    t_iir = []
    for _ in range(10):
        t0 = time.perf_counter()
        apply_legendre_regression_filter(wx, PRF_HZ, WAVELENGTH_M)
        t_leg.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        apply_elliptic_iir_clutter_filter(wx, PRF_HZ, WAVELENGTH_M)
        t_iir.append(time.perf_counter() - t0)
    assert float(np.median(t_leg)) < float(np.median(t_iir)), (
        f"legendre={np.median(t_leg)*1e3:.3f} ms vs elliptic={np.median(t_iir)*1e3:.3f} ms"
    )

    # High-CSR 50 dB single-realization GMAP stability + per-gate CA percentiles.
    m = evaluate_clutter_suppression(
        wx, cl, ns, apply_gmap_spectral_filter, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0
    )
    assert "median_gate_ca_db" in m and "p10_gate_ca_db" in m
    assert m["clutter_attenuation_db"] > 50.0, f"GMAP CSR=50 CA={m['clutter_attenuation_db']:.2f} dB"
    assert m["p10_gate_ca_db"] > 45.0, f"GMAP CSR=50 p10={m['p10_gate_ca_db']:.2f} dB"
    assert m["weather_vel_rmse_ms"] < 2.0, f"GMAP CSR=50 vrmse={m['weather_vel_rmse_ms']:.2f} m/s"


def test_zero_signal_and_short_cpi_edge_cases():
    zeros = np.zeros((4, 32), dtype=np.complex128)
    for res in run_all_mti_baselines(zeros, PRF_HZ, WAVELENGTH_M, noise_power_lin=0.0).values():
        assert np.allclose(res.iq_filtered, 0.0)
        assert np.all(np.isfinite(res.moments["power_db"]))
        assert np.allclose(res.moments["spectrum_width_ms"], 0.0)

    # Very short CPI triggers sosfilt_zi fallback cleanly in elliptic IIR.
    short_iq = _synth_gaussian_iq(3, 6, 50.0, 0.0, 0.1, seed=11)
    res_iir = apply_elliptic_iir_clutter_filter(short_iq, PRF_HZ, WAVELENGTH_M)
    assert res_iir.iq_filtered.shape == (3, 6)
    assert np.all(np.isfinite(res_iir.iq_filtered))
    assert "sosfilt_zi" in res_iir.complexity["description"]


def test_sign_convention_and_exact_dz_spectrum_width():
    # Receding target v = +18 m/s must report positive +18 m/s and approaching -18 m/s -> -18 m/s.
    iq_pos = _synth_gaussian_iq(64, N_PULSES, 100.0, 18.0, 2.0, seed=10)
    iq_neg = _synth_gaussian_iq(64, N_PULSES, 100.0, -18.0, 2.0, seed=11)

    for fn in (
        lambda x: apply_binomial_mti(x, PRF_HZ, WAVELENGTH_M, order=1),
        lambda x: apply_binomial_mti(x, PRF_HZ, WAVELENGTH_M, order=2),
        lambda x: apply_elliptic_iir_clutter_filter(x, PRF_HZ, WAVELENGTH_M),
        lambda x: apply_legendre_regression_filter(x, PRF_HZ, WAVELENGTH_M),
        lambda x: apply_gmap_spectral_filter(x, PRF_HZ, WAVELENGTH_M, noise_power_lin=0.0),
    ):
        r_pos = fn(iq_pos)
        r_neg = fn(iq_neg)
        assert abs(np.mean(r_pos.moments["velocity_ms"]) - 18.0) < 0.8, r_pos.method
        assert abs(np.mean(r_neg.moments["velocity_ms"]) + 18.0) < 0.8, r_neg.method

    # Check exact Doviak & Zrnić Eq. (6.26) factor sqrt(2)*v_a/pi (not v_a/(pi*sqrt(2))).
    r_leg = apply_legendre_regression_filter(iq_pos, PRF_HZ, WAVELENGTH_M)
    r_gmap = apply_gmap_spectral_filter(iq_pos, PRF_HZ, WAVELENGTH_M, noise_power_lin=0.0)
    assert 1.6 < float(np.mean(r_leg.moments["spectrum_width_ms"])) < 2.4
    assert 1.6 < float(np.mean(r_gmap.moments["spectrum_width_ms"])) < 2.4


def test_white_noise_power_gain_calibration():
    noise = _synth_noise_iq(200, N_PULSES, noise_power_lin=1.0, seed=42)
    results = run_all_mti_baselines(noise, PRF_HZ, WAVELENGTH_M, noise_power_lin=0.0)

    for key in ("mti_2pulse", "mti_3pulse", "legendre_reg"):
        p_out = float(np.mean(np.abs(results[key].iq_filtered) ** 2))
        gain_db = 10.0 * np.log10(p_out)
        assert abs(gain_db) < 0.35, f"{key} noise gain {gain_db:+.3f} dB"

    # Elliptic IIR and GMAP are passband-unity normalized (slight notch loss only).
    for key in ("elliptic_iir", "gmap_spectral"):
        p_out = float(np.mean(np.abs(results[key].iq_filtered) ** 2))
        gain_db = 10.0 * np.log10(p_out)
        assert -1.0 < gain_db < 0.5, f"{key} noise gain {gain_db:+.3f} dB"


def test_narrowband_dc_clutter_attenuation():
    n_gates = 128
    wx = _synth_gaussian_iq(n_gates, N_PULSES, 10.0, 18.0, 2.0, seed=1)
    # Typical WSR-88D ground clutter total width: sqrt(0.269^2 + 0.25^2) ~ 0.37 m/s.
    clutter = _synth_gaussian_iq(n_gates, N_PULSES, 10.0 * 10.0 ** 3.5, 0.0, 0.37, seed=2)
    noise = _synth_noise_iq(n_gates, N_PULSES, noise_power_lin=1.0, seed=3)

    specs = [
        (lambda x, prf, wl, **kw: apply_binomial_mti(x, prf, wl, order=1, **kw), 18.0, False),
        (lambda x, prf, wl, **kw: apply_binomial_mti(x, prf, wl, order=2, **kw), 30.0, False),
        (apply_elliptic_iir_clutter_filter, 35.0, True),
        (apply_legendre_regression_filter, 35.0, True),
        (apply_gmap_spectral_filter, 35.0, True),
    ]
    for fn, min_ca_db, check_clean_vel in specs:
        metrics = evaluate_clutter_suppression(wx, clutter, noise, fn, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0)
        assert metrics["clutter_attenuation_db"] > min_ca_db, (
            f"{metrics['method']} CA={metrics['clutter_attenuation_db']:.2f} dB <= {min_ca_db} dB"
        )
        assert metrics["improvement_factor_db"] > min_ca_db - 2.0
        assert metrics["zero_doppler_residual_db"] < -min_ca_db
        if check_clean_vel:
            assert metrics["weather_vel_rmse_ms"] < 0.8, (
                f"{metrics['method']} v_rmse={metrics['weather_vel_rmse_ms']:.3f} m/s"
            )

    # Confirm explicit fixed poly_order=3 at N=128 is narrower and weaker than CPI-scaled order.
    m_leg3 = evaluate_clutter_suppression(
        wx, clutter, noise, apply_legendre_regression_filter, PRF_HZ, WAVELENGTH_M,
        noise_power_lin=1.0, poly_order=3,
    )
    m_leg_auto = evaluate_clutter_suppression(
        wx, clutter, noise, apply_legendre_regression_filter, PRF_HZ, WAVELENGTH_M,
        noise_power_lin=1.0,
    )
    assert m_leg3["notch_width_ms"] < 1.0
    assert m_leg_auto["clutter_attenuation_db"] > m_leg3["clutter_attenuation_db"] + 25.0


def test_pure_dc_clutter_deep_suppression():
    clutter = _synth_gaussian_iq(16, N_PULSES, 1e5, 0.0, 0.0, seed=5)
    results = run_all_mti_baselines(clutter, PRF_HZ, WAVELENGTH_M, noise_power_lin=0.0)
    for key, res in results.items():
        ca_db = 10.0 * np.log10(1e5 / max(float(np.mean(np.abs(res.iq_filtered) ** 2)), 1e-30))
        assert ca_db > 50.0, f"{key} pure DC CA={ca_db:.2f} dB"


def test_passband_weather_preservation():
    n_gates = 128
    wx = _synth_gaussian_iq(n_gates, N_PULSES, 100.0, 18.0, 2.0, seed=21)
    clutter = np.zeros_like(wx)
    noise = _synth_noise_iq(n_gates, N_PULSES, noise_power_lin=1.0, seed=22)

    for fn in (
        apply_elliptic_iir_clutter_filter,
        apply_legendre_regression_filter,
        apply_gmap_spectral_filter,
    ):
        m = evaluate_clutter_suppression(wx, clutter, noise, fn, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0)
        assert abs(m["weather_power_bias_db"]) < 1.5, f"{m['method']} bias={m['weather_power_bias_db']:+.3f} dB"
        assert m["weather_vel_rmse_ms"] < 0.8, f"{m['method']} v_rmse={m['weather_vel_rmse_ms']:.3f} m/s"
        assert abs(m["weather_sw_bias_ms"]) < 0.5, f"{m['method']} sw_bias={m['weather_sw_bias_ms']:+.3f} m/s"


def test_zero_velocity_weather_gmap_advantage_over_mti3():
    n_gates = 128
    wx = _synth_gaussian_iq(n_gates, N_PULSES, 100.0, 0.0, 2.0, seed=31)
    clutter = np.zeros_like(wx)
    noise = _synth_noise_iq(n_gates, N_PULSES, noise_power_lin=1.0, seed=32)

    m_mti3 = evaluate_clutter_suppression(
        wx,
        clutter,
        noise,
        lambda x, prf, wl, **kw: apply_binomial_mti(x, prf, wl, order=2, **kw),
        PRF_HZ,
        WAVELENGTH_M,
        noise_power_lin=1.0,
    )
    m_gmap = evaluate_clutter_suppression(
        wx, clutter, noise, apply_gmap_spectral_filter, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0
    )

    assert m_gmap["weather_power_bias_db"] - m_mti3["weather_power_bias_db"] > 6.0, (
        f"GMAP={m_gmap['weather_power_bias_db']:+.2f} dB vs MTI3={m_mti3['weather_power_bias_db']:+.2f} dB"
    )
    assert abs(m_gmap["weather_power_bias_db"]) < 1.5


def test_overlapping_zero_velocity_weather_plus_clutter_gmap_reconstruction():
    n_gates = 128
    wx = _synth_gaussian_iq(n_gates, N_PULSES, 100.0, 0.0, 2.5, seed=41)
    clutter = _synth_gaussian_iq(n_gates, N_PULSES, 100.0 * 10.0 ** 2.5, 0.0, 0.37, seed=42)
    noise = _synth_noise_iq(n_gates, N_PULSES, noise_power_lin=1.0, seed=43)

    m_mti3 = evaluate_clutter_suppression(
        wx,
        clutter,
        noise,
        lambda x, prf, wl, **kw: apply_binomial_mti(x, prf, wl, order=2, **kw),
        PRF_HZ,
        WAVELENGTH_M,
        noise_power_lin=1.0,
    )
    m_gmap = evaluate_clutter_suppression(
        wx, clutter, noise, apply_gmap_spectral_filter, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0
    )

    assert m_gmap["clutter_attenuation_db"] > 35.0
    assert abs(m_gmap["weather_power_bias_db"]) < abs(m_mti3["weather_power_bias_db"]) - 3.0


def test_gmap_parseval_consistency():
    iq = _synth_gaussian_iq(16, N_PULSES, 50.0, 10.0, 1.5, seed=50) + _synth_gaussian_iq(
        16, N_PULSES, 5000.0, 0.0, 0.35, seed=51
    )
    res = apply_gmap_spectral_filter(iq, PRF_HZ, WAVELENGTH_M, noise_power_lin=0.0)
    assert res.spectrum_filtered_lin is not None
    spec_power = np.sum(res.spectrum_filtered_lin, axis=-1)
    time_power = np.mean(np.abs(res.iq_filtered) ** 2, axis=-1)
    rel_err = np.max(np.abs(spec_power - time_power) / np.maximum(spec_power, 1e-30))
    assert rel_err < 1e-12


def test_rotating_turbine_degrades_all_narrow_notch_filters():
    n_gates = 32
    wx = _synth_gaussian_iq(n_gates, N_PULSES, 10.0, 18.0, 2.0, seed=60)
    ground = _synth_gaussian_iq(n_gates, N_PULSES, 10.0 * 10.0 ** 3.5, 0.0, 0.37, seed=61)
    turbine = _synth_broadside_turbine_iq(n_gates, N_PULSES, 10.0 * 10.0 ** 3.5, seed=62)
    noise = _synth_noise_iq(n_gates, N_PULSES, noise_power_lin=1.0, seed=63)

    for fn in (
        lambda x, prf, wl, **kw: apply_binomial_mti(x, prf, wl, order=1, **kw),
        lambda x, prf, wl, **kw: apply_binomial_mti(x, prf, wl, order=2, **kw),
        apply_elliptic_iir_clutter_filter,
        apply_legendre_regression_filter,
        apply_gmap_spectral_filter,
    ):
        m_gnd = evaluate_clutter_suppression(wx, ground, noise, fn, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0)
        m_trb = evaluate_clutter_suppression(wx, turbine, noise, fn, PRF_HZ, WAVELENGTH_M, noise_power_lin=1.0)
        assert m_gnd["clutter_attenuation_db"] - m_trb["clutter_attenuation_db"] > 10.0, (
            f"{m_gnd['method']}: gnd CA={m_gnd['clutter_attenuation_db']:.1f} dB vs "
            f"turbine CA={m_trb['clutter_attenuation_db']:.1f} dB"
        )


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        apply_binomial_mti(np.zeros((2, 2, 2)), PRF_HZ, WAVELENGTH_M)
    with pytest.raises(ValueError):
        apply_binomial_mti(np.zeros((2, 16)), PRF_HZ, WAVELENGTH_M, order=0)
    with pytest.raises(ValueError):
        apply_legendre_regression_filter(np.zeros((2, 8)), PRF_HZ, WAVELENGTH_M, poly_order=8)
    with pytest.raises(ValueError):
        apply_gmap_spectral_filter(np.zeros((2, 32)), PRF_HZ, WAVELENGTH_M, window="unknown")
    with pytest.raises(ValueError):
        evaluate_clutter_suppression(
            np.zeros((2, 32)),
            np.zeros((3, 32)),
            np.zeros((2, 32)),
            apply_legendre_regression_filter,
            PRF_HZ,
            WAVELENGTH_M,
        )
