"""Independent first-principles verification & falsification oracle for coherent
S-band WSR-88D clutter modulation, classical MTI/IIR/Legendre/GMAP baselines,
and real NEXRAD Level-II KDDC (2016-05-24 23:28:40Z) statistical validation.

INDEPENDENCE CONTRACT:
- Every physical formula, spectral moment estimator, window sidelobe bound,
  micro-Doppler kinematic check, and raw NEXRAD Level-II / USGS USWTDB reader
  in this module is derived independently from first principles.
- Imports of ``weather_dsp.clutter_modulation`` and ``weather_dsp.mti_baselines``
  are strictly lazy (inside audit functions) so the oracle's own self-tests
  run standalone and zero internals are shared or copied.
- Hard physics invariants report ``PASS`` / ``FAIL``; empirical sim-to-real
  KDDC comparisons distinguish qualitative physical separation (``PASS`` /
  ``FAIL``) from quantitative distribution divergence (``PASS`` /
  ``DIAGNOSTIC_DIVERGENCE``) so real gaps surface honestly with exact numbers.

Strictly offline: never accesses network, JTAG, UART, Vivado, or FPGA hardware.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal, stats

# ---------------------------------------------------------------------------
# Repository paths & canonical KDDC / WSR-88D constants (from first principles)
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KDDC_RAW_PATH = _REPO_ROOT / "data" / "raw" / "KDDC20160524_232840_V06.gz"
DEFAULT_KDDC_TURBINES_PATH = _REPO_ROOT / "data" / "external" / "usgs_kddc_turbines_le2016.json"

# Canonical radar-centered Cartesian (x=East, y=North, km) ROIs for KDDC
# 2016-05-24 23:28:40Z (matches verified Kansas wind-farm & supercell boxes).
KDDC_WIND_FARM_ROIS: dict[str, tuple[float, float, float, float]] = {
    "WF1_Cimarron_East_WNW": (-32.0, -22.0, 8.5, 16.0),
    "WF2_Cimarron_West_WNW": (-41.5, -32.0, 8.5, 20.5),
    "WF3_Ensign_WSW": (-36.0, -21.0, -19.0, -12.0),
    "WF4_Spearville_ENE": (15.5, 26.0, 4.5, 15.0),
    "WF5_Bucklin_SE_Embedded": (42.5, 49.0, -30.5, -25.0),
}
KDDC_SUPERCELL_ROI: tuple[float, float, float, float] = (-22.0, 10.0, -16.0, 6.0)

# Theoretical peak sidelobe levels (dB relative to mainlobe peak) for standard
# spectral analysis windows (Harris 1978).
THEORETICAL_WINDOW_PSL_DB: dict[str, float] = {
    "rect": -13.26,
    "hann": -31.47,
    "blackman": -58.11,
    "blackman_harris": -92.01,
}


# ---------------------------------------------------------------------------
# JSON & check record helpers
# ---------------------------------------------------------------------------
def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and non-finite floats to JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    return obj


def _make_check(
    check_id: str,
    category: str,
    status: str,
    measured: Any,
    expected_or_bound: Any,
    margin: Any,
    detail: str,
) -> dict[str, Any]:
    if status not in ("PASS", "FAIL", "DIAGNOSTIC_DIVERGENCE"):
        raise ValueError(f"Invalid check status: {status}")
    return {
        "id": check_id,
        "category": category,
        "status": status,
        "measured": _to_json_safe(measured),
        "expected_or_bound": _to_json_safe(expected_or_bound),
        "margin": _to_json_safe(margin),
        "detail": detail,
    }


def _summarize_audit(
    checks: list[dict[str, Any]],
    kddc_comparison: dict[str, Any] | None = None,
    honest_failure_modes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    n_passed = sum(1 for c in checks if c["status"] == "PASS")
    n_failed = sum(1 for c in checks if c["status"] == "FAIL")
    n_diagnostic = sum(1 for c in checks if c["status"] == "DIAGNOSTIC_DIVERGENCE")
    return {
        "overall_physics_pass": n_failed == 0,
        "n_passed": int(n_passed),
        "n_failed": int(n_failed),
        "n_diagnostic": int(n_diagnostic),
        "checks": checks,
        "kddc_comparison": _to_json_safe(kddc_comparison or {}),
        "honest_failure_modes": _to_json_safe(honest_failure_modes or []),
    }


# ---------------------------------------------------------------------------
# Independent first-principles radar physics & moment estimators
# ---------------------------------------------------------------------------
def ref_nyquist_velocity_ms(wavelength_m: float, prf_hz: float) -> float:
    """Unambiguous Doppler velocity v_a = lambda * PRF / 4 (m/s)."""
    return 0.25 * float(wavelength_m) * float(prf_hz)


def ref_sigma_v_scan_ms(
    scan_rate_deg_s: float,
    wavelength_m: float,
    beamwidth_deg: float,
    distributed: bool = False,
) -> float:
    """Antenna-scanning Doppler spectral width (Doviak & Zrnić 1993).

    Point target (two-way Gaussian beam):
        sigma_v_scan = (omega_rad * lambda * sqrt(ln 2)) / (2 * pi * theta_B_rad)
    Distributed scatterers divide by sqrt(2).
    """
    omega_rad = math.radians(float(scan_rate_deg_s))
    theta_b_rad = math.radians(float(beamwidth_deg))
    sigma_point = (omega_rad * float(wavelength_m) * math.sqrt(math.log(2.0))) / (
        2.0 * math.pi * theta_b_rad
    )
    return sigma_point / math.sqrt(2.0) if distributed else sigma_point


def ref_window_norm(name: str, n: int) -> np.ndarray:
    """Unit-mean-square analysis window w_norm = w / sqrt(mean(w^2))."""
    if name == "rect":
        w = np.ones(n, dtype=np.float64)
    elif name == "hann":
        w = signal.windows.hann(n, sym=False).astype(np.float64)
    elif name == "blackman":
        w = signal.windows.blackman(n, sym=False).astype(np.float64)
    elif name == "blackman_harris":
        w = signal.windows.blackmanharris(n, sym=False).astype(np.float64)
    else:
        raise ValueError(f"Unsupported window: {name}")
    return w / math.sqrt(float(np.mean(w * w)))


def ref_doppler_psd(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    window: str = "rect",
) -> tuple[np.ndarray, np.ndarray]:
    """Independent Parseval-normalized Doppler PSD on strictly ascending vel_axis_ms.

    Meteorological sign convention: receding target (v > 0) has baseband phase
    exp(-j * 4*pi*v*t / lambda) -> negative standard DFT frequency -> negated
    velocity axis maps negative DFT frequency to positive +v!
    Wait: check carefully!
      x[n] = exp(-j * 2*pi * f_d * n / PRF), where f_d = 2*v / lambda.
      DFT: X[k] = sum_n x[n] exp(-j * 2*pi*k*n / N) peaks when k/N = -f_d / PRF.
      Therefore v(k) = -(k/N) * PRF * (lambda / 2) puts receding v > 0 at +v!
    """
    arr = np.atleast_2d(np.asarray(iq, dtype=np.complex128))
    n = arr.shape[-1]
    w_norm = ref_window_norm(window, n)
    spec = np.fft.fft(arr * w_norm[None, :], axis=-1) / math.sqrt(float(n))
    psd = np.abs(spec) ** 2
    freqs = np.fft.fftfreq(n, d=1.0 / float(prf_hz))
    # Map negative DFT frequency to positive receding velocity
    vel = -freqs * (0.5 * float(wavelength_m))
    order = np.argsort(vel)
    return vel[order], psd[:, order]


def ref_pulse_pair_moments(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    noise_power_lin: float = 0.0,
) -> dict[str, np.ndarray]:
    """Independent Doviak & Zrnić (1993) Eq. (6.26) lag-0/lag-1 pulse-pair estimator.

    For Gaussian PSD with width sigma_v:
        |R(Ts)| / S = exp(-8 * pi^2 * sigma_v^2 * Ts^2 / lambda^2)
                    = exp(-pi^2 * sigma_v^2 / (2 * v_a^2))
        => sigma_v = (sqrt(2) * v_a / pi) * sqrt(max(ln(S / |R1|), 0))
    """
    arr = np.atleast_2d(np.asarray(iq, dtype=np.complex128))
    v_a = ref_nyquist_velocity_ms(wavelength_m, prf_hz)
    r0 = np.mean(np.abs(arr) ** 2, axis=-1)
    r1 = np.mean(np.conj(arr[:, :-1]) * arr[:, 1:], axis=-1)
    sig_pow = np.maximum(r0 - float(noise_power_lin), 1e-30)
    vel = -(v_a / math.pi) * np.angle(r1)
    ratio = np.maximum(sig_pow / np.maximum(np.abs(r1), 1e-30), 1.0)
    sw = (math.sqrt(2.0) * v_a / math.pi) * np.sqrt(np.log(ratio))
    return {
        "r0": r0,
        "r1": r1,
        "power_lin": sig_pow,
        "power_db": 10.0 * np.log10(np.maximum(sig_pow, 1e-30)),
        "velocity_ms": vel,
        "spectrum_width_ms": sw,
    }


def ref_periodogram_second_moment(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    window: str = "rect",
) -> tuple[float, float]:
    """Independent ensemble periodogram circular mean velocity & 2nd central moment (m/s)."""
    vel_axis, psd = ref_doppler_psd(iq, prf_hz, wavelength_m, window=window)
    p_avg = np.mean(psd, axis=0)
    total = float(np.sum(p_avg))
    if total <= 0.0:
        return 0.0, 0.0
    v_a = ref_nyquist_velocity_ms(wavelength_m, prf_hz)
    period = 2.0 * v_a
    # Circular centering around spectral peak avoids wrap-around distortion
    v_peak = float(vel_axis[int(np.argmax(p_avg))])
    dv = ((vel_axis - v_peak + v_a) % period) - v_a
    w = p_avg / total
    dv_mean = float(np.sum(w * dv))
    v_mean = ((v_peak + dv_mean + v_a) % period) - v_a
    dv_c = ((vel_axis - v_mean + v_a) % period) - v_a
    var = float(np.sum(w * (dv_c ** 2)))
    return float(v_mean), math.sqrt(max(var, 0.0))


def ref_ensemble_pulse_pair_width(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    noise_power_lin: float = 0.0,
) -> tuple[float, float]:
    """Ensemble-averaged matched-endpoint lag-1 pulse-pair mean velocity and width (m/s).

    Uses matched endpoints ``r0 = 0.5 * (mean(|s[:-1]|^2) + mean(|s[1:]|^2))`` to
    eliminate finite-slice boundary variance on narrowband clutter (where
    ``1 - |r1|/r0 ~ 1e-3``).
    """
    arr = np.atleast_2d(np.asarray(iq, dtype=np.complex128))
    v_a = ref_nyquist_velocity_ms(wavelength_m, prf_hz)
    r0 = 0.5 * float(np.mean(np.abs(arr[:, :-1]) ** 2) + np.mean(np.abs(arr[:, 1:]) ** 2))
    r1 = complex(np.mean(np.conj(arr[:, :-1]) * arr[:, 1:]))
    sig_pow = max(r0 - float(noise_power_lin), 1e-30)
    v_mean = -(v_a / math.pi) * math.atan2(r1.imag, r1.real)
    ratio = max(sig_pow / max(abs(r1), 1e-30), 1.0)
    sw = (math.sqrt(2.0) * v_a / math.pi) * math.sqrt(math.log(ratio))
    return float(v_mean), float(sw)


def _ref_synthesize_periodic_gaussian(
    n_gates: int,
    n_pulses: int,
    prf_hz: float,
    wavelength_m: float,
    power_lin: float,
    mean_vel_ms: float,
    sigma_v_ms: float,
    seed: int = 0,
) -> np.ndarray:
    """Minimal independent Zrnić (1975) Gaussian I/Q generator for oracle self-tests only."""
    rng = np.random.default_rng(seed)
    if sigma_v_ms <= 0.0:
        t = np.arange(n_pulses, dtype=np.float64) / float(prf_hz)
        phi0 = rng.uniform(0.0, 2.0 * math.pi, size=(n_gates, 1))
        return math.sqrt(power_lin) * np.exp(
            -1j * (4.0 * math.pi * mean_vel_ms * t[None, :] / float(wavelength_m)) + 1j * phi0
        )
    v_a = ref_nyquist_velocity_ms(wavelength_m, prf_hz)
    freqs = np.fft.fftfreq(n_pulses, d=1.0 / float(prf_hz))
    vel = -freqs * (0.5 * float(wavelength_m))
    dv = ((vel - mean_vel_ms + v_a) % (2.0 * v_a)) - v_a
    psd = np.exp(-0.5 * (dv / sigma_v_ms) ** 2)
    psd /= np.sum(psd)
    z = (
        rng.standard_normal((n_gates, n_pulses))
        + 1j * rng.standard_normal((n_gates, n_pulses))
    ) / math.sqrt(2.0)
    amp = np.sqrt(power_lin * n_pulses * psd)[None, :]
    return np.fft.ifft(z * amp, axis=-1) * math.sqrt(float(n_pulses))


# ---------------------------------------------------------------------------
# Independent raw KDDC NEXRAD Level-II & USGS USWTDB reader and moments
# ---------------------------------------------------------------------------
def _compute_moments_dict(values: np.ndarray, is_velocity: bool = False) -> dict[str, Any]:
    """Compute robust summary & higher-order statistical moments on finite values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "iqr": None,
            "skewness": None,
            "kurtosis": None,
            "p10": None,
            "p90": None,
            "zero_doppler_frac_2ms": None,
        }
    p10, p25, p50, p75, p90 = np.percentile(arr, [10.0, 25.0, 50.0, 75.0, 90.0])
    std = float(np.std(arr))
    if std > 1e-12 and n >= 4:
        skew = float(stats.skew(arr, bias=False))
        kurt = float(stats.kurtosis(arr, fisher=True, bias=False))
    else:
        skew = 0.0
        kurt = 0.0
    zero_frac = float(np.mean(np.abs(arr) <= 2.0)) if is_velocity else None
    return _to_json_safe(
        {
            "n": n,
            "mean": float(np.mean(arr)),
            "median": float(p50),
            "std": std,
            "iqr": float(p75 - p25),
            "skewness": skew,
            "kurtosis": kurt,
            "p10": float(p10),
            "p90": float(p90),
            "zero_doppler_frac_2ms": zero_frac,
        }
    )


def _read_kddc_raw_independent(
    raw_path: Path = DEFAULT_KDDC_RAW_PATH,
    turbines_path: Path = DEFAULT_KDDC_TURBINES_PATH,
    max_range_km: float = 128.0,
) -> dict[str, Any]:
    """Read raw NEXRAD Level-II KDDC archive + USGS turbines independently via Py-ART."""
    import pyart  # local import keeps lightweight self-tests fast

    radar = pyart.io.read_nexrad_archive(str(raw_path))
    # Verify split-cut structure independently: sw=0 surveillance, sw=1 Doppler
    surv_idx, dopp_idx = 0, 1
    az_s = np.asarray(radar.get_azimuth(surv_idx), dtype=np.float64) % 360.0
    az_d = np.asarray(radar.get_azimuth(dopp_idx), dtype=np.float64) % 360.0
    o_s = np.argsort(az_s)
    o_d = np.argsort(az_d)
    az_s_sorted = az_s[o_s]
    az_d_sorted = az_d[o_d]

    rng_km_full = np.asarray(radar.range["data"], dtype=np.float64) / 1000.0
    r_mask = rng_km_full <= float(max_range_km)
    rng_km = rng_km_full[r_mask]

    elev_deg = float(np.median(radar.get_elevation(surv_idx)))
    t_surv = np.asarray(radar.time["data"][radar.get_slice(surv_idx)], dtype=np.float64)
    t_dopp = np.asarray(radar.time["data"][radar.get_slice(dopp_idx)], dtype=np.float64)
    split_cut_offset_s = float(np.mean(t_dopp) - np.mean(t_surv))

    # Align Doppler cut onto surveillance azimuths via circular nearest neighbor
    diff = np.abs(az_s_sorted[:, None] - az_d_sorted[None, :])
    diff = np.minimum(diff, 360.0 - diff)
    nearest = np.argmin(diff, axis=1)

    z = radar.get_field(surv_idx, "reflectivity")[o_s][:, r_mask]
    rho = radar.get_field(surv_idx, "cross_correlation_ratio")[o_s][:, r_mask]
    v = radar.get_field(dopp_idx, "velocity")[o_d][:, r_mask][nearest]
    sw = radar.get_field(dopp_idx, "spectrum_width")[o_d][:, r_mask][nearest]

    az_rad = np.deg2rad(az_s_sorted)[:, None]
    cos_e = math.cos(math.radians(elev_deg))
    x_km = rng_km[None, :] * cos_e * np.sin(az_rad)
    y_km = rng_km[None, :] * cos_e * np.cos(az_rad)

    nyq = radar.get_nyquist_vel(dopp_idx)
    nyq_ms = float(np.median(nyq)) if nyq is not None else float("nan")

    turbines = json.loads(Path(turbines_path).read_text())

    return {
        "azimuth_deg": az_s_sorted,
        "range_km": rng_km,
        "x_km": x_km,
        "y_km": y_km,
        "elevation_deg": elev_deg,
        "split_cut_offset_s": split_cut_offset_s,
        "nyquist_velocity_ms": nyq_ms,
        "reflectivity_dbz": z,
        "velocity_ms": v,
        "spectrum_width_ms": sw,
        "rho_hv": rho,
        "turbines": turbines,
    }


def _extract_roi_masks(x_km: np.ndarray, y_km: np.ndarray) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {}
    all_wf = np.zeros(x_km.shape, dtype=bool)
    for name, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
        m = (x_km >= x0) & (x_km <= x1) & (y_km >= y0) & (y_km <= y1)
        masks[name] = m
        all_wf |= m
    masks["All_WF_Combined"] = all_wf
    sx0, sx1, sy0, sy1 = KDDC_SUPERCELL_ROI
    masks["Central_Tornadic_Supercell"] = (
        (x_km >= sx0) & (x_km <= sx1) & (y_km >= sy0) & (y_km <= sy1)
    )
    return masks


def _masked_values(arr: Any, mask: np.ndarray) -> np.ndarray:
    sub = arr[mask]
    if np.ma.isMaskedArray(sub):
        vals = np.ma.compressed(sub).astype(np.float64)
    else:
        vals = np.asarray(sub, dtype=np.float64).ravel()
    return vals[np.isfinite(vals)]


def compute_kddc_empirical_moments_independent(
    raw_path: Path = DEFAULT_KDDC_RAW_PATH,
    turbines_path: Path = DEFAULT_KDDC_TURBINES_PATH,
    max_range_km: float = 128.0,
) -> dict[str, Any]:
    """Compute independent empirical moments for KDDC WF1..WF5, All_WF_Combined, and supercell."""
    raw = _read_kddc_raw_independent(raw_path, turbines_path, max_range_km=max_range_km)
    masks = _extract_roi_masks(raw["x_km"], raw["y_km"])
    regions: dict[str, Any] = {}
    for name, mask in masks.items():
        regions[name] = {
            "total_gates": int(np.sum(mask)),
            "reflectivity_dbz": _compute_moments_dict(_masked_values(raw["reflectivity_dbz"], mask)),
            "velocity_ms": _compute_moments_dict(
                _masked_values(raw["velocity_ms"], mask), is_velocity=True
            ),
            "spectrum_width_ms": _compute_moments_dict(_masked_values(raw["spectrum_width_ms"], mask)),
            "rho_hv": _compute_moments_dict(_masked_values(raw["rho_hv"], mask)),
        }
    return _to_json_safe(
        {
            "elevation_deg": raw["elevation_deg"],
            "nyquist_velocity_ms": raw["nyquist_velocity_ms"],
            "split_cut_offset_s": raw["split_cut_offset_s"],
            "n_turbines_le2016": len(raw["turbines"]),
            "regions": regions,
        }
    )


# ---------------------------------------------------------------------------
# Individual Audit Checks (1..6)
# ---------------------------------------------------------------------------
def _audit_parseval_and_sign(cm: Any, cfg: Any, seed: int) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    n_gates, n_pulses = 16, 256
    range_km = np.linspace(10.0, 14.0, n_gates)
    iq = cm.synthesize_gaussian_iq(
        n_pulses=n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=4.0,
        mean_vel_ms=12.5,
        sigma_v_ms=1.5,
        n_gates=n_gates,
        seed=seed,
    )
    time_energy = np.sum(np.abs(iq) ** 2, axis=-1)

    # 1a. Rectangular RDM Parseval energy conservation
    rdm_rect = cm.compute_rdm(iq, cfg.prf_hz, cfg.wavelength_m, range_km, window="rect")
    freq_energy_rect = np.sum(rdm_rect["rdm_lin"], axis=-1)
    rel_err_rect = float(np.max(np.abs(freq_energy_rect - time_energy) / time_energy))
    tol = 1e-10
    checks.append(
        _make_check(
            check_id="parseval_rect_energy",
            category="physics_invariant",
            status="PASS" if rel_err_rect < tol else "FAIL",
            measured=rel_err_rect,
            expected_or_bound=f"< {tol:.1e}",
            margin=tol - rel_err_rect,
            detail=f"Max relative Parseval error across {n_gates} gates (rect): {rel_err_rect:.3e}.",
        )
    )

    # 1b. Windowed Parseval energy conservation against independently built w_norm
    win_errs: dict[str, float] = {}
    for wname in ("hann", "blackman", "blackman_harris"):
        rdm_w = cm.compute_rdm(iq, cfg.prf_hz, cfg.wavelength_m, range_km, window=wname)
        w_norm = ref_window_norm(wname, n_pulses)
        t_eng_w = np.sum(np.abs(iq * w_norm[None, :]) ** 2, axis=-1)
        f_eng_w = np.sum(rdm_w["rdm_lin"], axis=-1)
        win_errs[wname] = float(np.max(np.abs(f_eng_w - t_eng_w) / t_eng_w))
    max_win_err = max(win_errs.values())
    checks.append(
        _make_check(
            check_id="parseval_windowed_energy",
            category="physics_invariant",
            status="PASS" if max_win_err < tol else "FAIL",
            measured=win_errs,
            expected_or_bound=f"max < {tol:.1e}",
            margin=tol - max_win_err,
            detail=f"Max relative windowed Parseval error: {max_win_err:.3e} across hann/blackman/blackman_harris.",
        )
    )

    # 1c. Independent meteorological sign-convention check (receding +12.5 m/s)
    v_axis = np.asarray(rdm_rect["vel_axis_ms"], dtype=np.float64)
    ascending = bool(np.all(np.diff(v_axis) > 0.0))
    peak_vel = float(v_axis[int(np.argmax(np.mean(rdm_rect["rdm_lin"], axis=0)))])
    pp_ind = ref_pulse_pair_moments(iq, cfg.prf_hz, cfg.wavelength_m)
    pp_mod = cm.estimate_moments_pulse_pair(iq, cfg.prf_hz, cfg.wavelength_m)
    v_pp_ind = float(np.mean(pp_ind["velocity_ms"]))
    v_pp_mod = float(np.mean(pp_mod["velocity_ms"]))
    sw_pp_ind = float(np.mean(pp_ind["spectrum_width_ms"]))
    sw_pp_mod = float(np.mean(pp_mod["spectrum_width_ms"]))
    sign_ok = (
        ascending
        and abs(peak_vel - 12.5) < 1.0
        and abs(v_pp_mod - 12.5) < 1.0
        and abs(v_pp_mod - v_pp_ind) < 1e-6
        and abs(sw_pp_mod - sw_pp_ind) < 0.05
    )
    checks.append(
        _make_check(
            check_id="sign_convention_and_pulse_pair_parity",
            category="physics_invariant",
            status="PASS" if sign_ok else "FAIL",
            measured={
                "vel_axis_ascending": ascending,
                "rdm_peak_vel_ms": peak_vel,
                "pp_vel_module_ms": v_pp_mod,
                "pp_vel_oracle_ms": v_pp_ind,
                "pp_sw_module_ms": sw_pp_mod,
                "pp_sw_oracle_ms": sw_pp_ind,
            },
            expected_or_bound="v_peak ~ +12.5 m/s, sw_mod == sw_oracle (D&Z Eq. 6.26)",
            margin=abs(sw_pp_mod - sw_pp_ind),
            detail=(
                f"Receding v=+12.5 m/s -> RDM peak {peak_vel:.2f} m/s, "
                f"module PP v={v_pp_mod:.2f} (oracle {v_pp_ind:.2f}), "
                f"module PP SW={sw_pp_mod:.3f} (oracle {sw_pp_ind:.3f} m/s)."
            ),
        )
    )
    return checks


def _audit_clutter_spectral_width(cm: Any, cfg: Any, seed: int) -> list[dict[str, Any]]:
    sigma_scan_ref = ref_sigma_v_scan_ms(
        cfg.scan_rate_deg_s, cfg.wavelength_m, cfg.beamwidth_deg, distributed=False
    )
    n_gates, n_pulses = 256, 256
    cfg_w = cm.RadarCoherentConfig(
        wavelength_m=cfg.wavelength_m,
        prf_hz=cfg.prf_hz,
        n_pulses=n_pulses,
        beamwidth_deg=cfg.beamwidth_deg,
        scan_rate_deg_s=cfg.scan_rate_deg_s,
        range_spacing_m=cfg.range_spacing_m,
    )
    cfg_scan_err = abs(cfg_w.sigma_v_scan_ms - sigma_scan_ref) / sigma_scan_ref
    sig_ints = (0.1, 0.3, 0.8, 1.5)
    results: dict[str, Any] = {}
    max_rel_err = cfg_scan_err
    for idx, s_int in enumerate(sig_ints):
        expected = math.hypot(sigma_scan_ref, s_int)
        iq = cm.synthesize_ground_clutter_iq(
            cfg_w,
            power_lin=1.0,
            sigma_v_int_ms=s_int,
            n_gates=n_gates,
            seed=seed + 10 + idx,
        )
        _, sw_psd = ref_periodogram_second_moment(iq, cfg.prf_hz, cfg.wavelength_m, window="rect")
        _, sw_pp = ref_ensemble_pulse_pair_width(iq, cfg.prf_hz, cfg.wavelength_m)
        err_psd = abs(sw_psd - expected) / expected
        err_pp = abs(sw_pp - expected) / expected
        max_rel_err = max(max_rel_err, err_psd, err_pp)
        results[f"sigma_int_{s_int:.1f}"] = {
            "expected_ms": expected,
            "periodogram_ms": sw_psd,
            "pulse_pair_ms": sw_pp,
            "rel_err_periodogram": err_psd,
            "rel_err_pulse_pair": err_pp,
        }
    tol = 0.10
    return [
        _make_check(
            check_id="clutter_spectral_width_dual_estimator",
            category="physics_invariant",
            status="PASS" if max_rel_err <= tol else "FAIL",
            measured={
                "sigma_v_scan_oracle_ms": sigma_scan_ref,
                "sigma_v_scan_config_ms": float(cfg_w.sigma_v_scan_ms),
                "cfg_scan_rel_err": cfg_scan_err,
                "cases": results,
                "max_rel_err": max_rel_err,
            },
            expected_or_bound=f"max_rel_err <= {tol:.2f}",
            margin=tol - max_rel_err,
            detail=(
                f"Verified sigma_v_tot = sqrt(sigma_v_scan^2 + sigma_v_int^2) "
                f"(sigma_v_scan={sigma_scan_ref:.4f} m/s) across {list(sig_ints)} m/s "
                f"via periodogram 2nd moment + lag-1 pulse-pair; max rel err = {100.0 * max_rel_err:.2f}%."
            ),
        )
    ]


def _audit_zero_doppler_leakage(cm: Any, cfg: Any, seed: int) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    n_pulses = 256
    n_gates = 64
    v_a = ref_nyquist_velocity_ms(cfg.wavelength_m, cfg.prf_hz)
    dv_bin = (2.0 * v_a) / float(n_pulses)
    range_km = np.linspace(10.0, 10.0 + 0.25 * (n_gates - 1), n_gates)
    windows = ("rect", "hann", "blackman", "blackman_harris")
    csr_lin = 10.0 ** (50.0 / 10.0)  # 50 dB CSR

    # Probe 1: Stationary tower clutter (sigma_v=0.0) with half-bin offset to avoid
    # exact-integer-DFT-bin zero-leakage illusion.
    iq_tone = cm.synthesize_gaussian_iq(
        n_pulses=n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=csr_lin,
        mean_vel_ms=0.5 * dv_bin,
        sigma_v_ms=0.0,
        n_gates=1,
        seed=seed + 100,
    )
    # Probe 2: Realistic non-periodic scanning clutter (sigma_v=0.27 m/s) generated on
    # a 4x longer CPI and sliced to n_pulses (prevents exact periodic-wrap nulls!).
    iq_long = cm.synthesize_gaussian_iq(
        n_pulses=4 * n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=csr_lin,
        mean_vel_ms=0.0,
        sigma_v_ms=0.27,
        n_gates=n_gates,
        seed=seed + 101,
    )
    iq_nonper = iq_long[:, :n_pulses]

    for label, iq_probe, r_km in (
        ("zero_doppler_leakage_sigma0_halfbin", iq_tone, np.array([10.0])),
        ("zero_doppler_leakage_sigma027_nonperiodic", iq_nonper, range_km),
    ):
        far_max_db: dict[str, float] = {}
        for wname in windows:
            rdm = cm.compute_rdm(iq_probe, cfg.prf_hz, cfg.wavelength_m, r_km, window=wname)
            v_ax = np.asarray(rdm["vel_axis_ms"], dtype=np.float64)
            p_avg = np.mean(rdm["rdm_lin"], axis=0)
            p_rel_db = 10.0 * np.log10(np.maximum(p_avg / np.max(p_avg), 1e-30))
            far_mask = (np.abs(v_ax) >= 10.0) & (np.abs(v_ax) <= 25.0)
            far_max_db[wname] = float(np.max(p_rel_db[far_mask]))

        strict_mono = (
            far_max_db["rect"]
            > far_max_db["hann"]
            > far_max_db["blackman"]
            > far_max_db["blackman_harris"]
        )
        rect_leaks = far_max_db["rect"] > -45.0
        bh_clean = far_max_db["blackman_harris"] < -80.0
        ok = strict_mono and rect_leaks and bh_clean
        checks.append(
            _make_check(
                check_id=label,
                category="zero_doppler_leakage",
                status="PASS" if ok else "FAIL",
                measured=far_max_db,
                expected_or_bound="rect > hann > blackman > blackman_harris; rect > -45 dB, BH < -80 dB",
                margin={
                    "rect_minus_bh_db": far_max_db["rect"] - far_max_db["blackman_harris"],
                    "bh_headroom_below_neg80_db": -80.0 - far_max_db["blackman_harris"],
                    "rect_above_neg45_db": far_max_db["rect"] - (-45.0),
                },
                detail=(
                    f"Far-out floor |v| in [10, 25] m/s rel. peak at 50 dB CSR: "
                    f"rect={far_max_db['rect']:.1f}, hann={far_max_db['hann']:.1f}, "
                    f"blackman={far_max_db['blackman']:.1f}, BH={far_max_db['blackman_harris']:.1f} dB."
                ),
            )
        )

    # Also verify exact zero-padded window peak sidelobe levels independently
    n_zpad = 16384
    measured_psl: dict[str, float] = {}
    psl_ok = True
    for wname, theo_db in THEORETICAL_WINDOW_PSL_DB.items():
        w = ref_window_norm(wname, 256)
        spec = np.abs(np.fft.fftshift(np.fft.fft(w, n=n_zpad))) ** 2
        spec_db = 10.0 * np.log10(np.maximum(spec / np.max(spec), 1e-30))
        # Find local maxima outside mainlobe (peaks excluding global center peak)
        peaks, _ = signal.find_peaks(spec_db)
        center = n_zpad // 2
        side_peaks = peaks[np.abs(peaks - center) > 64]
        psl = float(np.max(spec_db[side_peaks]))
        measured_psl[wname] = psl
        if abs(psl - theo_db) > 1.5:
            psl_ok = False
    checks.append(
        _make_check(
            check_id="window_theoretical_psl_bounds",
            category="zero_doppler_leakage",
            status="PASS" if psl_ok else "FAIL",
            measured=measured_psl,
            expected_or_bound=THEORETICAL_WINDOW_PSL_DB,
            margin={k: round(abs(measured_psl[k] - THEORETICAL_WINDOW_PSL_DB[k]), 3) for k in measured_psl},
            detail="Zero-padded window impulse peak sidelobe levels verified against Harris (1978).",
        )
    )
    return checks


def _audit_turbine_micro_doppler(cm: Any, cfg: Any, seed: int) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    v_a = ref_nyquist_velocity_ms(cfg.wavelength_m, cfg.prf_hz)
    n_pulses = 256
    cfg_t = cm.RadarCoherentConfig(
        wavelength_m=cfg.wavelength_m,
        prf_hz=cfg.prf_hz,
        n_pulses=n_pulses,
        beamwidth_deg=cfg.beamwidth_deg,
        scan_rate_deg_s=cfg.scan_rate_deg_s,
        range_spacing_m=cfg.range_spacing_m,
    )

    # 4a. Face-on (yaw = 0 deg): blade Doppler energy stays at DC (|v| <= 1 m/s > 98%)
    turb_face = cm.TurbineParams(rotor_radius_m=54.0, n_blades=3, rpm=14.0, yaw_deg=0.0, tower_rcs_ratio=0.55)
    out_face = cm.synthesize_turbine_iq(cfg_t, turb_face, total_power_lin=100.0, seed=seed + 200)
    v_ax, psd_face = ref_doppler_psd(out_face["iq_blade"], cfg.prf_hz, cfg.wavelength_m, window="hann")
    dc_frac = float(np.sum(psd_face[0, np.abs(v_ax) <= 1.0]) / np.maximum(np.sum(psd_face[0]), 1e-30))
    checks.append(
        _make_check(
            check_id="turbine_face_on_dc_concentration",
            category="physics_invariant",
            status="PASS" if dc_frac > 0.98 else "FAIL",
            measured=dc_frac,
            expected_or_bound="> 0.98 within |v| <= 1.0 m/s",
            margin=dc_frac - 0.98,
            detail=f"Face-on (yaw=0 deg) blade spectral energy within |v| <= 1 m/s: {100.0 * dc_frac:.2f}%.",
        )
    )

    # 4b. Low-RPM unaliased (rpm=3, yaw=90 -> v_tip = 16.96 m/s < v_a)
    turb_low = cm.TurbineParams(rotor_radius_m=54.0, n_blades=3, rpm=3.0, yaw_deg=90.0, tower_rcs_ratio=0.55)
    v_tip_low = (2.0 * math.pi * 3.0 / 60.0) * 54.0 * 1.0
    out_low = cm.synthesize_turbine_iq(cfg_t, turb_low, total_power_lin=100.0, seed=seed + 201)
    v_ax_l, psd_low = ref_doppler_psd(out_low["iq_blade"], cfg.prf_hz, cfg.wavelength_m, window="hann")
    bound_v = v_tip_low * 1.15
    in_band_frac = float(np.sum(psd_low[0, np.abs(v_ax_l) <= bound_v]) / np.maximum(np.sum(psd_low[0]), 1e-30))
    checks.append(
        _make_check(
            check_id="turbine_unaliased_blade_tip_bound",
            category="physics_invariant",
            status="PASS" if in_band_frac >= 0.98 else "FAIL",
            measured={"in_band_frac": in_band_frac, "v_tip_expected_ms": v_tip_low, "bound_ms": bound_v},
            expected_or_bound=">= 0.98 within |v| <= 1.15 * v_tip",
            margin=in_band_frac - 0.98,
            detail=(
                f"Low-RPM broadside (rpm=3, v_tip={v_tip_low:.2f} m/s < v_a={v_a:.2f} m/s): "
                f"{100.0 * in_band_frac:.2f}% of blade power inside +/-{bound_v:.2f} m/s."
            ),
        )
    )

    # 4c. Operational broadside (rpm=14, yaw=90 -> v_tip = 79.17 m/s > v_a): aliased SW > 4.0 m/s
    turb_op = cm.TurbineParams(rotor_radius_m=54.0, n_blades=3, rpm=14.0, yaw_deg=90.0, tower_rcs_ratio=0.55)
    v_tip_op = (2.0 * math.pi * 14.0 / 60.0) * 54.0
    out_op = cm.synthesize_turbine_iq(cfg_t, turb_op, total_power_lin=100.0, seed=seed + 202)
    pp_blade = ref_pulse_pair_moments(out_op["iq_blade"], cfg.prf_hz, cfg.wavelength_m)
    pp_total = ref_pulse_pair_moments(out_op["iq_total"], cfg.prf_hz, cfg.wavelength_m)
    sw_blade = float(pp_blade["spectrum_width_ms"][0])
    sw_total = float(pp_total["spectrum_width_ms"][0])
    checks.append(
        _make_check(
            check_id="turbine_broadside_aliased_width",
            category="physics_invariant",
            status="PASS" if (sw_blade > 4.0 and sw_total > 4.0) else "FAIL",
            measured={"sw_blade_ms": sw_blade, "sw_total_ms": sw_total, "v_tip_expected_ms": v_tip_op},
            expected_or_bound="spectrum_width > 4.0 m/s",
            margin=min(sw_blade, sw_total) - 4.0,
            detail=(
                f"Broadside operational (rpm=14, v_tip={v_tip_op:.2f} m/s > v_a={v_a:.2f} m/s): "
                f"blade SW={sw_blade:.2f} m/s, tower+blade SW={sw_total:.2f} m/s."
            ),
        )
    )

    # 4d. Blade-flash periodicity via unbiased envelope autocorrelation (impulse-train
    # specular flashes create a harmonic comb in raw FFT near blade-segment grating
    # lobes, whereas the envelope ACF locks directly onto T_flash = 60 / (N_blades * rpm)).
    n_long = 8192  # ~6.70 s dwell covers > 4 full blade-flash periods
    cfg_long = cm.RadarCoherentConfig(
        wavelength_m=cfg.wavelength_m,
        prf_hz=cfg.prf_hz,
        n_pulses=n_long,
        beamwidth_deg=cfg.beamwidth_deg,
        scan_rate_deg_s=cfg.scan_rate_deg_s,
        range_spacing_m=cfg.range_spacing_m,
    )
    out_long = cm.synthesize_turbine_iq(cfg_long, turb_op, total_power_lin=100.0, seed=seed + 203)
    env = np.abs(np.asarray(out_long["iq_blade"], dtype=np.complex128)) ** 2
    env_ac = env - np.mean(env)
    nfft = 2 * n_long
    spec_env = np.fft.rfft(env_ac, n=nfft)
    acf = np.fft.irfft(spec_env * np.conj(spec_env), n=nfft)[:n_long]
    lags_count = np.arange(n_long, 0, -1, dtype=np.float64)
    acf_norm = acf / (max(float(acf[0]), 1e-30) * (lags_count / float(n_long)))
    dt_s = 1.0 / float(cfg.prf_hz)
    t_lag = np.arange(n_long, dtype=np.float64) * dt_s
    lag_mask = (t_lag >= 0.3) & (t_lag <= 3.0)
    idx_pk = int(np.argmax(acf_norm[lag_mask]))
    peak_period_s = float(t_lag[lag_mask][idx_pk])
    peak_corr = float(acf_norm[lag_mask][idx_pk])

    f_flash = turb_op.n_blades * turb_op.rpm / 60.0
    t_flash = 1.0 / f_flash
    t_sym = 0.5 * t_flash
    err_1x = abs(peak_period_s - t_flash)
    err_sym = abs(peak_period_s - t_sym)
    best_err_s = min(err_1x, err_sym)
    matched_period_s = t_flash if err_1x <= err_sym else t_sym

    # Also record raw envelope FFT peak for transparency (grating comb note)
    freqs_fft = np.fft.rfftfreq(n_long, d=dt_s)
    mag_fft = np.abs(np.fft.rfft(env_ac * signal.windows.hann(n_long, sym=False)))
    raw_fft_peak_hz = float(freqs_fft[freqs_fft >= 0.3][int(np.argmax(mag_fft[freqs_fft >= 0.3]))])

    tol_s = max(2.0 * dt_s, 0.01 * matched_period_s)
    flash_ok = (best_err_s <= tol_s) and (peak_corr > 0.5)
    checks.append(
        _make_check(
            check_id="turbine_blade_flash_periodicity",
            category="physics_invariant",
            status="PASS" if flash_ok else "FAIL",
            measured={
                "acf_peak_period_s": peak_period_s,
                "acf_peak_corr": peak_corr,
                "matched_period_s": matched_period_s,
                "err_s": best_err_s,
                "implied_freq_hz": 1.0 / peak_period_s,
                "raw_fft_peak_hz": raw_fft_peak_hz,
            },
            expected_or_bound=f"ACF peak at T_flash={t_flash:.4f} s or T_sym={t_sym:.4f} s (+/- {tol_s:.4f} s), corr > 0.5",
            margin=tol_s - best_err_s,
            detail=(
                f"Envelope ACF of |iq_blade(t)|^2 peaked at T={peak_period_s:.4f} s "
                f"(f={1.0 / peak_period_s:.3f} Hz, corr={peak_corr:.3f}) vs expected "
                f"T_flash={t_flash:.4f} s (err={best_err_s:.4f} s); raw FFT peaks at "
                f"{raw_fft_peak_hz:.1f} Hz due to blade-segment grating comb."
            ),
        )
    )
    return checks


def _audit_mti_baselines(cm: Any, mb: Any, cfg: Any, seed: int) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    n_gates, n_pulses = 64, 128
    cfg_m = cm.RadarCoherentConfig(
        wavelength_m=cfg.wavelength_m,
        prf_hz=cfg.prf_hz,
        n_pulses=n_pulses,
        beamwidth_deg=cfg.beamwidth_deg,
        scan_rate_deg_s=cfg.scan_rate_deg_s,
        range_spacing_m=cfg.range_spacing_m,
    )
    noise_pow = 1.0
    wx_pow = 100.0  # ~20 dB SNR
    csr_lin = 10.0 ** (35.0 / 10.0)
    rng = np.random.default_rng(seed + 300)

    def _awgn(s_seed: int) -> np.ndarray:
        r = np.random.default_rng(s_seed)
        return (
            r.standard_normal((n_gates, n_pulses)) + 1j * r.standard_normal((n_gates, n_pulses))
        ) * math.sqrt(0.5 * noise_pow)

    filter_fns = {
        "mti_2pulse": lambda iq, prf, lam, noise_power_lin=noise_pow: mb.apply_binomial_mti(
            iq, prf, lam, order=1, noise_power_lin=noise_power_lin
        ),
        "mti_3pulse": lambda iq, prf, lam, noise_power_lin=noise_pow: mb.apply_binomial_mti(
            iq, prf, lam, order=2, noise_power_lin=noise_power_lin
        ),
        "elliptic_iir": mb.apply_elliptic_iir_clutter_filter,
        # Default CPI-scaled Torres & Zrnić (1999) regression filter
        "legendre_reg": mb.apply_legendre_regression_filter,
        "gmap_spectral": mb.apply_gmap_spectral_filter,
    }

    # 5a. Narrowband DC clutter (sigma_v_int=0.25 -> sigma_v_tot ~ 0.37 m/s, CSR=35 dB)
    iq_wx_pass = cm.synthesize_gaussian_iq(
        n_pulses, cfg.prf_hz, cfg.wavelength_m, wx_pow, 18.0, 2.0, n_gates=n_gates, seed=seed + 301
    )
    iq_clut_dc = cm.synthesize_ground_clutter_iq(
        cfg_m, power_lin=wx_pow * csr_lin, sigma_v_int_ms=0.25, n_gates=n_gates, seed=seed + 302
    )
    iq_n = _awgn(seed + 303)
    ca_dc: dict[str, float] = {}
    for name, fn in filter_fns.items():
        res = mb.evaluate_clutter_suppression(
            iq_wx_pass, iq_clut_dc, iq_n, fn, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_pow
        )
        ca_dc[name] = float(res["clutter_attenuation_db"])
    dc_ok = (
        ca_dc["mti_2pulse"] > 18.0
        and ca_dc["mti_3pulse"] > 30.0
        and ca_dc["elliptic_iir"] > 30.0
        and ca_dc["legendre_reg"] > 30.0
        and ca_dc["gmap_spectral"] > 30.0
    )
    ca_p3_fixed = float(
        mb.evaluate_clutter_suppression(
            iq_wx_pass,
            iq_clut_dc,
            iq_n,
            lambda iq, prf, lam, noise_power_lin=noise_pow: mb.apply_legendre_regression_filter(
                iq, prf, lam, poly_order=3, noise_power_lin=noise_power_lin
            ),
            cfg.prf_hz,
            cfg.wavelength_m,
            noise_power_lin=noise_pow,
        )["clutter_attenuation_db"]
    )
    checks.append(
        _make_check(
            check_id="mti_narrowband_dc_clutter_attenuation",
            category="mti_baseline_sanity",
            status="PASS" if dc_ok else "FAIL",
            measured={**ca_dc, "legendre_p3_fixed_n128_note_db": ca_p3_fixed},
            expected_or_bound="mti_2pulse > 18 dB; mti_3pulse/IIR/Legendre/GMAP > 30 dB",
            margin={
                k: round(ca_dc[k] - (18.0 if k == "mti_2pulse" else 30.0), 2) for k in ca_dc
            },
            detail=(
                "Narrowband DC clutter (CSR=35 dB, sigma_v_tot~0.37 m/s, N=128) CA [dB]: "
                + ", ".join(f"{k}={v:.1f}" for k, v in ca_dc.items())
                + f" (fixed legendre P=3 @ N=128 = {ca_p3_fixed:.1f} dB due to longer dwell)."
            ),
        )
    )

    # 5b. High-velocity passband weather (v_wx = 18 m/s, zero clutter)
    iq_zero = np.zeros_like(iq_wx_pass)
    pass_stats: dict[str, dict[str, float]] = {}
    pass_ok = True
    for name in ("elliptic_iir", "legendre_reg", "gmap_spectral"):
        res = mb.evaluate_clutter_suppression(
            iq_wx_pass, iq_zero, iq_n, filter_fns[name], cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_pow
        )
        bias = float(res["weather_power_bias_db"])
        rmse = float(res["weather_vel_rmse_ms"])
        pass_stats[name] = {"power_bias_db": bias, "vel_rmse_ms": rmse}
        if abs(bias) > 2.0 or rmse >= 0.8:
            pass_ok = False
    pass_detail = "; ".join(
        f"{k}: bias={v['power_bias_db']:+.2f} dB, vel_rmse={v['vel_rmse_ms']:.3f} m/s"
        for k, v in pass_stats.items()
    )
    checks.append(
        _make_check(
            check_id="mti_passband_weather_preservation",
            category="mti_baseline_sanity",
            status="PASS" if pass_ok else "FAIL",
            measured=pass_stats,
            expected_or_bound="|power_bias| <= 2.0 dB, vel_rmse < 0.8 m/s (IIR/Legendre/GMAP)",
            margin={
                k: {
                    "bias_margin_db": round(2.0 - abs(v["power_bias_db"]), 3),
                    "rmse_margin_ms": round(0.8 - v["vel_rmse_ms"], 3),
                }
                for k, v in pass_stats.items()
            },
            detail=f"Passband weather (v=18 m/s, zero clutter) — {pass_detail}.",
        )
    )

    # 5c. Zero-velocity weather negative control (v_wx=0, sigma_v=2.0 m/s, zero clutter)
    iq_wx_zero = cm.synthesize_gaussian_iq(
        n_pulses, cfg.prf_hz, cfg.wavelength_m, wx_pow, 0.0, 2.0, n_gates=n_gates, seed=seed + 304
    )
    res_mti3_z = mb.evaluate_clutter_suppression(
        iq_wx_zero, iq_zero, iq_n, filter_fns["mti_3pulse"], cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_pow
    )
    res_gmap_z = mb.evaluate_clutter_suppression(
        iq_wx_zero, iq_zero, iq_n, filter_fns["gmap_spectral"], cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_pow
    )
    bias_mti3 = float(res_mti3_z["weather_power_bias_db"])
    bias_gmap = float(res_gmap_z["weather_power_bias_db"])
    gmap_adv_db = bias_gmap - bias_mti3
    checks.append(
        _make_check(
            check_id="mti_zero_vel_weather_gmap_advantage",
            category="mti_baseline_sanity",
            status="PASS" if gmap_adv_db > 6.0 else "FAIL",
            measured={"gmap_bias_db": bias_gmap, "mti3_bias_db": bias_mti3, "gmap_advantage_db": gmap_adv_db},
            expected_or_bound="GMAP retains > +6.0 dB more zero-velocity weather power than mti_3pulse",
            margin=gmap_adv_db - 6.0,
            detail=(
                f"Zero-velocity weather control (v=0, SW=2 m/s, no clutter): "
                f"GMAP bias={bias_gmap:.2f} dB vs MTI-3 bias={bias_mti3:.2f} dB "
                f"(GMAP advantage = {gmap_adv_db:+.2f} dB)."
            ),
        )
    )

    # 5d. Spinning-turbine stress test: every narrow-notch filter loses >= 10 dB CA
    iq_turb_rows = []
    for g in range(n_gates):
        turb_g = cm.TurbineParams(
            rotor_radius_m=54.0,
            n_blades=3,
            rpm=14.0,
            yaw_deg=90.0,
            tower_rcs_ratio=0.55,
            initial_phase_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
        )
        t_out = cm.synthesize_turbine_iq(
            cfg_m, turb_g, total_power_lin=wx_pow * csr_lin, seed=seed + 400 + g
        )
        iq_turb_rows.append(t_out["iq_total"])
    iq_clut_turb = np.stack(iq_turb_rows, axis=0)
    ca_turb: dict[str, float] = {}
    ca_drop: dict[str, float] = {}
    for name, fn in filter_fns.items():
        res_t = mb.evaluate_clutter_suppression(
            iq_wx_pass, iq_clut_turb, iq_n, fn, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_pow
        )
        ca_turb[name] = float(res_t["clutter_attenuation_db"])
        ca_drop[name] = ca_dc[name] - ca_turb[name]
    min_drop = min(ca_drop.values())
    checks.append(
        _make_check(
            check_id="mti_spinning_turbine_degradation",
            category="mti_baseline_sanity",
            status="PASS" if min_drop >= 10.0 else "FAIL",
            measured={"ca_dc_db": ca_dc, "ca_turbine_db": ca_turb, "ca_drop_db": ca_drop},
            expected_or_bound="All classical narrow-notch filters drop >= 10.0 dB CA on spinning turbines",
            margin=min_drop - 10.0,
            detail=(
                "Broadside spinning-turbine CA drop vs stationary DC clutter [dB]: "
                + ", ".join(f"{k}=-{v:.1f}" for k, v in ca_drop.items())
            ),
        )
    )
    return checks


def _audit_kddc_empirical_validation(
    cm: Any,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []
    honest_modes: list[dict[str, Any]] = []

    # 1. Independently read raw KDDC Level-II + USGS turbines
    raw = _read_kddc_raw_independent(DEFAULT_KDDC_RAW_PATH, DEFAULT_KDDC_TURBINES_PATH, max_range_km=128.0)
    raw_masks = _extract_roi_masks(raw["x_km"], raw["y_km"])
    real_moments: dict[str, Any] = {}
    for rname, mask in raw_masks.items():
        real_moments[rname] = {
            "reflectivity_dbz": _compute_moments_dict(_masked_values(raw["reflectivity_dbz"], mask)),
            "velocity_ms": _compute_moments_dict(_masked_values(raw["velocity_ms"], mask), is_velocity=True),
            "spectrum_width_ms": _compute_moments_dict(_masked_values(raw["spectrum_width_ms"], mask)),
            "rho_hv": _compute_moments_dict(_masked_values(raw["rho_hv"], mask)),
        }

    # 2. Run simulator's KDDC loader & clutter-modulated PPI forward model
    kddc_mod = cm.load_kddc_empirical_moments(
        raw_path=DEFAULT_KDDC_RAW_PATH,
        turbines_path=DEFAULT_KDDC_TURBINES_PATH,
        max_range_km=128.0,
    )
    sim_ppi = cm.simulate_kddc_clutter_modulated_ppi(kddc_mod, seed=seed, n_pulses_ppi=64)
    sim_masks = _extract_roi_masks(kddc_mod["x_km"], kddc_mod["y_km"])

    # 3. Compare synthetic vs real KDDC moments using Wasserstein distance & KS 2-sample test
    comparisons: dict[str, Any] = {}
    sim_moments: dict[str, Any] = {}
    field_map = (
        ("reflectivity_dbz", False),
        ("velocity_ms", True),
        ("spectrum_width_ms", False),
    )
    for rname, r_mask in raw_masks.items():
        s_mask = sim_masks[rname]
        # Focus synthetic comparison on active clutter/simulated gates inside WF ROIs when present
        sim_active = s_mask & np.isfinite(np.asarray(sim_ppi["spectrum_width_ms"], dtype=np.float64))
        # Central_Tornadic_Supercell is seeded directly from KDDC empirical (Z, V, SW),
        # so label it honestly as an Empirical-Seeded Reference rather than a forward prediction.
        roi_prov = (
            "Empirical-Seeded Reference"
            if rname == "Central_Tornadic_Supercell"
            else "Physics Simulation"
        )
        sim_moments[rname] = {"provenance": roi_prov}
        comparisons[rname] = {"provenance": roi_prov}
        for fname, is_vel in field_map:
            real_vals = _masked_values(raw[fname], r_mask)
            sim_vals = _masked_values(sim_ppi[fname], sim_active)
            sim_moments[rname][fname] = _compute_moments_dict(sim_vals, is_velocity=is_vel)
            if real_vals.size >= 5 and sim_vals.size >= 5:
                wdist = float(stats.wasserstein_distance(real_vals, sim_vals))
                ks_res = stats.ks_2samp(real_vals, sim_vals)
                comparisons[rname][fname] = {
                    "wasserstein": wdist,
                    "ks_stat": float(ks_res.statistic),
                    "ks_pvalue": float(ks_res.pvalue),
                    "real_median": float(np.median(real_vals)),
                    "sim_median": float(np.median(sim_vals)),
                    "median_diff_sim_minus_real": float(np.median(sim_vals) - np.median(real_vals)),
                    "n_real": int(real_vals.size),
                    "n_sim": int(sim_vals.size),
                }
            else:
                comparisons[rname][fname] = None

    # 4. Hard qualitative physics check: median(SW_WF) > median(SW_Supercell) in BOTH real & synthetic
    real_wf_sw = real_moments["All_WF_Combined"]["spectrum_width_ms"]["median"]
    real_sc_sw = real_moments["Central_Tornadic_Supercell"]["spectrum_width_ms"]["median"]
    sim_wf_sw = sim_moments["All_WF_Combined"]["spectrum_width_ms"]["median"]
    sim_sc_sw = sim_moments["Central_Tornadic_Supercell"]["spectrum_width_ms"]["median"]
    qual_ok = (
        real_wf_sw is not None
        and real_sc_sw is not None
        and sim_wf_sw is not None
        and sim_sc_sw is not None
        and (real_wf_sw > real_sc_sw)
        and (sim_wf_sw > sim_sc_sw)
    )
    checks.append(
        _make_check(
            check_id="kddc_qualitative_sw_separation",
            category="kddc_moment_validation",
            status="PASS" if qual_ok else "FAIL",
            measured={
                "real_wf_sw_median_ms": real_wf_sw,
                "real_supercell_sw_median_ms": real_sc_sw,
                "sim_wf_sw_median_ms": sim_wf_sw,
                "sim_supercell_sw_median_ms": sim_sc_sw,
            },
            expected_or_bound="median(SW_All_WF) > median(SW_Supercell) in BOTH real KDDC and synthetic",
            margin=(
                {
                    "real_gap_ms": real_wf_sw - real_sc_sw,
                    "sim_gap_ms": sim_wf_sw - sim_sc_sw,
                }
                if qual_ok or (None not in (real_wf_sw, real_sc_sw, sim_wf_sw, sim_sc_sw))
                else None
            ),
            detail=(
                f"Real KDDC median SW: All_WF={real_wf_sw:.2f} vs Supercell={real_sc_sw:.2f} m/s; "
                f"Synthetic median SW: All_WF={sim_wf_sw:.2f} (Physics Simulation) vs "
                f"Supercell={sim_sc_sw:.2f} m/s (Empirical-Seeded Reference, not an independent forecast)."
            ),
        )
    )

    # 5. Quantitative sim-to-real divergence diagnostics (never loosen tolerances!)
    wf_comp = comparisons["All_WF_Combined"]
    diag_thresholds = {
        "reflectivity_dbz": 5.0,   # dBZ Wasserstein
        "velocity_ms": 4.0,        # m/s Wasserstein
        "spectrum_width_ms": 1.5,  # m/s Wasserstein
    }
    for fname, thresh in diag_thresholds.items():
        c = wf_comp.get(fname)
        if c is None:
            checks.append(
                _make_check(
                    check_id=f"kddc_all_wf_{fname}_distribution",
                    category="kddc_moment_validation",
                    status="DIAGNOSTIC_DIVERGENCE",
                    measured=None,
                    expected_or_bound=f"Wasserstein <= {thresh}",
                    margin=None,
                    detail=f"Insufficient active samples to compare All_WF_Combined {fname}.",
                )
            )
            continue
        wdist = float(c["wasserstein"])
        is_close = wdist <= thresh
        checks.append(
            _make_check(
                check_id=f"kddc_all_wf_{fname}_distribution",
                category="kddc_moment_validation",
                status="PASS" if is_close else "DIAGNOSTIC_DIVERGENCE",
                measured={
                    "wasserstein": wdist,
                    "ks_stat": c["ks_stat"],
                    "ks_pvalue": c["ks_pvalue"],
                    "real_median": c["real_median"],
                    "sim_median": c["sim_median"],
                    "median_diff_sim_minus_real": c["median_diff_sim_minus_real"],
                },
                expected_or_bound=f"Wasserstein <= {thresh} (diagnostic sim-to-real band)",
                margin=thresh - wdist,
                detail=(
                    f"All_WF_Combined {fname}: real med={c['real_median']:.2f}, "
                    f"sim med={c['sim_median']:.2f}, Wasserstein={wdist:.2f}, KS={c['ks_stat']:.3f}."
                ),
            )
        )
        if not is_close:
            if fname == "reflectivity_dbz":
                cause = (
                    "Real WSR-88D Level-II V06 applies operational GMAP clutter filtering upstream, "
                    "terrain/beam blockage, range-dependent radar constant calibration, and real "
                    "supercell precipitation leakage across WF4/WF5."
                )
            elif fname == "velocity_ms":
                cause = (
                    "Real KDDC wind-farm velocity mixes ambient storm inflow/outflow advected "
                    "across the 18.1 s split-cut offset (sw=0 vs sw=1), multi-turbine yaw/RPM "
                    "heterogeneity, and range-folded/censored gates (e.g., WF5)."
                )
            else:
                cause = (
                    "Real turbine spectrum-width distributions reflect variable blade pitch, "
                    "nacelle yaw alignment to the 2016-05-24 inflow, wake turbulence, upstream "
                    "GMAP notch editing, and censored weak-SNR tails not modeled by uniform RPM."
                )
            honest_modes.append(
                {
                    "id": f"sim_to_real_gap_{fname}",
                    "region": "All_WF_Combined",
                    "field": fname,
                    "measured_gap": {
                        "wasserstein": wdist,
                        "ks_stat": c["ks_stat"],
                        "real_median": c["real_median"],
                        "sim_median": c["sim_median"],
                        "median_diff_sim_minus_real": c["median_diff_sim_minus_real"],
                    },
                    "physical_root_cause": cause,
                }
            )

    wf5_n_z_pre = real_moments["WF5_Bucklin_SE_Embedded"]["reflectivity_dbz"]["n"]
    wf5_n_v_pre = real_moments["WF5_Bucklin_SE_Embedded"]["velocity_ms"]["n"]
    censor_frac_pre = 1.0 - (wf5_n_v_pre / wf5_n_z_pre) if wf5_n_z_pre > 0 else 0.0
    wf4_x0, wf4_x1, wf4_y0, wf4_y1 = KDDC_WIND_FARM_ROIS["WF4_Spearville_ENE"]
    wf4_n_turbines = sum(
        1
        for t in raw["turbines"]
        if wf4_x0 <= float(t["x_km"]) <= wf4_x1 and wf4_y0 <= float(t["y_km"]) <= wf4_y1
    )

    # 6. Per-ROI diagnostic checks (WF1..WF5) so local outliers like WF4 Z and WF5 SW
    #    reversal are never masked by All_WF_Combined aggregation.
    per_roi_thresholds = (
        ("reflectivity_dbz", 5.0, "dBZ"),
        ("spectrum_width_ms", 1.5, "m/s"),
    )
    for rname in KDDC_WIND_FARM_ROIS:
        r_comp = comparisons[rname]
        short = rname.split("_", 1)[0].lower()
        for fname, thresh, unit in per_roi_thresholds:
            c = r_comp.get(fname)
            if c is None:
                continue
            wdist = float(c["wasserstein"])
            is_close = wdist <= thresh
            checks.append(
                _make_check(
                    check_id=f"kddc_{short}_{fname}_distribution",
                    category="kddc_moment_validation",
                    status="PASS" if is_close else "DIAGNOSTIC_DIVERGENCE",
                    measured={
                        "region": rname,
                        "wasserstein": wdist,
                        "ks_stat": c["ks_stat"],
                        "ks_pvalue": c["ks_pvalue"],
                        "real_median": c["real_median"],
                        "sim_median": c["sim_median"],
                        "median_diff_sim_minus_real": c["median_diff_sim_minus_real"],
                    },
                    expected_or_bound=f"Wasserstein <= {thresh} {unit} (per-ROI diagnostic band)",
                    margin=thresh - wdist,
                    detail=(
                        f"{rname} {fname}: real med={c['real_median']:.2f} {unit}, "
                        f"sim med={c['sim_median']:.2f} {unit}, "
                        f"Wasserstein={wdist:.2f}, KS={c['ks_stat']:.3f}."
                    ),
                )
            )
            # Explicitly elevate WF5 SW reversal and severe WF4 Z gap into honest_failure_modes
            is_wf5_sw = rname == "WF5_Bucklin_SE_Embedded" and fname == "spectrum_width_ms" and not is_close
            is_wf4_z = rname == "WF4_Spearville_ENE" and fname == "reflectivity_dbz" and not is_close
            if is_wf5_sw:
                honest_modes.append(
                    {
                        "id": "wf5_embedded_sw_overprediction_reversal",
                        "region": rname,
                        "field": fname,
                        "measured_gap": {
                            "wasserstein": wdist,
                            "ks_stat": c["ks_stat"],
                            "real_median": c["real_median"],
                            "sim_median": c["sim_median"],
                            "median_diff_sim_minus_real": c["median_diff_sim_minus_real"],
                            "ratio_sim_to_real": (
                                c["sim_median"] / c["real_median"] if c["real_median"] > 0 else None
                            ),
                        },
                        "physical_root_cause": (
                            "Embedded storm weather at WF5 lowers real KDDC median SW to "
                            f"{c['real_median']:.2f} m/s, but the unattenuated synthetic turbine "
                            f"model produces {c['sim_median']:.2f} m/s — overpredicting width by "
                            f"{c['median_diff_sim_minus_real']:+.2f} m/s because storm-echo power "
                            "dilution, upstream ORDA GMAP filtering, and "
                            f"{100.0 * censor_frac_pre:.1f}% Doppler censoring "
                            "are not replicated in the raw forward model."
                        ),
                    }
                )
            elif is_wf4_z:
                honest_modes.append(
                    {
                        "id": "wf4_reflectivity_wasserstein_gap",
                        "region": rname,
                        "field": fname,
                        "measured_gap": {
                            "wasserstein": wdist,
                            "ks_stat": c["ks_stat"],
                            "real_median": c["real_median"],
                            "sim_median": c["sim_median"],
                            "median_diff_sim_minus_real": c["median_diff_sim_minus_real"],
                        },
                        "physical_root_cause": (
                            f"WF4 (Spearville/Ironwood) spans {wf4_n_turbines} dense turbines near the radar "
                            "without terrain/beam blockage, range-dependent RCS calibration, or "
                            "upstream operational GMAP clutter attenuation, causing the largest "
                            f"per-ROI reflectivity Wasserstein gap ({wdist:.2f} dBZ)."
                        ),
                    }
                )

    # Always document observed raw KDDC Level-II measurement artifacts quantitatively
    wf5_n_z = real_moments["WF5_Bucklin_SE_Embedded"]["reflectivity_dbz"]["n"]
    wf5_n_v = real_moments["WF5_Bucklin_SE_Embedded"]["velocity_ms"]["n"]
    censor_frac = 1.0 - (wf5_n_v / wf5_n_z) if wf5_n_z > 0 else 0.0
    honest_modes.append(
        {
            "id": "kddc_split_cut_and_censoring_artifacts",
            "region": "WF5_Bucklin_SE_Embedded",
            "field": "velocity_ms/spectrum_width_ms",
            "measured_gap": {
                "split_cut_time_offset_s": raw["split_cut_offset_s"],
                "wf5_surv_z_gates": wf5_n_z,
                "wf5_doppler_v_gates": wf5_n_v,
                "wf5_doppler_missing_frac": censor_frac,
            },
            "physical_root_cause": (
                f"KDDC Level-II split-cut pairs surveillance (sw=0) and Doppler (sw=1) sweeps "
                f"separated by {raw['split_cut_offset_s']:.1f} s, while {100.0 * censor_frac:.1f}% "
                f"of WF5 reflectivity gates are censored/missing in Doppler velocity & spectrum width "
                f"(range-folding / SNR censoring) and upstream operational GMAP already modifies V06."
            ),
        }
    )

    kddc_comparison = {
        "elevation_deg": raw["elevation_deg"],
        "nyquist_velocity_ms": raw["nyquist_velocity_ms"],
        "split_cut_offset_s": raw["split_cut_offset_s"],
        "n_turbines_le2016": len(raw["turbines"]),
        "real_moments": real_moments,
        "sim_moments": sim_moments,
        "distribution_comparisons": comparisons,
    }
    return checks, kddc_comparison, honest_modes


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------
def run_oracle_self_test(seed: int = 2026) -> dict[str, Any]:
    """Standalone self-test verifying the oracle's own math and raw KDDC reader.

    Does NOT import ``weather_dsp.clutter_modulation`` or ``weather_dsp.mti_baselines``.
    """
    checks: list[dict[str, Any]] = []
    lam, prf, bw, omega = 0.107, 1222.8, 0.95, 18.0
    v_a = ref_nyquist_velocity_ms(lam, prf)
    sig_scan = ref_sigma_v_scan_ms(omega, lam, bw, distributed=False)

    # 1. Analytical constants
    ok_const = (32.6 < v_a < 32.8) and (0.25 < sig_scan < 0.29)
    checks.append(
        _make_check(
            check_id="oracle_self_constants",
            category="physics_invariant",
            status="PASS" if ok_const else "FAIL",
            measured={"v_nyquist_ms": v_a, "sigma_v_scan_ms": sig_scan},
            expected_or_bound="v_a ~ 32.71 m/s, sigma_v_scan ~ 0.269 m/s",
            margin=abs(sig_scan - 0.269),
            detail=f"WSR-88D S-band constants: v_a={v_a:.3f} m/s, sigma_v_scan={sig_scan:.4f} m/s.",
        )
    )

    # 2. Dual-estimator width check on independent synthetic Gaussian I/Q
    iq_ref = _ref_synthesize_periodic_gaussian(
        n_gates=256, n_pulses=256, prf_hz=prf, wavelength_m=lam,
        power_lin=2.5, mean_vel_ms=11.0, sigma_v_ms=2.0, seed=seed,
    )
    v_psd, sw_psd = ref_periodogram_second_moment(iq_ref, prf, lam, window="rect")
    v_pp, sw_pp = ref_ensemble_pulse_pair_width(iq_ref, prf, lam)
    err_v = max(abs(v_psd - 11.0), abs(v_pp - 11.0))
    err_sw = max(abs(sw_psd - 2.0), abs(sw_pp - 2.0))
    checks.append(
        _make_check(
            check_id="oracle_self_dual_moment_estimators",
            category="physics_invariant",
            status="PASS" if (err_v < 0.2 and err_sw < 0.15) else "FAIL",
            measured={"v_psd": v_psd, "v_pp": v_pp, "sw_psd": sw_psd, "sw_pp": sw_pp},
            expected_or_bound="v=11.0 +/- 0.2 m/s, sigma_v=2.0 +/- 0.15 m/s",
            margin=min(0.2 - err_v, 0.15 - err_sw),
            detail=f"Dual estimators on reference Gaussian I/Q: v=({v_psd:.3f}, {v_pp:.3f}), SW=({sw_psd:.3f}, {sw_pp:.3f}) m/s.",
        )
    )

    # 3. Parseval energy check on independent Doppler PSD
    t_eng = np.sum(np.abs(iq_ref) ** 2, axis=-1)
    _, psd_ref = ref_doppler_psd(iq_ref, prf, lam, window="rect")
    f_eng = np.sum(psd_ref, axis=-1)
    rel_p = float(np.max(np.abs(f_eng - t_eng) / t_eng))
    checks.append(
        _make_check(
            check_id="oracle_self_parseval",
            category="physics_invariant",
            status="PASS" if rel_p < 1e-12 else "FAIL",
            measured=rel_p,
            expected_or_bound="< 1e-12",
            margin=1e-12 - rel_p,
            detail=f"Independent PSD Parseval max relative error: {rel_p:.3e}.",
        )
    )

    # 4. Raw KDDC empirical moments read cleanly & show WF SW > Supercell SW
    kddc_emp = compute_kddc_empirical_moments_independent(
        DEFAULT_KDDC_RAW_PATH, DEFAULT_KDDC_TURBINES_PATH, max_range_km=128.0
    )
    wf_sw = kddc_emp["regions"]["All_WF_Combined"]["spectrum_width_ms"]["median"]
    sc_sw = kddc_emp["regions"]["Central_Tornadic_Supercell"]["spectrum_width_ms"]["median"]
    ok_kddc = (
        kddc_emp["n_turbines_le2016"] > 500
        and wf_sw is not None
        and sc_sw is not None
        and wf_sw > sc_sw
    )
    checks.append(
        _make_check(
            check_id="oracle_self_kddc_empirical_read",
            category="kddc_moment_validation",
            status="PASS" if ok_kddc else "FAIL",
            measured={
                "n_turbines_le2016": kddc_emp["n_turbines_le2016"],
                "split_cut_offset_s": kddc_emp["split_cut_offset_s"],
                "all_wf_sw_median_ms": wf_sw,
                "supercell_sw_median_ms": sc_sw,
            },
            expected_or_bound="n_turbines > 500 and median(SW_WF) > median(SW_Supercell)",
            margin=(wf_sw - sc_sw) if (wf_sw is not None and sc_sw is not None) else None,
            detail=(
                f"Read {kddc_emp['n_turbines_le2016']} USGS turbines & raw KDDC V06 "
                f"(split-cut offset {kddc_emp['split_cut_offset_s']:.1f} s); "
                f"median SW WF={wf_sw} vs Supercell={sc_sw} m/s."
            ),
        )
    )
    return _summarize_audit(checks, kddc_comparison={"empirical_only": kddc_emp})


def run_full_falsification_audit(seed: int = 2026) -> dict[str, Any]:
    """Execute all 6 independent falsification checks against the simulator & baselines."""
    from weather_dsp import clutter_modulation as cm
    from weather_dsp import mti_baselines as mb

    cfg = cm.RadarCoherentConfig()
    checks: list[dict[str, Any]] = []
    checks.extend(_audit_parseval_and_sign(cm, cfg, seed))
    checks.extend(_audit_clutter_spectral_width(cm, cfg, seed))
    checks.extend(_audit_zero_doppler_leakage(cm, cfg, seed))
    checks.extend(_audit_turbine_micro_doppler(cm, cfg, seed))
    checks.extend(_audit_mti_baselines(cm, mb, cfg, seed))
    kddc_checks, kddc_comp, honest_modes = _audit_kddc_empirical_validation(cm, seed)
    checks.extend(kddc_checks)
    return _summarize_audit(checks, kddc_comparison=kddc_comp, honest_failure_modes=honest_modes)
