"""Strong classical MTI, IIR, regression, and GMAP Doppler clutter-suppression baselines.

All routines are self-contained (NumPy/SciPy only) and follow the meteorological
Doppler sign convention used throughout the clutter-modulation suite:

- A receding target (``v > 0``) increases range ``R(t) = R0 + v * t`` and produces
  baseband slow-time phase ``exp(-j * 4 * pi * v * t / lambda)``.
- Lag-1 pulse-pair autocorrelation ``r1 = mean(conj(s[:-1]) * s[1:])`` yields
  ``v_hat = -(v_a / pi) * angle(r1)``, where ``v_a = lambda * PRF / 4``.
- Pulse-pair spectrum width follows Doviak & Zrnić (1993) Eq. (6.26):
  ``sigma_v = (lambda / (2 * pi * T_s * sqrt(2))) * sqrt(ln(S / |r1|))``
  ``        = (sqrt(2) * v_a / pi) * sqrt(max(ln(S / |r1|), 0.0))``.
- Spectral transforms map receding ``v > 0`` to ``+v`` on a strictly ascending
  velocity axis ``[-v_a, +v_a)`` via ``fftshift(ifft(iq * w) * sqrt(N))``, with
  exact inverse ``fft(ifftshift(S)) / sqrt(N)`` preserving Parseval energy.

References
----------
- Doviak, R. J., & Zrnić, D. S. (1993). *Doppler Radar and Weather Observations*
  (2nd ed.). Academic Press.
- Chornoboy, E. S. (1993). Initialization for improved IIR clutter filtering.
  *IEEE Trans. Signal Process.*, 41(2), 543–554.
- Torres, S. M., & Zrnić, D. S. (1999). Ground clutter canceling with a regression
  filter. *J. Atmos. Oceanic Technol.*, 16(10), 1364–1372.
- Siggia, A. D., & Passarelli, R. E. (2004). Gaussian model adaptive processing
  (GMAP) for improved ground clutter cancellation and moment calculation.
  *Proc. ERAD 2004*, 67–73.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb
from typing import Callable

import numpy as np
from scipy import signal


_EPS = 1e-30
_MIN_LOG_DB_POWER = 1e-30


@dataclass
class MTIFilterResult:
    """Output container returned by every classical clutter-suppression filter."""

    method: str
    iq_filtered: np.ndarray
    spectrum_filtered_lin: np.ndarray | None
    moments: dict[str, np.ndarray]
    notch_width_ms: float
    complexity: dict


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _as_2d_complex(iq: np.ndarray) -> np.ndarray:
    """Promote 1D ``(n_pulses,)`` or validate 2D ``(n_gates, n_pulses)`` complex128 array."""
    arr = np.asarray(iq, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D I/Q array, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(f"Need n_gates >= 1 and n_pulses >= 2, got shape {arr.shape}")
    return arr


def _nyquist_velocity_ms(prf_hz: float, wavelength_m: float) -> float:
    """Unambiguous Doppler velocity ``v_a = lambda * PRF / 4`` (m/s)."""
    if prf_hz <= 0.0 or wavelength_m <= 0.0:
        raise ValueError(f"prf_hz ({prf_hz}) and wavelength_m ({wavelength_m}) must be > 0")
    return float(wavelength_m * prf_hz / 4.0)


def _pulse_pair_moments(
    iq_2d: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    noise_power_lin: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute Doviak & Zrnić (1993) lag-0/lag-1 pulse-pair moments along the pulse axis."""
    v_a = _nyquist_velocity_ms(prf_hz, wavelength_m)
    noise_p = max(float(noise_power_lin), 0.0)

    r0 = np.mean(np.abs(iq_2d) ** 2, axis=-1).astype(np.float64)
    if iq_2d.shape[1] >= 2:
        r1 = np.mean(np.conj(iq_2d[:, :-1]) * iq_2d[:, 1:], axis=-1).astype(np.complex128)
    else:
        r1 = np.zeros(iq_2d.shape[0], dtype=np.complex128)

    power_lin = np.maximum(r0 - noise_p, 0.0)
    power_db = 10.0 * np.log10(np.maximum(power_lin, _MIN_LOG_DB_POWER))

    r1_mag = np.abs(r1)
    vel = np.where(r1_mag > _EPS, -(v_a / np.pi) * np.angle(r1), 0.0)

    # Exact Doviak & Zrnić Eq. (6.26):
    #   sigma_v = (lambda / (2*pi*Ts*sqrt(2))) * sqrt(ln(S / |r1|))
    #           = (sqrt(2) * v_a / pi) * sqrt(ln(S / |r1|))
    # Uniform spectrum upper limit: v_a / sqrt(3).
    sw_uniform_limit = v_a / np.sqrt(3.0)
    ratio = np.where(r1_mag > _EPS, power_lin / np.maximum(r1_mag, _EPS), 0.0)
    log_term = np.where(ratio > 1.0, np.log(np.maximum(ratio, 1.0)), 0.0)
    sw_raw = (np.sqrt(2.0) * v_a / np.pi) * np.sqrt(log_term)
    sw = np.where(
        power_lin <= _EPS,
        0.0,
        np.where(r1_mag <= _EPS, sw_uniform_limit, np.minimum(sw_raw, sw_uniform_limit)),
    )

    return {
        "power_lin": power_lin.astype(np.float64),
        "power_db": power_db.astype(np.float64),
        "velocity_ms": vel.astype(np.float64),
        "spectrum_width_ms": sw.astype(np.float64),
    }


@lru_cache(maxsize=64)
def _cached_doppler_window(n_pulses: int, win_name: str) -> tuple[np.ndarray, float]:
    """Cached power-normalized window and main-lobe 1-sigma width in FFT bins."""
    if win_name == "rect":
        w_raw = np.ones(n_pulses, dtype=np.float64)
    elif win_name == "hann":
        w_raw = np.hanning(n_pulses)
    elif win_name == "hamming":
        w_raw = np.hamming(n_pulses)
    elif win_name == "blackman":
        w_raw = np.blackman(n_pulses)
    elif win_name in ("blackman_harris", "blackmanharris"):
        w_raw = signal.windows.blackmanharris(n_pulses, sym=True)
    else:
        raise ValueError(
            f"Unsupported window '{win_name}'; expected one of "
            "('rect', 'hann', 'hamming', 'blackman', 'blackman_harris')"
        )

    w_norm = (w_raw / np.sqrt(np.mean(w_raw ** 2))).astype(np.float64)
    w_norm.setflags(write=False)

    # Measure the exact main-lobe 1-sigma spectral width (in FFT bins) directly
    # from the zero-padded window PSD within the main lobe around DC.
    zp = max(16 * n_pulses, 2048)
    spec = np.fft.fftshift(np.abs(np.fft.fft(w_norm, n=zp)) ** 2)
    bins = (np.arange(zp, dtype=np.float64) - zp // 2) * (n_pulses / zp)
    center = zp // 2
    peak = spec[center]
    if win_name == "rect":
        sigma_bins = 0.25
    else:
        k = center + 1
        while k + 1 < zp and spec[k] <= spec[k - 1] and spec[k] > 1e-6 * peak:
            k += 1
        half_span = max(k - center, 1)
        lobe_bins = bins[center - half_span : center + half_span + 1]
        lobe_psd = spec[center - half_span : center + half_span + 1]
        sigma_bins = float(np.sqrt(np.sum(lobe_psd * lobe_bins ** 2) / np.sum(lobe_psd)))

    return w_norm, sigma_bins


def _doppler_window(n_pulses: int, window: str) -> tuple[np.ndarray, float]:
    """Return power-normalized window ``mean(w^2) == 1`` and main-lobe 1-sigma width in bins."""
    return _cached_doppler_window(int(n_pulses), window.lower())


@lru_cache(maxsize=64)
def _cached_gmap_axis(n_pulses: int, window: str, prf_hz: float, wavelength_m: float) -> tuple[np.ndarray, float, np.ndarray, float, float]:
    """Cached GMAP window, sigma_win_ms, ascending vel_axis_ms, v_a, dv_ms."""
    w_norm, sigma_win_bins = _cached_doppler_window(n_pulses, window.lower())
    v_a = _nyquist_velocity_ms(prf_hz, wavelength_m)
    dv_ms = float(2.0 * v_a / n_pulses)
    sigma_win_ms = float(sigma_win_bins * dv_ms)
    vel_axis_ms = (np.fft.fftshift(np.fft.fftfreq(n_pulses, d=1.0 / prf_hz)) * (wavelength_m / 2.0)).astype(np.float64)
    vel_axis_ms.setflags(write=False)
    return w_norm, sigma_win_ms, vel_axis_ms, v_a, dv_ms


def _notch_halfwidth_ms(vel_axis_pos: np.ndarray, power_resp: np.ndarray, level: float = 0.5) -> float:
    """Return velocity (m/s) where peak-normalized ``power_resp`` first rises to ``level`` (-3 dB)."""
    max_resp = float(np.max(power_resp))
    norm_resp = power_resp / max_resp if max_resp > _EPS else power_resp
    idx = np.flatnonzero(norm_resp >= level)
    if idx.size == 0:
        return float(vel_axis_pos[-1])
    k = int(idx[0])
    if k == 0:
        return float(vel_axis_pos[0])
    y0, y1 = float(norm_resp[k - 1]), float(norm_resp[k])
    x0, x1 = float(vel_axis_pos[k - 1]), float(vel_axis_pos[k])
    if abs(y1 - y0) < _EPS:
        return x1
    frac = (level - y0) / (y1 - y0)
    return float(x0 + frac * (x1 - x0))


def _wrap_vel_diff(v: np.ndarray | float, v_ref: np.ndarray | float, v_a: float) -> np.ndarray | float:
    """Circularly wrap velocity difference into ``[-v_a, +v_a)``."""
    return (v - v_ref + v_a) % (2.0 * v_a) - v_a


def _circular_gaussian_moments(
    psd_excess: np.ndarray,
    vel_axis_ms: np.ndarray,
    v_a: float,
    sigma_win_ms: float = 0.0,
    noise_floor_bin: float = 0.0,
) -> tuple[float, float, float]:
    """Compute circular ``(power_lin, velocity_ms, sigma_v_ms)`` from a non-negative PSD."""
    weights = np.maximum(psd_excess, 0.0)
    total_p = float(np.sum(weights))
    if total_p <= _EPS:
        return 0.0, 0.0, 0.0

    # Localize around the dominant peak to reduce bias from far-out rectified noise
    # while keeping full dynamic range when noise_floor_bin == 0.
    if noise_floor_bin > _EPS:
        thresh = max(1.5 * noise_floor_bin, 0.02 * float(np.max(weights)))
        mask = weights >= thresh
        if int(np.sum(mask)) >= 2:
            w_loc = np.where(mask, weights, 0.0)
        else:
            w_loc = weights
    else:
        w_loc = weights

    w_sum = float(np.sum(w_loc))
    if w_sum <= _EPS:
        return total_p, 0.0, 0.0

    theta = np.pi * vel_axis_ms / v_a
    z1 = np.sum(w_loc * np.exp(1j * theta)) / w_sum
    v_hat = float((v_a / np.pi) * np.angle(z1))
    z1_mag = float(np.abs(z1))
    sw_uniform_limit = v_a / np.sqrt(3.0)
    if z1_mag <= _EPS:
        sw_meas = sw_uniform_limit
    elif z1_mag >= 1.0:
        sw_meas = 0.0
    else:
        sw_meas = float((np.sqrt(2.0) * v_a / np.pi) * np.sqrt(max(-np.log(z1_mag), 0.0)))

    # Remove window main-lobe broadening in quadrature.
    sw_corr = float(np.sqrt(max(sw_meas ** 2 - sigma_win_ms ** 2, 0.0)))
    return total_p, v_hat, min(sw_corr, sw_uniform_limit)


def _wrapped_gaussian_psd(
    vel_axis_ms: np.ndarray,
    total_power: float,
    mean_vel_ms: float,
    sigma_v_ms: float,
    v_a: float,
) -> np.ndarray:
    """Evaluate a unit-sum periodic-wrapped Gaussian PSD scaled by ``total_power``."""
    if total_power <= _EPS:
        return np.zeros_like(vel_axis_ms, dtype=np.float64)
    dv = _wrap_vel_diff(vel_axis_ms, mean_vel_ms, v_a)
    sig = max(float(sigma_v_ms), 0.15 * float(vel_axis_ms[1] - vel_axis_ms[0]))
    g = np.exp(-0.5 * (dv / sig) ** 2)
    g_sum = float(np.sum(g))
    if g_sum <= _EPS:
        return np.zeros_like(vel_axis_ms, dtype=np.float64)
    return (total_power / g_sum) * g


def _blackman_dc_residual_db(iq_clutter_2d: np.ndarray, iq_filt_2d: np.ndarray, prf_hz: float, wavelength_m: float, half_band_ms: float = 1.5) -> float:
    """Power in ``|v| <= half_band_ms`` of filtered clutter relative to input clutter power (dB)."""
    p_in = float(np.mean(np.abs(iq_clutter_2d) ** 2))
    if p_in <= _EPS:
        return 0.0
    n_out = iq_filt_2d.shape[1]
    v_a = _nyquist_velocity_ms(prf_hz, wavelength_m)
    vel_axis = np.fft.fftshift(np.fft.fftfreq(n_out, d=1.0 / prf_hz)) * (wavelength_m / 2.0)
    w_norm, _ = _doppler_window(n_out, "blackman")
    spec = np.fft.fftshift(np.fft.ifft(iq_filt_2d * w_norm, axis=-1) * np.sqrt(n_out), axes=-1)
    psd = (np.abs(spec) ** 2) / n_out
    dc_mask = np.abs(vel_axis) <= min(half_band_ms, 0.9 * v_a)
    if not np.any(dc_mask):
        dc_mask = np.zeros(n_out, dtype=bool)
        dc_mask[n_out // 2] = True
    p_dc_res = float(np.mean(np.sum(psd[:, dc_mask], axis=-1)))
    return float(10.0 * np.log10(max(p_dc_res, _EPS) / p_in))


# ---------------------------------------------------------------------------
# 1. Binomial MTI delay-line cancelers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_binomial_mti_design(order: int, prf_hz: float, wavelength_m: float) -> tuple[np.ndarray, float]:
    """Cached binomial MTI taps (unit white-noise gain) and -3 dB notch half-width."""
    v_a = _nyquist_velocity_ms(prf_hz, wavelength_m)
    if order == 1:
        coeffs = np.array([1.0, -1.0], dtype=np.float64) / np.sqrt(2.0)
    elif order == 2:
        coeffs = np.array([1.0, -2.0, 1.0], dtype=np.float64) / np.sqrt(6.0)
    else:
        raw = np.array([((-1.0) ** k) * comb(order, k) for k in range(order + 1)], dtype=np.float64)
        coeffs = raw / np.linalg.norm(raw)
    coeffs.setflags(write=False)

    # Exact -3 dB notch half-width relative to passband peak (MTI-2: v_a/2, MTI-3: ~0.636*v_a).
    v_grid = np.linspace(0.0, v_a, 2048)
    phase = np.exp(-1j * np.outer(np.arange(order + 1, dtype=np.float64), np.pi * v_grid / v_a))
    h_resp = np.abs(coeffs @ phase) ** 2
    notch_ms = _notch_halfwidth_ms(v_grid, h_resp, level=0.5)
    return coeffs, notch_ms


def apply_binomial_mti(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    order: int = 2,
    noise_power_lin: float = 0.0,
) -> MTIFilterResult:
    """Apply unit-white-noise-gain binomial MTI FIR canceler.

    - ``order=1``: 2-pulse ``[1, -1] / sqrt(2)`` (``method="mti_2pulse"``).
    - ``order=2``: 3-pulse ``[1, -2, 1] / sqrt(6)`` (``method="mti_3pulse"``).
    """
    if order < 1:
        raise ValueError(f"MTI order must be >= 1, got {order}")
    iq_2d = _as_2d_complex(iq)
    n_gates, n_pulses = iq_2d.shape
    if n_pulses <= order + 1:
        raise ValueError(
            f"Need n_pulses > order + 1 ({order + 1}) for MTI order {order}, got {n_pulses}"
        )

    coeffs, notch_ms = _cached_binomial_mti_design(int(order), float(prf_hz), float(wavelength_m))

    # Valid-mode FIR filtering eliminates zero-padding edge transients.
    n_out = n_pulses - order
    iq_filt = np.zeros((n_gates, n_out), dtype=np.complex128)
    for k, c in enumerate(coeffs):
        iq_filt += c * iq_2d[:, k : k + n_out]

    moments = _pulse_pair_moments(iq_filt, prf_hz, wavelength_m, noise_power_lin=noise_power_lin)

    n_taps = order + 1
    flops = int(n_out * (2 * n_taps - 1) * 2 + 6 * n_out)
    mem_bytes = int((n_pulses + n_out) * 16 + n_taps * 8)

    return MTIFilterResult(
        method=f"mti_{order + 1}pulse",
        iq_filtered=iq_filt,
        spectrum_filtered_lin=None,
        moments=moments,
        notch_width_ms=notch_ms,
        complexity={
            "big_o": f"O(N * {n_taps})",
            "flops_per_gate": flops,
            "memory_bytes_per_gate": mem_bytes,
            "description": (
                f"{order + 1}-pulse binomial MTI FIR canceler with unit white-noise "
                f"power gain (valid length N-{order})."
            ),
        },
    )


# ---------------------------------------------------------------------------
# 2. WSR-88D legacy elliptic IIR high-pass filter with projection init
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_elliptic_iir_design(
    n_pulses: int,
    prf_hz: float,
    wavelength_m: float,
    cutoff_ms: float,
    order: int,
    stopband_db: float,
    passband_ripple_db: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int, float, str]:
    """Cached normalized SOS coefficients, Chornoboy projection basis, and -3 dB notch."""
    v_a = _nyquist_velocity_ms(prf_hz, wavelength_m)
    wn = float(np.clip(cutoff_ms / v_a, 1e-4, 0.49))
    sos = signal.ellip(
        order,
        passband_ripple_db,
        stopband_db,
        wn,
        btype="highpass",
        output="sos",
    )

    # Normalize mean passband power gain to unity (0 dB).
    w_f, h_f = signal.sosfreqz(sos, worN=2048)
    pb_mask = w_f >= min(2.0 * wn * np.pi, 0.5 * np.pi)
    pb_rms_gain = float(np.sqrt(np.mean(np.abs(h_f[pb_mask]) ** 2)))
    sos = sos.copy()
    sos[0, :3] /= pb_rms_gain
    # Note: SciPy Cython sosfilt requires a writable memoryview for `sos`.

    n_sec = sos.shape[0]
    n_states = 2 * n_sec
    if n_pulses > n_states + 1:
        zeros = np.zeros(n_pulses, dtype=np.float64)
        t_mat = np.zeros((n_pulses, n_states), dtype=np.float64)
        col = 0
        for s_idx in range(n_sec):
            for k_idx in range(2):
                zi = np.zeros((n_sec, 2), dtype=np.float64)
                zi[s_idx, k_idx] = 1.0
                t_mat[:, col], _ = signal.sosfilt(sos, zeros, zi=zi)
                col += 1
        u_mat, svs, _ = np.linalg.svd(t_mat, full_matrices=False)
        rank = int(np.sum(svs > 1e-10 * max(float(svs[0]), _EPS)))
        q_nat = np.ascontiguousarray(u_mat[:, :rank], dtype=np.float64)
        q_nat.setflags(write=False)
        zi_base = None
        init_desc = f"Chornoboy projection initialization (rank {rank})"
    else:
        q_nat = None
        zi_base = signal.sosfilt_zi(sos).astype(np.float64)
        zi_base.setflags(write=False)
        rank = 0
        init_desc = "sosfilt_zi first-sample step initialization"

    v_grid = (w_f / np.pi) * v_a
    h_pow = np.abs(h_f / pb_rms_gain) ** 2
    notch_ms = _notch_halfwidth_ms(v_grid, h_pow, level=0.5)
    return sos, q_nat, zi_base, rank, notch_ms, init_desc


def apply_elliptic_iir_clutter_filter(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    cutoff_ms: float = 1.5,
    order: int = 5,
    stopband_db: float = 50.0,
    passband_ripple_db: float = 0.5,
    noise_power_lin: float = 0.0,
) -> MTIFilterResult:
    """Apply WSR-88D legacy elliptic high-pass IIR filter with transient suppression.

    Uses Chornoboy (1993) initial-state projection initialization (exact least-squares
    projection onto the orthogonalized zero-input natural-mode subspace of the SOS
    filter) so finite-CPI step and slope transients do not degrade stopband depth.
    For very short CPIs (``N <= 2 * n_sections + 1``), falls back to steady-state
    ``sosfilt_zi`` step initialization on the first sample. Filter design and
    projection basis are cached by CPI/filter parameters for steady-state timing.
    """
    iq_2d = _as_2d_complex(iq)
    n_gates, n_pulses = iq_2d.shape

    sos, q_nat, zi_base, rank, notch_ms, init_desc = _cached_elliptic_iir_design(
        int(n_pulses),
        float(prf_hz),
        float(wavelength_m),
        float(cutoff_ms),
        int(order),
        float(stopband_db),
        float(passband_ripple_db),
    )

    n_sec = sos.shape[0]
    if q_nat is not None:
        y0 = signal.sosfilt(sos, iq_2d, axis=-1)
        iq_filt = (y0 - (y0 @ q_nat) @ q_nat.T).astype(np.complex128)
    else:
        assert zi_base is not None
        zi = zi_base[:, np.newaxis, :] * iq_2d[:, 0][np.newaxis, :, np.newaxis]
        iq_filt, _ = signal.sosfilt(sos, iq_2d, axis=-1, zi=zi)
        iq_filt = iq_filt.astype(np.complex128)

    moments = _pulse_pair_moments(iq_filt, prf_hz, wavelength_m, noise_power_lin=noise_power_lin)

    # Second-order section filtering (~9 real FLOPs/sample/section * 2 for complex) + rank-R projection.
    flops = int(n_pulses * n_sec * 18 + 4 * n_pulses * max(rank, 1) + 6 * n_pulses)
    mem_bytes = int((2 * n_pulses) * 16 + n_pulses * max(rank, 1) * 8)

    return MTIFilterResult(
        method="elliptic_iir",
        iq_filtered=iq_filt,
        spectrum_filtered_lin=None,
        moments=moments,
        notch_width_ms=notch_ms,
        complexity={
            "big_o": f"O(N * {n_sec} + N * {max(rank, 1)})",
            "flops_per_gate": flops,
            "memory_bytes_per_gate": mem_bytes,
            "description": (
                f"{order}th-order elliptic high-pass IIR filter ({stopband_db:.0f} dB "
                f"stopband, {cutoff_ms:.2f} m/s cutoff) with {init_desc}."
            ),
        },
    )


# ---------------------------------------------------------------------------
# 3. Torres & Zrnić (1999) orthogonal Legendre polynomial regression filter
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_legendre_design(
    n_pulses: int,
    p_ord: int,
    prf_hz: float,
    wavelength_m: float,
) -> tuple[np.ndarray, float, float]:
    """Cached orthonormal Legendre basis Q, power rescale factor, and -3 dB notch."""
    k_cols = p_ord + 1
    v_a = _nyquist_velocity_ms(prf_hz, wavelength_m)
    t = np.linspace(-1.0, 1.0, n_pulses, dtype=np.float64)
    vander = np.polynomial.legendre.legvander(t, p_ord)
    q_basis, _ = np.linalg.qr(vander, mode="reduced")
    q_basis = np.ascontiguousarray(q_basis, dtype=np.float64)
    q_basis.setflags(write=False)
    scale = float(np.sqrt(n_pulses / (n_pulses - k_cols)))

    # Exact average power transfer function across velocity:
    #   G(v) = (N / (N - K)) * (1 - ||Q^T e(v)||^2 / N)
    v_grid = np.linspace(0.0, v_a, 1024)
    n_idx = np.arange(n_pulses, dtype=np.float64)
    steering = np.exp(-1j * np.outer(n_idx, np.pi * v_grid / v_a))
    proj_energy = np.sum(np.abs(q_basis.T @ steering) ** 2, axis=0) / n_pulses
    g_resp = (n_pulses / (n_pulses - k_cols)) * (1.0 - proj_energy)
    notch_ms = _notch_halfwidth_ms(v_grid, g_resp, level=0.5)
    return q_basis, scale, notch_ms


def apply_legendre_regression_filter(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    poly_order: int | None = None,
    noise_power_lin: float = 0.0,
) -> MTIFilterResult:
    """Apply Torres & Zrnić (1999) orthogonal Legendre polynomial regression filter.

    Constructs a discrete orthonormal polynomial basis ``Q`` of shape
    ``(n_pulses, poly_order + 1)``, projects out the clutter subspace
    ``Y = X - (X @ Q) @ Q.T``, and rescales by ``sqrt(N / (N - K))`` so
    passband weather and white-noise powers remain unbiased. Basis and notch
    diagnostics are cached by CPI/order parameters for steady-state timing.

    When ``poly_order`` is ``None``, automatically scales the polynomial order
    with CPI length ``N`` per Torres & Zrnić (1999) to maintain an effective
    WSR-88D ground-clutter notch width (~1.8–2.5 m/s) across ``N``:
    ``max(3, round(1 + 5.8 * (0.37 / v_a) * N))`` (yields order 3 at ``N=32``,
    5 at ``N=64``, 9 at ``N=128``, and 18 at ``N=256``). Pass an explicit
    integer (e.g., ``poly_order=3``) to override.
    """
    iq_2d = _as_2d_complex(iq)
    n_gates, n_pulses = iq_2d.shape
    v_a = _nyquist_velocity_ms(prf_hz, wavelength_m)

    if poly_order is None:
        p_ord = max(3, int(round(1.0 + 5.8 * (0.37 / v_a) * n_pulses)))
        p_ord = min(p_ord, max(n_pulses - 2, 0))
    else:
        p_ord = int(poly_order)

    k_cols = p_ord + 1
    if p_ord < 0 or k_cols >= n_pulses:
        raise ValueError(
            f"Need 0 <= poly_order < n_pulses - 1 ({n_pulses - 1}), got {p_ord}"
        )

    q_basis, scale, notch_ms = _cached_legendre_design(
        int(n_pulses), int(p_ord), float(prf_hz), float(wavelength_m)
    )
    iq_filt = ((iq_2d - (iq_2d @ q_basis) @ q_basis.T) * scale).astype(np.complex128)

    moments = _pulse_pair_moments(iq_filt, prf_hz, wavelength_m, noise_power_lin=noise_power_lin)

    flops = int(4 * n_pulses * k_cols + 8 * n_pulses)
    mem_bytes = int((2 * n_pulses) * 16 + n_pulses * k_cols * 8)

    return MTIFilterResult(
        method="legendre_reg",
        iq_filtered=iq_filt,
        spectrum_filtered_lin=None,
        moments=moments,
        notch_width_ms=notch_ms,
        complexity={
            "big_o": f"O(N * {k_cols})",
            "flops_per_gate": flops,
            "memory_bytes_per_gate": mem_bytes,
            "description": (
                f"Torres & Zrnić (1999) orthogonal Legendre regression filter "
                f"(order {p_ord}, {k_cols} basis vectors, unbiased power rescale)."
            ),
        },
    )


# ---------------------------------------------------------------------------
# 4. Siggia & Passarelli (2004) GMAP adaptive spectral clutter filter
# ---------------------------------------------------------------------------


def _gmap_filter_single_gate(
    s_spec: np.ndarray,
    psd: np.ndarray,
    vel_axis_ms: np.ndarray,
    v_a: float,
    dv_ms: float,
    sigma_v_clutter_init_ms: float,
    sigma_win_ms: float,
    nf_bin: float,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], float]:
    """Run Siggia & Passarelli (2004) GMAP on one range gate.

    Returns ``(s_filt, psd_recon, (power_lin, vel_ms, sw_ms), notch_halfwidth_ms)``.
    """
    n_pulses = psd.shape[0]
    dc = n_pulses // 2
    max_p = float(np.max(psd))
    if max_p <= _EPS:
        return (
            np.zeros_like(s_spec),
            np.zeros_like(psd),
            (0.0, 0.0, 0.0),
            0.0,
        )

    nf_safe = max(nf_bin, 0.0)
    max_half_bins = max(1, int(np.floor(0.20 * v_a / dv_ms)))

    # Effective clutter width includes the Doppler window main-lobe broadening.
    sigma_eff_init = float(np.sqrt(sigma_v_clutter_init_ms ** 2 + sigma_win_ms ** 2))
    sigma_eff_init = max(sigma_eff_init, 0.75 * dv_ms)

    # Local flanking spectrum right outside the narrow DC clutter+window main lobe
    # so wide zero-velocity weather (sigma_v >= 1.5 m/s) has high flank power relative
    # to DC and does not falsely trigger clutter removal.
    core_half_bins = max(1, int(np.ceil(1.6 * sigma_eff_init / dv_ms)))
    flank_lo = max(core_half_bins + 1, 2)
    flank_hi = min(max(flank_lo + 2, int(np.ceil(3.0 * sigma_eff_init / dv_ms)) + 1), max_half_bins + 2)
    abs_bin_dist = np.abs(np.arange(n_pulses) - dc)
    flank_mask = (abs_bin_dist >= flank_lo) & (abs_bin_dist <= flank_hi)
    if not np.any(flank_mask):
        flank_mask = (abs_bin_dist >= 2) & (abs_bin_dist <= min(5, max_half_bins))

    p_dc = float(np.max(psd[max(0, dc - 1) : min(n_pulses, dc + 2)]))
    flank_vals = psd[flank_mask]
    flank_ref_raw = float(np.percentile(flank_vals, 75)) if flank_vals.size > 0 else nf_safe

    # Trigger clutter removal only when a prominent narrow peak exists at DC relative
    # to the immediate flanking spectrum and noise floor (4.5x ~ +6.5 dB).
    # Also catch high-CSR realizations whose clutter lobe is slightly shifted/broadened
    # into the inner flank (steep monotonic drop > 12 dB from peak to outer flank).
    flank_ref = max(flank_ref_raw, nf_safe, 1e-12 * max_p)
    noise_ref = max(nf_safe, 1e-12 * max_p)
    outer_lo = min(flank_hi + 1, max_half_bins)
    outer_hi = min(outer_lo + 2, max_half_bins + 2)
    outer_mask = (abs_bin_dist >= outer_lo) & (abs_bin_dist <= outer_hi)
    outer_med = float(np.median(psd[outer_mask])) if np.any(outer_mask) else flank_ref_raw
    steep_dc_drop = (p_dc > 16.0 * max(outer_med, nf_safe, 1e-12 * max_p)) and (
        p_dc > 2.5 * flank_ref
    )
    has_clutter = ((p_dc > 5.0 * flank_ref) or steep_dc_drop) and (p_dc > 2.5 * noise_ref)
    flank_med = float(np.median(flank_vals)) if flank_vals.size > 0 else nf_safe

    if not has_clutter:
        moments = _circular_gaussian_moments(
            psd - nf_safe,
            vel_axis_ms,
            v_a,
            sigma_win_ms=sigma_win_ms,
            noise_floor_bin=nf_safe,
        )
        return s_spec.copy(), psd.copy(), moments, 0.0

    # Estimate empirical clutter width from the inner DC lobe (capped tightly around
    # sigma_eff_init so overlapping weather does not inflate the clutter width).
    core_mask = abs_bin_dist <= min(3, max_half_bins)
    c_excess = np.maximum(psd[core_mask] - max(flank_med, nf_safe), 0.0)
    v_core = vel_axis_ms[core_mask]
    if float(np.sum(c_excess)) > _EPS:
        sigma_emp = float(np.sqrt(np.sum(c_excess * v_core ** 2) / np.sum(c_excess)))
        sigma_eff = float(np.clip(max(sigma_emp, sigma_eff_init), sigma_eff_init, 1.8 * sigma_eff_init))
    else:
        sigma_eff = sigma_eff_init

    # Initial clutter notch width where Gaussian clutter model exceeds local floor.
    c_amp = max(p_dc - flank_med, 0.0)
    c_model = c_amp * np.exp(-0.5 * (vel_axis_ms / sigma_eff) ** 2)
    # Use a small relative floor on zero-noise pure clutter so the notch covers the
    # Blackman main-lobe down to ~ -55 dB.
    init_floor = max(flank_med, nf_safe, 1e-6 * c_amp)
    notch_mask = (c_model >= init_floor) & (abs_bin_dist <= max_half_bins)
    notch_mask[dc] = True
    if n_pulses >= 5:
        notch_mask[max(0, dc - 1) : min(n_pulses, dc + 2)] = True

    # Ensure contiguous symmetric initial notch up to the furthest flagged bin.
    half_bins = int(np.max(abs_bin_dist[notch_mask]))
    half_bins = min(max(half_bins, 1), max_half_bins)
    notch_mask = abs_bin_dist <= half_bins

    # Expand past any residual steeply falling clutter skirt before fitting weather
    # so high-CSR realizations (e.g., 50 dB) do not mistake a -27 dB skirt bin for
    # a flanking weather peak and interpolate fake power back into DC.
    while half_bins < max_half_bins:
        expanded_skirt = False
        for k, k_out in (
            (dc - half_bins - 1, dc - half_bins - 2),
            (dc + half_bins + 1, dc + half_bins + 2),
        ):
            if 0 <= k < n_pulses and 0 <= k_out < n_pulses:
                if (
                    psd[k] > max(nf_safe * 4.0, 1e-5 * p_dc, 1e-12 * max_p)
                    and psd[k] > 4.0 * max(psd[k_out], nf_safe, 1e-12 * max_p)
                ):
                    expanded_skirt = True
                    break
        if expanded_skirt:
            half_bins += 1
        else:
            break
    notch_mask = abs_bin_dist <= half_bins

    # Iterative GMAP: fit weather Gaussian from surviving bins, reconstruct notched
    # bins via EM expectation, and expand the notch if adjacent residual exceeds the
    # fitted weather + noise model.
    psd_recon = psd.copy()
    wx_model = np.zeros_like(psd)

    # Initial fill for notched bins: median of the immediate surviving flanking pair.
    def _immediate_flank_level(mask: np.ndarray) -> float:
        hb = int(np.max(abs_bin_dist[mask]))
        edge_mask = (abs_bin_dist >= hb + 1) & (abs_bin_dist <= min(hb + 3, n_pulses // 2))
        if np.any(edge_mask):
            return float(np.median(psd[edge_mask]))
        surv = ~mask
        return float(np.median(psd[surv])) if np.any(surv) else nf_safe

    edge_init = _immediate_flank_level(notch_mask)
    psd_recon[notch_mask] = np.minimum(psd[notch_mask], edge_init)

    n_iters = max(int(max_iter), 1)
    for _ in range(n_iters):
        # Inner EM loop (4 steps) to recover the true weather Gaussian peak across
        # the notched DC gap when weather is centered near v = 0 m/s.
        surv_mask = ~notch_mask
        surv_excess = np.maximum(psd[surv_mask] - nf_safe, 0.0)
        surv_p = float(np.sum(surv_excess))
        if surv_p <= _EPS:
            wx_model = np.zeros_like(psd)
            psd_recon = np.where(notch_mask, nf_safe, psd)
            break

        # Detect whether surviving bins contain real weather above pure noise/sidelobes.
        surv_peak = float(np.max(psd[surv_mask]))
        surv_med = float(np.median(psd[surv_mask]))
        if surv_peak <= max(2.5 * nf_safe, 3.0 * surv_med) and nf_safe > 0.0:
            # Surviving bins are flat white noise — no weather to interpolate across DC.
            wx_model = np.zeros_like(psd)
            psd_recon = np.where(notch_mask, np.minimum(psd, nf_safe), psd)
            break

        # Check if zero-noise pure clutter has only tiny sidelobes far from DC.
        if nf_safe <= _EPS and surv_peak < 1e-3 * p_dc:
            wx_model = np.zeros_like(psd)
            psd_recon = np.where(notch_mask, 0.0, psd)
            break

        work = psd_recon.copy()
        for _em in range(4):
            w_p, w_v, w_sw_corr = _circular_gaussian_moments(
                work - nf_safe,
                vel_axis_ms,
                v_a,
                sigma_win_ms=0.0,
                noise_floor_bin=nf_safe,
            )
            # Re-evaluate wrapped Gaussian on the windowed PSD scale (including window width).
            w_sw_obs = max(w_sw_corr, 0.75 * dv_ms)
            wx_model = _wrapped_gaussian_psd(vel_axis_ms, w_p, w_v, w_sw_obs, v_a)
            work[notch_mask] = np.minimum(psd[notch_mask], wx_model[notch_mask] + nf_safe)

        psd_recon = work

        # Check notch-adjacent bins for un-suppressed clutter leakage (> 6 dB over model).
        expanded = False
        if half_bins < max_half_bins:
            adj_idx = [k for k in (dc - half_bins - 1, dc + half_bins + 1) if 0 <= k < n_pulses]
            for k in adj_idx:
                model_k = max(float(wx_model[k]) + nf_safe, 1e-6 * p_dc, 1e-12 * max_p)
                if psd[k] > 4.0 * model_k:
                    expanded = True
                    break
        if expanded:
            half_bins += 1
            notch_mask = abs_bin_dist <= half_bins
            psd_recon[notch_mask] = np.minimum(psd[notch_mask], wx_model[notch_mask] + nf_safe)
        else:
            break

    # Zero-phase spectral gain g in [0, 1] preserves surviving phases and ensures
    # exact Parseval consistency between spectrum_filtered_lin and iq_filtered.
    gain = np.sqrt(np.clip(psd_recon / np.maximum(psd, _EPS), 0.0, 1.0))
    s_filt = s_spec * gain

    moments = _circular_gaussian_moments(
        psd_recon - nf_safe,
        vel_axis_ms,
        v_a,
        sigma_win_ms=sigma_win_ms,
        noise_floor_bin=nf_safe,
    )
    notch_hw_ms = float(half_bins * dv_ms)
    return s_filt, psd_recon, moments, notch_hw_ms


def apply_gmap_spectral_filter(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    sigma_v_clutter_init_ms: float = 0.4,
    noise_power_lin: float = 1.0,
    window: str = "blackman",
    max_iter: int = 8,
) -> MTIFilterResult:
    """Apply Siggia & Passarelli (2004) operational WSR-88D GMAP spectral filter.

    Uses a power-normalized Doppler window, iteratively identifies and removes
    narrowband clutter bins around DC, reconstructs the removed weather bins via
    EM wrapped-Gaussian spectral interpolation from surviving flanking bins, and
    returns both the reconstructed PSD and inverse-FFT filtered slow-time I/Q.
    """
    iq_2d = _as_2d_complex(iq)
    n_gates, n_pulses = iq_2d.shape
    w_norm, sigma_win_ms, vel_axis_ms, v_a, dv_ms = _cached_gmap_axis(
        int(n_pulses), window.lower(), float(prf_hz), float(wavelength_m)
    )
    s_spec = np.fft.fftshift(
        np.fft.ifft(iq_2d * w_norm[np.newaxis, :], axis=-1) * np.sqrt(n_pulses),
        axes=-1,
    )
    psd = (np.abs(s_spec) ** 2) / n_pulses
    nf_bin = max(float(noise_power_lin), 0.0) / n_pulses

    s_filt = np.zeros_like(s_spec, dtype=np.complex128)
    spec_filt_lin = np.zeros_like(psd, dtype=np.float64)
    power_lin = np.zeros(n_gates, dtype=np.float64)
    vel_ms = np.zeros(n_gates, dtype=np.float64)
    sw_ms = np.zeros(n_gates, dtype=np.float64)
    active_notches: list[float] = []

    for g in range(n_gates):
        sf_g, pf_g, (p_g, v_g, s_g), nhw_g = _gmap_filter_single_gate(
            s_spec=s_spec[g],
            psd=psd[g],
            vel_axis_ms=vel_axis_ms,
            v_a=v_a,
            dv_ms=dv_ms,
            sigma_v_clutter_init_ms=sigma_v_clutter_init_ms,
            sigma_win_ms=sigma_win_ms,
            nf_bin=nf_bin,
            max_iter=max_iter,
        )
        s_filt[g] = sf_g
        spec_filt_lin[g] = pf_g
        power_lin[g] = p_g
        vel_ms[g] = v_g
        sw_ms[g] = s_g
        if nhw_g > 0.0:
            active_notches.append(nhw_g)

    # Exact Parseval-preserving inverse transform back to slow-time.
    iq_filt = (np.fft.fft(np.fft.ifftshift(s_filt, axes=-1), axis=-1) / np.sqrt(n_pulses)).astype(
        np.complex128
    )
    power_db = 10.0 * np.log10(np.maximum(power_lin, _MIN_LOG_DB_POWER))
    notch_width_ms = float(np.mean(active_notches)) if active_notches else 0.0

    # 2 FFTs (~5 N log2 N complex ops) + iterative Gaussian EM (~20 N per iter).
    n_log2 = float(np.log2(max(n_pulses, 2)))
    flops = int(10 * n_pulses * n_log2 + n_pulses * (24 * max_iter + 16))
    mem_bytes = int(3 * n_pulses * 16 + 3 * n_pulses * 8)

    return MTIFilterResult(
        method="gmap_spectral",
        iq_filtered=iq_filt,
        spectrum_filtered_lin=spec_filt_lin,
        moments={
            "power_lin": power_lin,
            "power_db": power_db,
            "velocity_ms": vel_ms,
            "spectrum_width_ms": sw_ms,
        },
        notch_width_ms=notch_width_ms,
        complexity={
            "big_o": f"O(N log N + {max_iter} * N)",
            "flops_per_gate": flops,
            "memory_bytes_per_gate": mem_bytes,
            "description": (
                f"Siggia & Passarelli (2004) GMAP adaptive spectral filter "
                f"({window} window, EM Gaussian weather reconstruction, max_iter={max_iter})."
            ),
        },
    )


# ---------------------------------------------------------------------------
# 5. Convenience runner & rigorous evaluation harness
# ---------------------------------------------------------------------------


def run_all_mti_baselines(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    noise_power_lin: float = 1.0,
    **kwargs,
) -> dict[str, MTIFilterResult]:
    """Run all five classical clutter-suppression baselines and return results dict."""
    return {
        "mti_2pulse": apply_binomial_mti(
            iq, prf_hz, wavelength_m, order=1, noise_power_lin=noise_power_lin
        ),
        "mti_3pulse": apply_binomial_mti(
            iq, prf_hz, wavelength_m, order=2, noise_power_lin=noise_power_lin
        ),
        "elliptic_iir": apply_elliptic_iir_clutter_filter(
            iq,
            prf_hz,
            wavelength_m,
            cutoff_ms=kwargs.get("cutoff_ms", 1.5),
            order=kwargs.get("ellip_order", 5),
            stopband_db=kwargs.get("stopband_db", 50.0),
            passband_ripple_db=kwargs.get("passband_ripple_db", 0.5),
            noise_power_lin=noise_power_lin,
        ),
        "legendre_reg": apply_legendre_regression_filter(
            iq,
            prf_hz,
            wavelength_m,
            poly_order=kwargs.get("poly_order", None),
            noise_power_lin=noise_power_lin,
        ),
        "gmap_spectral": apply_gmap_spectral_filter(
            iq,
            prf_hz,
            wavelength_m,
            sigma_v_clutter_init_ms=kwargs.get("sigma_v_clutter_init_ms", 0.4),
            noise_power_lin=noise_power_lin,
            window=kwargs.get("window", "blackman"),
            max_iter=kwargs.get("max_iter", 8),
        ),
    }


def evaluate_clutter_suppression(
    iq_weather: np.ndarray,
    iq_clutter: np.ndarray,
    iq_noise: np.ndarray,
    filter_fn: Callable[..., MTIFilterResult],
    prf_hz: float,
    wavelength_m: float,
    noise_power_lin: float = 1.0,
    **filter_kwargs,
) -> dict:
    """Evaluate a clutter filter on weather + clutter + noise components.

    Runs ``filter_fn`` on ``iq_total = iq_weather + iq_clutter + iq_noise``,
    on ``iq_clutter`` alone (for clean clutter attenuation ``CA`` and residual),
    on ``iq_weather + iq_noise`` (reference weather preservation), and on
    ``iq_weather`` / ``iq_noise`` alone to compute the exact improvement factor ``I``.
    """
    w_2d = _as_2d_complex(iq_weather)
    c_2d = _as_2d_complex(iq_clutter)
    n_2d = _as_2d_complex(iq_noise)
    if not (w_2d.shape == c_2d.shape == n_2d.shape):
        raise ValueError(
            f"Shape mismatch: weather {w_2d.shape}, clutter {c_2d.shape}, noise {n_2d.shape}"
        )

    v_a = _nyquist_velocity_ms(prf_hz, wavelength_m)
    iq_total = w_2d + c_2d + n_2d

    res_total = filter_fn(
        iq_total, prf_hz, wavelength_m, noise_power_lin=noise_power_lin, **filter_kwargs
    )
    # Pass noise_power_lin consistently to clutter-only evaluation so adaptive
    # filters (GMAP) use the same noise-floor reference as on the composite scene.
    res_clutter = filter_fn(
        c_2d, prf_hz, wavelength_m, noise_power_lin=noise_power_lin, **filter_kwargs
    )
    res_wx_only = filter_fn(
        w_2d, prf_hz, wavelength_m, noise_power_lin=0.0, **filter_kwargs
    )
    res_noise_only = filter_fn(
        n_2d, prf_hz, wavelength_m, noise_power_lin=0.0, **filter_kwargs
    )

    p_c_in = float(np.mean(np.abs(c_2d) ** 2))
    p_c_out = float(np.mean(np.abs(res_clutter.iq_filtered) ** 2))
    p_w_in = float(np.mean(np.abs(w_2d) ** 2))
    p_w_out = float(np.mean(np.abs(res_wx_only.iq_filtered) ** 2))
    p_n_in = float(np.mean(np.abs(n_2d) ** 2))
    p_n_out = float(np.mean(np.abs(res_noise_only.iq_filtered) ** 2))

    if p_c_in > _EPS:
        clutter_attenuation_db = float(10.0 * np.log10(p_c_in / max(p_c_out, _EPS)))
        gate_p_c_in = np.mean(np.abs(c_2d) ** 2, axis=-1)
        gate_p_c_out = np.mean(np.abs(res_clutter.iq_filtered) ** 2, axis=-1)
        valid_c = gate_p_c_in > _EPS
        if np.any(valid_c):
            gate_ca_db = 10.0 * np.log10(
                gate_p_c_in[valid_c] / np.maximum(gate_p_c_out[valid_c], _EPS)
            )
            median_gate_ca_db = float(np.median(gate_ca_db))
            p10_gate_ca_db = float(np.percentile(gate_ca_db, 10))
        else:
            median_gate_ca_db = clutter_attenuation_db
            p10_gate_ca_db = clutter_attenuation_db
        zero_doppler_residual_db = _blackman_dc_residual_db(
            c_2d, res_clutter.iq_filtered, prf_hz, wavelength_m, half_band_ms=1.5
        )
    else:
        clutter_attenuation_db = 0.0
        median_gate_ca_db = 0.0
        p10_gate_ca_db = 0.0
        zero_doppler_residual_db = 0.0

    cn_in = p_c_in + p_n_in
    cn_out = p_c_out + p_n_out
    if p_w_in > _EPS and cn_in > _EPS and cn_out > _EPS:
        scnr_in = p_w_in / cn_in
        scnr_out = max(p_w_out, _EPS) / cn_out
        improvement_factor_db = float(10.0 * np.log10(scnr_out / scnr_in))
    else:
        improvement_factor_db = 0.0

    # Ground-truth weather moments from clean iq_weather.
    wx_true = _pulse_pair_moments(w_2d, prf_hz, wavelength_m, noise_power_lin=0.0)
    valid_wx = wx_true["power_lin"] > 1e-20

    if np.any(valid_wx):
        p_true_g = wx_true["power_lin"][valid_wx]
        p_est_g = np.maximum(res_total.moments["power_lin"][valid_wx], _MIN_LOG_DB_POWER)
        err_db = 10.0 * np.log10(p_est_g / p_true_g)
        weather_power_bias_db = float(np.mean(err_db))
        weather_power_mae_db = float(np.mean(np.abs(err_db)))

        vel_err = _wrap_vel_diff(
            res_total.moments["velocity_ms"][valid_wx],
            wx_true["velocity_ms"][valid_wx],
            v_a,
        )
        weather_vel_rmse_ms = float(np.sqrt(np.mean(vel_err ** 2)))
        weather_sw_bias_ms = float(
            np.mean(
                res_total.moments["spectrum_width_ms"][valid_wx]
                - wx_true["spectrum_width_ms"][valid_wx]
            )
        )
    else:
        weather_power_bias_db = 0.0
        weather_power_mae_db = 0.0
        weather_vel_rmse_ms = 0.0
        weather_sw_bias_ms = 0.0

    return {
        "method": res_total.method,
        "clutter_attenuation_db": clutter_attenuation_db,
        "median_gate_ca_db": median_gate_ca_db,
        "p10_gate_ca_db": p10_gate_ca_db,
        "improvement_factor_db": improvement_factor_db,
        "weather_power_bias_db": weather_power_bias_db,
        "weather_power_mae_db": weather_power_mae_db,
        "weather_vel_rmse_ms": weather_vel_rmse_ms,
        "weather_sw_bias_ms": weather_sw_bias_ms,
        "zero_doppler_residual_db": zero_doppler_residual_db,
        "notch_width_ms": float(res_total.notch_width_ms),
        "complexity": res_total.complexity,
    }
