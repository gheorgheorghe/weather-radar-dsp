"""Coherent S-band WSR-88D clutter-modulation physics simulator & KDDC bridge.

Implements exact float64/complex128 baseband slow-time I/Q synthesis for:
- Zrnić (1975) periodic-wrapped Gaussian weather and ground-clutter spectra,
  including compound-Gaussian / K-distributed amplitude texture modulation.
- Discrete rotating 3-blade wind-turbine micro-Doppler phase integration with
  specular blade-flash aspect weighting and coherent tower clutter.
- Range-Doppler scene cubes with multipath turbine range tails.
- Exact Doviak & Zrnić (1993) lag-0/lag-1 pulse-pair moment estimators.
- Parseval-exact windowed Range-Doppler Map (RDM) computation.
- Empirical KDDC Level-II moment loading and turbine-anchored synthetic PPI
  simulation bridged directly to USGS USWTDB turbine coordinates.

Sign convention (strictly consistent across synthesis, pulse-pair, and RDM):
- Meteorological convention: receding target (v > 0) increases range
  R(t) = R0 + v * t, producing baseband phase exp(-j * 4*pi*v*t / lambda).
- Pulse-pair lag-1 autocorrelation: R(1) = mean(conj(s[:-1]) * s[1:]),
  yielding v_hat = -(v_a / pi) * angle(R(1)).
- Doppler FFT (compute_rdm): vel_axis_ms is strictly ascending from -v_a
  toward +v_a, with a receding target (v > 0) peaking at +v.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyart
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.signal import windows as sp_windows

from weather_dsp.clutter_baselines import KDDC_STORM_ROIS, KDDC_WIND_FARM_ROIS
from weather_dsp.external_validation import RADAR_SITES, radar_km_to_latlon

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KDDC_RAW_PATH = _REPO_ROOT / "data" / "raw" / "KDDC20160524_232840_V06.gz"
DEFAULT_KDDC_TURBINES_PATH = _REPO_ROOT / "data" / "external" / "usgs_kddc_turbines_le2016.json"
DEFAULT_KDDC_ELEVATIONS_PATH = _REPO_ROOT / "data" / "external" / "kddc_turbine_elevations.json"
_SUPPORTED_WINDOWS = ("rect", "hann", "blackman", "blackman_harris")
_EPS = 1e-18


@dataclass(frozen=True)
class RadarCoherentConfig:
    """Coherent S-band WSR-88D radar parameters (default: KDDC V06 split-cut)."""

    wavelength_m: float = 0.107
    prf_hz: float = 1222.8
    n_pulses: int = 128
    beamwidth_deg: float = 0.95
    scan_rate_deg_s: float = 18.0
    range_spacing_m: float = 250.0

    @property
    def v_nyquist_ms(self) -> float:
        """Unambiguous Nyquist velocity v_a = lambda * PRF / 4 (m/s)."""
        return self.wavelength_m * self.prf_hz / 4.0

    @property
    def sigma_v_scan_ms(self) -> float:
        """Antenna-scanning Doppler spectrum width for discrete scatterers (m/s).

        From Doviak & Zrnić (1993):
            sigma_v_scan = (omega_az * lambda * sqrt(ln 2)) / (2 * pi * theta_B)
        """
        omega_rad_s = math.radians(self.scan_rate_deg_s)
        theta_b_rad = math.radians(self.beamwidth_deg)
        return (omega_rad_s * self.wavelength_m * math.sqrt(math.log(2.0))) / (
            2.0 * math.pi * theta_b_rad
        )

    def sigma_v_scan_distributed_ms(self) -> float:
        """Antenna-scanning spectrum width for distributed ground scatterers (m/s).

        For volume/area-filling scatterers experiencing two-way Gaussian beam
        weighting, sigma_v_scan is reduced by sqrt(2) relative to a point target.
        """
        return self.sigma_v_scan_ms / math.sqrt(2.0)


@dataclass(frozen=True)
class TurbineParams:
    """Physical geometry and scattering parameters for a horizontal-axis turbine."""

    rotor_radius_m: float = 54.0
    n_blades: int = 3
    rpm: float = 14.0
    yaw_deg: float = 60.0
    tower_rcs_ratio: float = 0.55
    blade_segments: int = 24
    initial_phase_rad: float = 0.0
    multipath_tail_gates: int = 3
    multipath_decay: float = 0.25


@dataclass
class ClutterSceneCube:
    """Multi-gate coherent radar baseband I/Q cube for clutter studies."""

    cfg: RadarCoherentConfig
    range_km: np.ndarray
    iq_weather: np.ndarray
    iq_clutter: np.ndarray
    iq_noise: np.ndarray
    iq_total: np.ndarray
    clutter_mask: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


def _next_pow2(n: int) -> int:
    """Smallest power of two >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _as_gate_array(val: float | np.ndarray, n_gates: int, name: str) -> np.ndarray:
    """Broadcast a scalar or 1D array to float64 shape (n_gates,)."""
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_gates, float(arr), dtype=np.float64)
    if arr.shape == (n_gates,):
        return arr
    raise ValueError(f"{name} must be scalar or shape ({n_gates},), got {arr.shape}")


def _get_analysis_window(n_pulses: int, window: str) -> np.ndarray:
    """Return periodic DFT analysis window of length n_pulses."""
    if window == "rect":
        return np.ones(n_pulses, dtype=np.float64)
    if window == "hann":
        return sp_windows.hann(n_pulses, sym=False).astype(np.float64)
    if window == "blackman":
        return sp_windows.blackman(n_pulses, sym=False).astype(np.float64)
    if window == "blackman_harris":
        return sp_windows.blackmanharris(n_pulses, sym=False).astype(np.float64)
    raise ValueError(f"Unsupported window '{window}'; expected one of {_SUPPORTED_WINDOWS}")


def synthesize_gaussian_iq(
    n_pulses: int,
    prf_hz: float,
    wavelength_m: float,
    power_lin: float | np.ndarray,
    mean_vel_ms: float | np.ndarray,
    sigma_v_ms: float | np.ndarray,
    n_gates: int = 1,
    seed: int = 0,
    texture_shape_nu: float | None = None,
) -> np.ndarray:
    """Synthesize coherent complex128 I/Q with Zrnić (1975) wrapped Gaussian PSD.

    Uses oversampled periodic-wrapped Gaussian PSD inverse FFT when
    sigma_v_ms is narrower than the native CPI Doppler bin width so that narrow
    clutter spectra retain exact continuous-time autocorrelation and width.
    When ``texture_shape_nu`` is provided, each gate's amplitude is scaled by
    ``sqrt(Gamma(nu, 1/nu))`` yielding compound-Gaussian (K-distributed) clutter
    with preserved expected power ``E[mean(|s|^2)] == power_lin``.
    """
    if n_pulses <= 0 or n_gates <= 0:
        raise ValueError("n_pulses and n_gates must be positive")
    if prf_hz <= 0.0 or wavelength_m <= 0.0:
        raise ValueError("prf_hz and wavelength_m must be positive")
    if texture_shape_nu is not None and texture_shape_nu <= 0.0:
        raise ValueError("texture_shape_nu must be positive when provided")

    p_arr = _as_gate_array(power_lin, n_gates, "power_lin")
    v_arr = _as_gate_array(mean_vel_ms, n_gates, "mean_vel_ms")
    sw_arr = _as_gate_array(sigma_v_ms, n_gates, "sigma_v_ms")

    if np.any(p_arr < 0.0):
        raise ValueError("power_lin must be non-negative")
    if np.any(sw_arr < 0.0):
        raise ValueError("sigma_v_ms must be non-negative")

    rng = np.random.default_rng(seed)
    iq = np.zeros((n_gates, n_pulses), dtype=np.complex128)
    v_a = wavelength_m * prf_hz / 4.0
    t = np.arange(n_pulses, dtype=np.float64) / prf_hz

    zero_mask = (p_arr <= 0.0)
    tone_mask = (~zero_mask) & (sw_arr <= 1e-12)
    gauss_mask = (~zero_mask) & (~tone_mask)

    # Pure complex tone branch (sigma_v == 0)
    if np.any(tone_mask):
        idx = np.flatnonzero(tone_mask)
        phi0 = rng.uniform(0.0, 2.0 * np.pi, size=idx.size)
        phase = (-4.0 * np.pi / wavelength_m) * v_arr[idx, None] * t[None, :] + phi0[:, None]
        iq[idx] = np.sqrt(p_arr[idx, None]) * np.exp(1j * phase)

    # Group Gaussian gates by oversampled FFT size so batch synthesis stays fast
    # while resolving narrow spectra (e.g. sigma_v ~ 0.27 m/s at N=128).
    if np.any(gauss_mask):
        g_idx = np.flatnonzero(gauss_mask)
        dv_native = 2.0 * v_a / float(n_pulses)
        n_os_per_gate = np.empty(g_idx.size, dtype=np.int64)
        for i, sw in enumerate(sw_arr[g_idx]):
            if sw < 0.75 * dv_native:
                target_n = int(math.ceil(3.0 * (2.0 * v_a) / max(sw, 1e-4)))
                n_os_per_gate[i] = min(_next_pow2(max(n_pulses, target_n)), 16384)
            else:
                n_os_per_gate[i] = n_pulses

        for n_os in np.unique(n_os_per_gate):
            n_os_int = int(n_os)
            sel = g_idx[n_os_per_gate == n_os]
            # Velocity associated with numpy fft(spec)/sqrt(N) bins:
            # fft kernel is exp(-j*2*pi*f_k*t) = exp(-j*4*pi*v_k*t/lambda)
            # => v_k = +f_k * lambda / 2 (receding v > 0 maps to +f_k).
            f_bins = np.fft.fftfreq(n_os_int, d=1.0 / prf_hz)
            v_bins = f_bins * (wavelength_m / 2.0)

            p_sel = p_arr[sel]
            v_sel = v_arr[sel]
            sw_sel = sw_arr[sel]

            # Wrap velocity into (-v_a, v_a] and sum periodic Gaussian replicas.
            # Process in chunks to keep peak memory bounded on large PPI arrays.
            chunk_size = max(1, min(sel.size, 262144 // max(n_os_int, 1)))
            for start in range(0, sel.size, chunk_size):
                end = min(start + chunk_size, sel.size)
                c_idx = sel[start:end]
                pc = p_sel[start:end]
                vc = v_sel[start:end]
                swc = sw_sel[start:end]

                # Center wrapped mean velocity
                vc_wrap = ((vc + v_a) % (2.0 * v_a)) - v_a
                max_sw = float(np.max(swc))
                n_wrap = max(2, int(math.ceil(6.0 * max_sw / (2.0 * v_a))))

                psd = np.zeros((c_idx.size, n_os_int), dtype=np.float64)
                inv_two_sw2 = 0.5 / (swc[:, None] ** 2)
                for m in range(-n_wrap, n_wrap + 1):
                    dv = v_bins[None, :] - vc_wrap[:, None] + (2.0 * m * v_a)
                    psd += np.exp(-(dv ** 2) * inv_two_sw2)

                psd_sum = np.sum(psd, axis=1, keepdims=True)
                psd_norm = np.where(psd_sum > 0.0, psd / np.maximum(psd_sum, _EPS), 0.0)

                # Zrnić (1975): complex Gaussian spectral amplitudes give
                # |Z|^2 ~ Exp(1) and uniform random phase in [0, 2*pi).
                z_re = rng.standard_normal((c_idx.size, n_os_int))
                z_im = rng.standard_normal((c_idx.size, n_os_int))
                z_spec = (z_re + 1j * z_im) * (1.0 / math.sqrt(2.0))

                spec = np.sqrt(psd_norm * (float(n_os_int) * pc[:, None])) * z_spec
                x_os = np.fft.fft(spec, axis=1) * (1.0 / math.sqrt(float(n_os_int)))
                iq[c_idx] = x_os[:, :n_pulses]

    # Compound-Gaussian / K-distributed per-gate texture modulation
    if texture_shape_nu is not None:
        nu = float(texture_shape_nu)
        texture = rng.gamma(shape=nu, scale=1.0 / nu, size=(n_gates, 1))
        iq *= np.sqrt(texture)

    return iq


def synthesize_ground_clutter_iq(
    cfg: RadarCoherentConfig,
    power_lin: float | np.ndarray,
    sigma_v_int_ms: float = 0.25,
    n_gates: int = 1,
    seed: int = 0,
    texture_shape_nu: float | None = None,
    distributed_scan: bool = False,
) -> np.ndarray:
    """Synthesize zero-mean coherent ground/foliage clutter I/Q.

    Combines antenna-scanning broadening and intrinsic scatterer motion in
    quadrature: ``sigma_v_tot = sqrt(sigma_v_scan^2 + sigma_v_int^2)``.
    """
    if sigma_v_int_ms < 0.0:
        raise ValueError("sigma_v_int_ms must be non-negative")
    sigma_scan = (
        cfg.sigma_v_scan_distributed_ms() if distributed_scan else cfg.sigma_v_scan_ms
    )
    sigma_tot = math.hypot(sigma_scan, float(sigma_v_int_ms))
    return synthesize_gaussian_iq(
        n_pulses=cfg.n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=power_lin,
        mean_vel_ms=0.0,
        sigma_v_ms=sigma_tot,
        n_gates=n_gates,
        seed=seed,
        texture_shape_nu=texture_shape_nu,
    )


def synthesize_turbine_iq(
    cfg: RadarCoherentConfig,
    turbine: TurbineParams,
    total_power_lin: float,
    sigma_v_tower_int_ms: float = 0.15,
    seed: int = 0,
) -> dict[str, Any]:
    """Synthesize coherent slow-time I/Q for a rotating multi-blade wind turbine.

    Integrates carrier phase exp(-j * 4*pi/lambda * r_los(t)) in float64 across
    ``n_blades * blade_segments`` discrete blade scatterers with specular
    blade-flash aspect weighting ``0.35 + 0.65 * |cos(Omega*t + psi_b)|^4``
    peaking when a blade sweeps perpendicular to the radar line of sight.
    Combines the normalized blade return with coherent stationary tower clutter.
    """
    if total_power_lin < 0.0:
        raise ValueError("total_power_lin must be non-negative")
    if not (0.0 <= turbine.tower_rcs_ratio <= 1.0):
        raise ValueError("turbine.tower_rcs_ratio must lie in [0, 1]")
    if turbine.n_blades <= 0 or turbine.blade_segments <= 0:
        raise ValueError("turbine.n_blades and turbine.blade_segments must be positive")

    tower_power_lin = float(turbine.tower_rcs_ratio) * float(total_power_lin)
    blade_power_lin = (1.0 - float(turbine.tower_rcs_ratio)) * float(total_power_lin)

    omega = 2.0 * math.pi * float(turbine.rpm) / 60.0
    yaw_rad = math.radians(float(turbine.yaw_deg))
    sin_yaw = math.sin(yaw_rad)
    v_tip_max_radial_ms = abs(omega * float(turbine.rotor_radius_m) * sin_yaw)
    flash_freq_hz = float(turbine.n_blades) * abs(float(turbine.rpm)) / 60.0

    # Coherent tower clutter (includes antenna scan broadening + small sway)
    iq_tower = synthesize_ground_clutter_iq(
        cfg=cfg,
        power_lin=tower_power_lin,
        sigma_v_int_ms=sigma_v_tower_int_ms,
        n_gates=1,
        seed=seed,
        distributed_scan=False,
    )[0]

    # Exact float64 slow-time blade scatterer phase integral
    t = np.arange(cfg.n_pulses, dtype=np.float64) / cfg.prf_hz
    r_k = ((np.arange(turbine.blade_segments, dtype=np.float64) + 0.5) / turbine.blade_segments) * float(
        turbine.rotor_radius_m
    )
    k_wave = 4.0 * math.pi / cfg.wavelength_m

    blade_raw = np.zeros(cfg.n_pulses, dtype=np.complex128)
    for b in range(turbine.n_blades):
        psi_b = float(turbine.initial_phase_rad) + 2.0 * math.pi * b / float(turbine.n_blades)
        theta = omega * t + psi_b  # (n_pulses,)
        # Specular flash peaks when blade axis is perpendicular to radar LOS
        aspect_w = 0.35 + 0.65 * (np.abs(np.cos(theta)) ** 4)
        # Line-of-sight radial displacement r_los(t) = r_k * sin(theta) * sin(yaw)
        r_los = r_k[:, None] * (np.sin(theta) * sin_yaw)[None, :]  # (n_seg, n_pulses)
        phase = -k_wave * r_los
        blade_sum = np.sum(np.exp(1j * phase), axis=0) / float(turbine.blade_segments)
        blade_raw += aspect_w * blade_sum

    raw_power = float(np.mean(np.abs(blade_raw) ** 2))
    if blade_power_lin > 0.0 and raw_power > 0.0:
        iq_blade = blade_raw * math.sqrt(blade_power_lin / raw_power)
    else:
        iq_blade = np.zeros(cfg.n_pulses, dtype=np.complex128)

    iq_total = iq_tower + iq_blade
    return {
        "iq_total": iq_total,
        "iq_tower": iq_tower,
        "iq_blade": iq_blade,
        "v_tip_max_radial_ms": v_tip_max_radial_ms,
        "flash_freq_hz": flash_freq_hz,
        "tower_power_lin": tower_power_lin,
        "blade_power_lin": blade_power_lin,
    }


def synthesize_scene_cube(
    cfg: RadarCoherentConfig,
    n_gates: int = 64,
    weather_z_dbz: float = 35.0,
    weather_vel_ms: float = 12.0,
    weather_sw_ms: float = 2.0,
    clutter_type: str = "ground",
    clutter_gates: tuple[int, int] = (20, 36),
    csr_db: float = 30.0,
    sigma_v_int_ms: float = 0.25,
    turbine: TurbineParams | None = None,
    noise_power_lin: float = 1.0,
    seed: int = 0,
) -> ClutterSceneCube:
    """Synthesize a multi-gate coherent weather + clutter + noise I/Q cube."""
    if clutter_type not in ("ground", "turbine", "mixed"):
        raise ValueError("clutter_type must be 'ground', 'turbine', or 'mixed'")
    if n_gates <= 0:
        raise ValueError("n_gates must be positive")
    if noise_power_lin <= 0.0:
        raise ValueError("noise_power_lin must be positive")

    turb = turbine if turbine is not None else TurbineParams()
    g0 = max(0, min(int(clutter_gates[0]), n_gates))
    g1 = max(g0, min(int(clutter_gates[1]), n_gates))

    weather_power_lin = float(noise_power_lin) * (10.0 ** ((float(weather_z_dbz) - 5.0) / 10.0))
    clutter_power_lin = weather_power_lin * (10.0 ** (float(csr_db) / 10.0))

    range_km = np.arange(n_gates, dtype=np.float64) * (cfg.range_spacing_m / 1000.0)
    rng = np.random.default_rng(seed)

    # Coherent weather across all gates
    iq_weather = synthesize_gaussian_iq(
        n_pulses=cfg.n_pulses,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        power_lin=weather_power_lin,
        mean_vel_ms=weather_vel_ms,
        sigma_v_ms=weather_sw_ms,
        n_gates=n_gates,
        seed=int(rng.integers(0, 2**31 - 1)),
    )

    # Thermal receiver noise: CN(0, noise_power_lin)
    n_re = rng.standard_normal((n_gates, cfg.n_pulses))
    n_im = rng.standard_normal((n_gates, cfg.n_pulses))
    iq_noise = (n_re + 1j * n_im) * math.sqrt(float(noise_power_lin) / 2.0)

    iq_clutter = np.zeros((n_gates, cfg.n_pulses), dtype=np.complex128)
    clutter_mask = np.zeros(n_gates, dtype=bool)
    multipath_mask = np.zeros(n_gates, dtype=bool)
    turbine_gate_indices: list[int] = []

    if g1 > g0:
        if clutter_type == "ground":
            iq_clutter[g0:g1] = synthesize_ground_clutter_iq(
                cfg=cfg,
                power_lin=clutter_power_lin,
                sigma_v_int_ms=sigma_v_int_ms,
                n_gates=g1 - g0,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            clutter_mask[g0:g1] = True
        else:
            if clutter_type == "mixed":
                mid = g0 + (g1 - g0) // 2
                ground_indices = list(range(g0, mid))
                turbine_gate_indices = list(range(mid, g1))
            else:
                ground_indices = []
                turbine_gate_indices = list(range(g0, g1))

            if ground_indices:
                iq_clutter[ground_indices] = synthesize_ground_clutter_iq(
                    cfg=cfg,
                    power_lin=clutter_power_lin,
                    sigma_v_int_ms=sigma_v_int_ms,
                    n_gates=len(ground_indices),
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
                clutter_mask[ground_indices] = True

            for gi in turbine_gate_indices:
                # Slight per-turbine phase and yaw variation for realistic multi-turbine diversity
                t_i = TurbineParams(
                    rotor_radius_m=turb.rotor_radius_m,
                    n_blades=turb.n_blades,
                    rpm=turb.rpm,
                    yaw_deg=turb.yaw_deg,
                    tower_rcs_ratio=turb.tower_rcs_ratio,
                    blade_segments=turb.blade_segments,
                    initial_phase_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
                    multipath_tail_gates=turb.multipath_tail_gates,
                    multipath_decay=turb.multipath_decay,
                )
                res = synthesize_turbine_iq(
                    cfg=cfg,
                    turbine=t_i,
                    total_power_lin=clutter_power_lin,
                    sigma_v_tower_int_ms=min(sigma_v_int_ms, 0.25),
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
                iq_clutter[gi] += res["iq_total"]
                clutter_mask[gi] = True

                # Multipath range tail extending behind each turbine gate
                for d in range(1, turb.multipath_tail_gates + 1):
                    gt = gi + d
                    if gt >= n_gates:
                        break
                    # Power decays geometrically with multipath bounce distance
                    amp = math.sqrt(float(turb.multipath_decay) ** d)
                    phi_mp = float(rng.uniform(0.0, 2.0 * math.pi))
                    iq_clutter[gt] += res["iq_total"] * (amp * np.exp(1j * phi_mp))
                    clutter_mask[gt] = True
                    multipath_mask[gt] = True

    iq_total = iq_weather + iq_clutter + iq_noise
    meta: dict[str, Any] = {
        "clutter_type": clutter_type,
        "clutter_gates": (g0, g1),
        "weather_z_dbz": float(weather_z_dbz),
        "weather_vel_ms": float(weather_vel_ms),
        "weather_sw_ms": float(weather_sw_ms),
        "csr_db": float(csr_db),
        "weather_power_lin": weather_power_lin,
        "clutter_power_lin": clutter_power_lin,
        "noise_power_lin": float(noise_power_lin),
        "sigma_v_int_ms": float(sigma_v_int_ms),
        "turbine_gate_indices": turbine_gate_indices,
        "multipath_tail_mask": multipath_mask,
        "seed": int(seed),
        "provenance": "Physics Simulation",
    }
    return ClutterSceneCube(
        cfg=cfg,
        range_km=range_km,
        iq_weather=iq_weather,
        iq_clutter=iq_clutter,
        iq_noise=iq_noise,
        iq_total=iq_total,
        clutter_mask=clutter_mask,
        meta=meta,
    )


def estimate_moments_pulse_pair(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    noise_power_lin: float = 0.0,
) -> dict[str, np.ndarray]:
    """Doviak & Zrnić (1993) lag-0/lag-1 pulse-pair moment estimator along last axis.

    Sign convention: receding target (v > 0) produces negative phase progression
    exp(-j * 4*pi*v*t / lambda), so ``velocity_ms = -(v_a / pi) * angle(r1)``.
    """
    arr = np.asarray(iq, dtype=np.complex128)
    if arr.shape[-1] < 2:
        raise ValueError("iq must have at least 2 pulses along the last axis")

    v_a = float(wavelength_m) * float(prf_hz) / 4.0
    r0 = np.mean(np.abs(arr) ** 2, axis=-1)
    r1 = np.mean(np.conj(arr[..., :-1]) * arr[..., 1:], axis=-1)

    sig_power_raw = r0 - float(noise_power_lin)
    power_lin = np.maximum(sig_power_raw, 0.0)
    power_db = 10.0 * np.log10(np.maximum(power_lin, _EPS))

    velocity_ms = -(v_a / np.pi) * np.angle(r1)

    ratio = np.maximum(sig_power_raw, _EPS) / np.maximum(np.abs(r1), _EPS)
    log_ratio = np.maximum(np.log(np.maximum(ratio, 1.0)), 0.0)
    # Doviak & Zrnić (1993) Eq. (6.26): sigma_v = (sqrt(2) * v_a / pi) * sqrt(ln(S / |R1|))
    spectrum_width_ms = (math.sqrt(2.0) * v_a / np.pi) * np.sqrt(log_ratio)

    return {
        "r0": r0,
        "r1": r1,
        "power_lin": power_lin,
        "power_db": power_db,
        "velocity_ms": velocity_ms,
        "spectrum_width_ms": spectrum_width_ms,
    }


def compute_rdm(
    iq: np.ndarray,
    prf_hz: float,
    wavelength_m: float,
    range_km: np.ndarray,
    window: str = "blackman",
) -> dict[str, np.ndarray]:
    """Compute Parseval-normalized Range-Doppler Map with ascending velocity axis.

    Normalization:
        w_norm = w / sqrt(mean(w^2))
        X = fft(w_norm * iq, axis=-1) / sqrt(N)
    guarantees sum(|X|^2, axis=-1) == sum(|w_norm * iq|^2, axis=-1) (and for
    ``window='rect'``, equals sum(|iq|^2, axis=-1) to machine precision).

    Axis convention:
        vel_axis_ms is strictly ascending (-v_a .. +v_a), and a receding target
        v > 0 (baseband exp(-j*4*pi*v*t/lambda)) peaks at +v.
    """
    arr = np.asarray(iq, dtype=np.complex128)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"iq must be 1D or 2D, got shape {arr.shape}")

    n_gates, n_pulses = arr.shape
    r_km = np.asarray(range_km, dtype=np.float64)
    if r_km.shape != (n_gates,):
        raise ValueError(f"range_km shape {r_km.shape} does not match n_gates={n_gates}")

    w = _get_analysis_window(n_pulses, window)
    w_norm = w / math.sqrt(float(np.mean(w ** 2)))

    x_fft = np.fft.fft(arr * w_norm[None, :], axis=-1) / math.sqrt(float(n_pulses))
    # Shift and reverse Doppler axis so vel_axis_ms is strictly ascending and
    # receding v > 0 (baseband DFT freq -2*v/lambda) maps directly to +v.
    x_asc = np.fft.fftshift(x_fft, axes=-1)[:, ::-1]
    vel_axis_ms = (
        -np.fft.fftshift(np.fft.fftfreq(n_pulses, d=1.0 / float(prf_hz)))
        * (float(wavelength_m) / 2.0)
    )[::-1]
    # Baseband DFT Doppler frequency: receding v > 0 has negative shift f_d = -2*v/lambda
    # (consistent with exp(-j*4*pi*v*t/lambda), physics_spec.md, and falsification_oracle.py).
    doppler_hz = -2.0 * vel_axis_ms / float(wavelength_m)

    # Ensure range_km is strictly ascending
    if n_gates > 1 and np.any(np.diff(r_km) < 0.0):
        r_order = np.argsort(r_km)
        r_km = r_km[r_order]
        x_asc = x_asc[r_order, :]

    rdm_lin = np.abs(x_asc) ** 2
    rdm_db = 10.0 * np.log10(np.maximum(rdm_lin, 1e-30))

    return {
        "vel_axis_ms": vel_axis_ms,
        "doppler_hz": doppler_hz,
        "range_km": r_km,
        "rdm_lin": rdm_lin,
        "rdm_db": rdm_db,
        "window": window,
    }


def _ma_to_float64_nan(arr: np.ndarray | np.ma.MaskedArray) -> np.ndarray:
    """Convert masked array to plain float64 array with masked entries as NaN."""
    if np.ma.isMaskedArray(arr):
        return np.asarray(np.ma.filled(arr.astype(np.float64), np.nan), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def load_kddc_empirical_moments(
    raw_path: Path | None = None,
    turbines_path: Path | None = None,
    elevations_path: Path | None = None,
    max_range_km: float = 128.0,
) -> dict[str, Any]:
    """Load real KDDC 2016-05-24 Level-II moments aligned with USGS turbines & 3DEP elevations."""
    rpath = Path(raw_path) if raw_path is not None else DEFAULT_KDDC_RAW_PATH
    tpath = Path(turbines_path) if turbines_path is not None else DEFAULT_KDDC_TURBINES_PATH
    epath = Path(elevations_path) if elevations_path is not None else DEFAULT_KDDC_ELEVATIONS_PATH

    radar = pyart.io.read_nexrad_archive(str(rpath))
    surv_idx, dopp_idx = 0, 1

    az0 = np.asarray(radar.get_azimuth(surv_idx), dtype=np.float64) % 360.0
    order = np.argsort(az0)
    az_deg = az0[order]

    rng_all_km = np.asarray(radar.range["data"], dtype=np.float64) / 1000.0
    gate_mask = rng_all_km <= float(max_range_km)
    range_km = rng_all_km[gate_mask]
    elev_deg = float(np.median(radar.get_elevation(surv_idx)))

    # Align sw=1 Doppler fields onto sw=0 azimuths via circular nearest neighbor
    az1 = np.asarray(radar.get_azimuth(dopp_idx), dtype=np.float64) % 360.0
    diff = np.abs(az_deg[:, None] - az1[None, :])
    diff = np.minimum(diff, 360.0 - diff)
    nn_dopp = np.argmin(diff, axis=1)

    refl = _ma_to_float64_nan(radar.get_field(surv_idx, "reflectivity")[order, :][:, gate_mask])
    zdr = _ma_to_float64_nan(
        radar.get_field(surv_idx, "differential_reflectivity")[order, :][:, gate_mask]
    )
    rho_hv = _ma_to_float64_nan(
        radar.get_field(surv_idx, "cross_correlation_ratio")[order, :][:, gate_mask]
    )
    phi_dp = _ma_to_float64_nan(
        radar.get_field(surv_idx, "differential_phase")[order, :][:, gate_mask]
    )

    vel_raw = radar.get_field(dopp_idx, "velocity")[:, gate_mask]
    sw_raw = radar.get_field(dopp_idx, "spectrum_width")[:, gate_mask]
    vel = _ma_to_float64_nan(vel_raw[nn_dopp, :])
    sw = _ma_to_float64_nan(sw_raw[nn_dopp, :])

    # Polar -> local Cartesian (x=East, y=North) and geodetic (lat, lon)
    az_rad = np.deg2rad(az_deg)[:, None]
    cos_e = math.cos(math.radians(elev_deg))
    x_km = range_km[None, :] * cos_e * np.sin(az_rad)
    y_km = range_km[None, :] * cos_e * np.cos(az_rad)

    radar_lat = float(np.asarray(radar.latitude["data"]).ravel()[0])
    radar_lon = float(np.asarray(radar.longitude["data"]).ravel()[0])
    lat, lon = radar_km_to_latlon(x_km, y_km, radar_lat, radar_lon)

    nyq = 32.71
    if "nyquist_velocity" in radar.instrument_parameters:
        sw1_slice = radar.get_slice(dopp_idx)
        nyq_vals = np.asarray(
            radar.instrument_parameters["nyquist_velocity"]["data"][sw1_slice], dtype=np.float64
        )
        nyq_finite = nyq_vals[np.isfinite(nyq_vals) & (nyq_vals > 0.0)]
        if nyq_finite.size > 0:
            nyq = float(np.median(nyq_finite))

    turbines = json.loads(tpath.read_text()) if tpath.exists() else []
    elev_meta: dict[str, Any] = {}
    if epath.exists():
        elev_meta = json.loads(epath.read_text())
        gnd_map = elev_meta.get("turbine_ground_msl_m") or {}
        for t in turbines:
            cid = str(t.get("case_id", ""))
            if cid in gnd_map:
                t["ground_msl_m"] = float(gnd_map[cid])
    radar_feedhorn_msl = float(elev_meta.get("kddc_radar_feedhorn_msl_m", RADAR_SITES["KDDC"]["alt_m"]))
    radar_ground_msl = float(elev_meta.get("kddc_radar_ground_msl_m", radar_feedhorn_msl - 25.5))

    roi_masks: dict[str, np.ndarray] = {}
    for name, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
        roi_masks[name] = (x_km >= x0) & (x_km <= x1) & (y_km >= y0) & (y_km <= y1)
    for name, (x0, x1, y0, y1) in KDDC_STORM_ROIS.items():
        roi_masks[name] = (x_km >= x0) & (x_km <= x1) & (y_km >= y0) & (y_km <= y1)
    roi_masks["Near_Radar_Clutter"] = np.broadcast_to(
        (range_km <= 15.0)[None, :], x_km.shape
    ).copy()

    return {
        "azimuth_deg": az_deg,
        "range_km": range_km,
        "x_km": x_km,
        "y_km": y_km,
        "lat": lat,
        "lon": lon,
        "reflectivity_dbz": refl,
        "velocity_ms": vel,
        "spectrum_width_ms": sw,
        "rho_hv": rho_hv,
        "zdr_db": zdr,
        "phi_dp_deg": phi_dp,
        "turbines": turbines,
        "roi_masks": roi_masks,
        "elevation_deg": elev_deg,
        "radar_lat": radar_lat,
        "radar_lon": radar_lon,
        "radar_feedhorn_msl_m": radar_feedhorn_msl,
        "radar_ground_msl_m": radar_ground_msl,
        "terrain_provenance": elev_meta.get("provenance", "Flat-Earth fallback"),
        "nyquist_velocity_ms": nyq,
        "site": RADAR_SITES["KDDC"]["name"],
        "provenance": "Empirical/Measured",
    }


def _infer_surrounding_weather_stats(
    kddc_data: dict[str, Any],
    box: tuple[float, float, float, float],
    ring_km: float = 6.0,
) -> tuple[float, float, float]:
    """Infer background (Z_dbz, V_ms, SW_ms) from clean gates around an ROI box."""
    x0, x1, y0, y1 = box
    x = kddc_data["x_km"]
    y = kddc_data["y_km"]
    z = kddc_data["reflectivity_dbz"]
    v = kddc_data["velocity_ms"]
    sw = kddc_data["spectrum_width_ms"]
    rho = kddc_data["rho_hv"]

    inner = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    outer = (x >= x0 - ring_km) & (x <= x1 + ring_km) & (y >= y0 - ring_km) & (y <= y1 + ring_km)
    ring = outer & (~inner)

    clean = ring & np.isfinite(z) & (rho >= 0.90)
    if np.count_nonzero(clean) < 20:
        clean = ring & np.isfinite(z)

    z_vals = z[clean]
    v_vals = v[clean & np.isfinite(v)]
    sw_vals = sw[clean & np.isfinite(sw)]

    z_bg = float(np.median(z_vals)) if z_vals.size >= 10 else 8.0
    v_bg = float(np.median(v_vals)) if v_vals.size >= 10 else 2.0
    sw_bg = float(np.clip(np.median(sw_vals), 1.0, 4.0)) if sw_vals.size >= 10 else 2.0
    return z_bg, v_bg, sw_bg


def _interpolate_surrounding_weather_fields(
    kddc_data: dict[str, Any],
    box: tuple[float, float, float, float],
    ring_km: float = 6.0,
    cell_km: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-leakage spatial boundary interpolation of (Z_dbz, V_ms, SW_ms) across an ROI.

    Strictly uses ONLY clean meteorological gates (rho_hv >= 0.88) located in the
    surrounding ring *outside* `[x0, x1] x [y0, y1]`, aggregated onto coarse
    `cell_km` boundary patches and interpolated linearly (with nearest-neighbor
    convex-hull fallback) onto every polar gate inside the ROI.
    """
    x0, x1, y0, y1 = box
    x = kddc_data["x_km"]
    y = kddc_data["y_km"]
    z = kddc_data["reflectivity_dbz"]
    v = kddc_data["velocity_ms"]
    sw = kddc_data["spectrum_width_ms"]
    rho = kddc_data["rho_hv"]

    inner = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    outer = (x >= x0 - ring_km) & (x <= x1 + ring_km) & (y >= y0 - ring_km) & (y <= y1 + ring_km)
    ring = outer & (~inner)

    gx = np.arange(x0 - ring_km, x1 + ring_km + cell_km, cell_km)
    gy = np.arange(y0 - ring_km, y1 + ring_km + cell_km, cell_km)
    pts_z: list[tuple[float, float]] = []
    vals_z: list[float] = []
    pts_v: list[tuple[float, float]] = []
    vals_v: list[float] = []
    pts_sw: list[tuple[float, float]] = []
    vals_sw: list[float] = []

    for ix in range(len(gx) - 1):
        for iy in range(len(gy) - 1):
            cx = 0.5 * (gx[ix] + gx[ix + 1])
            cy = 0.5 * (gy[iy] + gy[iy + 1])
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                continue  # strictly zero-leakage outside ROI
            cell = ring & (x >= gx[ix]) & (x < gx[ix + 1]) & (y >= gy[iy]) & (y < gy[iy + 1])
            if int(np.count_nonzero(cell)) < 3:
                continue
            cz = z[cell]
            crho = rho[cell]
            cv = v[cell]
            csw = sw[cell]
            met = np.isfinite(cz) & ((~np.isfinite(crho)) | (crho >= 0.88))
            if int(np.count_nonzero(met)) >= 2:
                pts_z.append((cx, cy))
                vals_z.append(float(np.median(cz[met])))
            v_ok = met & np.isfinite(cv)
            if int(np.count_nonzero(v_ok)) >= 2:
                pts_v.append((cx, cy))
                vals_v.append(float(np.median(cv[v_ok])))
            sw_ok = met & np.isfinite(csw)
            if int(np.count_nonzero(sw_ok)) >= 2:
                pts_sw.append((cx, cy))
                vals_sw.append(float(np.clip(np.median(csw[sw_ok]), 1.0, 4.0)))

    wr, wg = np.nonzero(inner)
    qpts = np.column_stack([x[wr, wg], y[wr, wg]])
    z_fallback, v_fallback, sw_fallback = _infer_surrounding_weather_stats(kddc_data, box, ring_km=ring_km)

    def _interp(pts: list[tuple[float, float]], vals: list[float], default: float) -> np.ndarray:
        if len(pts) < 4 or qpts.size == 0:
            return np.full(len(wr), default, dtype=np.float64)
        p_arr = np.asarray(pts, dtype=np.float64)
        v_arr = np.asarray(vals, dtype=np.float64)
        lin = LinearNDInterpolator(p_arr, v_arr)(qpts)
        if np.any(~np.isfinite(lin)):
            nn = NearestNDInterpolator(p_arr, v_arr)(qpts)
            lin = np.where(np.isfinite(lin), lin, nn)
        return np.asarray(lin, dtype=np.float64)

    z_map = _interp(pts_z, vals_z, z_fallback)
    v_map = _interp(pts_v, vals_v, v_fallback)
    sw_map = np.clip(_interp(pts_sw, vals_sw, sw_fallback), 1.0, 4.0)
    return z_map, v_map, sw_map


EARTH_RADIUS_M = 6_371_000.0
EFFECTIVE_EARTH_RADIUS_43_M = (4.0 / 3.0) * EARTH_RADIUS_M
DEFAULT_WATER_DIELECTRIC_KW2 = 0.93


def compute_43earth_beam_height_m(
    range_m: float,
    elevation_deg: float = 0.4834,
    antenna_height_m: float = 30.0,
) -> float:
    """Standard 4/3-Earth radar beam center height AGL (Doviak & Zrnić Eq. 2.28b).

    Parameters
    ----------
    range_m : float
        Slant range from radar (m).
    elevation_deg : float
        Antenna elevation tilt angle (deg).
    antenna_height_m : float
        Radar feedhorn height above local terrain (m, WSR-88D tower ~30 m).
    """
    r = max(float(range_m), 0.0)
    re = EFFECTIVE_EARTH_RADIUS_43_M
    el_rad = math.radians(float(elevation_deg))
    return math.sqrt(r * r + re * re + 2.0 * r * re * math.sin(el_rad)) - re + float(antenna_height_m)


def compute_turbine_beam_weighted_ze_dbz(
    range_m: float,
    hub_height_m: float,
    rotor_radius_m: float,
    cfg: RadarCoherentConfig,
    elevation_deg: float = 0.4834,
    antenna_height_m: float = 30.0,
    sigma_ref_m2: float = 2.5,
    base_tower_rcs_ratio: float = 0.45,
    n_quad_tower: int = 8,
    n_quad_rotor: int = 12,
    radar_feedhorn_msl_m: float | None = None,
    turbine_ground_msl_m: float | None = None,
) -> dict[str, float]:
    """Calibrated S-band equivalent reflectivity Z_e with 4/3-Earth vertical beam weighting.

    Combines Probert-Jones (1962) / Doviak & Zrnić (1993) point-target volume
    reflectivity conversion with two-way Gaussian elevation beam integration
    f^4(Delta_theta_el) separately over the stationary tower [0.1*H, H] and
    rotating rotor disk [max(5, H-R), H+R]. When ``radar_feedhorn_msl_m`` and
    ``turbine_ground_msl_m`` are supplied (e.g. from USGS 3DEP DEM), evaluates
    exact MSL beam-center altitude against each turbine's true terrain elevation.
    """
    r_m = max(float(range_m), 500.0)
    hh_m = max(float(hub_height_m), 15.0)
    rad_m = max(float(rotor_radius_m), 5.0)
    theta_b_rad = math.radians(cfg.beamwidth_deg)
    use_msl = radar_feedhorn_msl_m is not None and turbine_ground_msl_m is not None
    if use_msl:
        h_beam_above_feed = compute_43earth_beam_height_m(
            r_m, elevation_deg=elevation_deg, antenna_height_m=0.0
        )
        h_beam_ref = float(radar_feedhorn_msl_m) + h_beam_above_feed
        base_z = float(turbine_ground_msl_m)
        h_beam_agl = h_beam_ref - base_z
    else:
        h_beam_ref = compute_43earth_beam_height_m(
            r_m, elevation_deg=elevation_deg, antenna_height_m=antenna_height_m
        )
        base_z = 0.0
        h_beam_agl = h_beam_ref

    def _f4(z_agl_m: float) -> float:
        dtheta = (h_beam_ref - (base_z + z_agl_m)) / r_m
        return math.exp(-8.0 * math.log(2.0) * (dtheta / theta_b_rad) ** 2)

    z_twr = np.linspace(0.1 * hh_m, hh_m, max(int(n_quad_tower), 2))
    z_rot = np.linspace(max(5.0, hh_m - rad_m), hh_m + rad_m, max(int(n_quad_rotor), 2))
    g_tower = float(np.mean([_f4(float(z)) for z in z_twr]))
    g_rotor = float(np.mean([_f4(float(z)) for z in z_rot]))

    t_base = float(np.clip(base_tower_rcs_ratio, 0.05, 0.95))
    p_twr_eff = t_base * g_tower
    p_rot_eff = (1.0 - t_base) * g_rotor
    g_total = max(p_twr_eff + p_rot_eff, 1e-12)
    tower_ratio_eff = float(np.clip(p_twr_eff / g_total, 0.05, 0.95))

    # Probert-Jones beam resolution volume V_res = (pi / (8 ln 2)) * r^2 * theta_B^2 * dr
    v_res_m3 = (math.pi / (8.0 * math.log(2.0))) * (r_m * r_m) * (theta_b_rad * theta_b_rad) * cfg.range_spacing_m
    sigma_tot_m2 = float(sigma_ref_m2) * (rad_m / 54.0) ** 2
    pj_factor = 1.0e18 * (cfg.wavelength_m ** 4) / ((math.pi ** 5) * DEFAULT_WATER_DIELECTRIC_KW2)
    ze_on_axis_lin = pj_factor * sigma_tot_m2 / max(v_res_m3, 1.0)
    ze_weighted_lin = ze_on_axis_lin * g_total

    return {
        "ze_dbz": 10.0 * math.log10(max(ze_weighted_lin, 1e-6)),
        "ze_on_axis_dbz": 10.0 * math.log10(max(ze_on_axis_lin, 1e-6)),
        "beam_height_m": h_beam_agl,
        "g_tower_db": 10.0 * math.log10(max(g_tower, 1e-12)),
        "g_rotor_db": 10.0 * math.log10(max(g_rotor, 1e-12)),
        "g_total_db": 10.0 * math.log10(g_total),
        "tower_rcs_ratio_eff": tower_ratio_eff,
    }


def simulate_kddc_clutter_modulated_ppi(
    kddc_data: dict[str, Any],
    cfg: RadarCoherentConfig | None = None,
    seed: int = 42,
    n_pulses_ppi: int = 64,
    rcs_model: str = "four_thirds_earth_terrain",
    sigma_ref_m2: float = 2.5,
    bg_mode: str = "spatial_ring_interp",
) -> dict[str, Any]:
    """Anchor coherent wind-turbine I/Q directly to USGS turbines on KDDC's polar grid.

    Supports three RCS calibration modes (``four_thirds_earth_terrain``,
    ``four_thirds_earth``, ``legacy_surrogate``) and two zero-leakage
    surrounding-ring background weather modes:
      - ``"spatial_ring_interp"`` (default): linearly interpolates clean
        meteorological (Z, V, SW) from surrounding non-ROI boundary patches across
        the wind farm so storm-edge gradients (e.g., WF4) are preserved without
        leaking any inside-ROI empirical gates.
      - ``"constant_ring"``: uniform surrounding-ring median slab (legacy baseline).
    """
    if rcs_model not in ("four_thirds_earth_terrain", "four_thirds_earth", "legacy_surrogate"):
        raise ValueError(
            f"Unknown rcs_model={rcs_model!r}; expected 'four_thirds_earth_terrain', "
            "'four_thirds_earth', or 'legacy_surrogate'"
        )
    if bg_mode not in ("spatial_ring_interp", "constant_ring"):
        raise ValueError(f"Unknown bg_mode={bg_mode!r}; expected 'spatial_ring_interp' or 'constant_ring'")
    cfg_full = cfg if cfg is not None else RadarCoherentConfig()
    cfg_ppi = RadarCoherentConfig(
        wavelength_m=cfg_full.wavelength_m,
        prf_hz=cfg_full.prf_hz,
        n_pulses=int(n_pulses_ppi),
        beamwidth_deg=cfg_full.beamwidth_deg,
        scan_rate_deg_s=cfg_full.scan_rate_deg_s,
        range_spacing_m=cfg_full.range_spacing_m,
    )

    rng = np.random.default_rng(seed)
    az_deg = np.asarray(kddc_data["azimuth_deg"], dtype=np.float64)
    range_km = np.asarray(kddc_data["range_km"], dtype=np.float64)
    n_rays, n_gates = kddc_data["reflectivity_dbz"].shape
    dr_km = float(np.median(np.diff(range_km))) if n_gates > 1 else cfg_full.range_spacing_m / 1000.0
    daz_deg = float(np.median(np.diff(az_deg))) if n_rays > 1 else 0.5
    noise_power_lin = 1.0
    z_offset_db = 5.0

    # Initialize output moment arrays with NaN outside simulated ROIs
    syn_z = np.full((n_rays, n_gates), np.nan, dtype=np.float64)
    syn_v = np.full((n_rays, n_gates), np.nan, dtype=np.float64)
    syn_sw = np.full((n_rays, n_gates), np.nan, dtype=np.float64)
    clutter_mask = np.zeros((n_rays, n_gates), dtype=bool)
    turbine_gate_count = np.zeros((n_rays, n_gates), dtype=np.int32)

    roi_masks = kddc_data["roi_masks"]
    turbines = kddc_data.get("turbines", [])

    # Accumulate ROI-scoped I/Q buffers so only active gates consume RAM
    active_roi_names = list(KDDC_WIND_FARM_ROIS.keys()) + list(KDDC_STORM_ROIS.keys())
    active_mask = np.zeros((n_rays, n_gates), dtype=bool)
    for name in active_roi_names:
        if name in roi_masks:
            active_mask |= roi_masks[name]

    # Map each active (ray, gate) to a flat index
    act_r, act_g = np.nonzero(active_mask)
    flat_lookup = np.full((n_rays, n_gates), -1, dtype=np.int32)
    flat_lookup[act_r, act_g] = np.arange(act_r.size, dtype=np.int32)

    # 1. Background weather + receiver noise for all active gates
    iq_buf = np.zeros((act_r.size, cfg_ppi.n_pulses), dtype=np.complex128)
    bg_stats: dict[str, dict[str, float]] = {}

    emp_z = kddc_data["reflectivity_dbz"]
    emp_v = kddc_data["velocity_ms"]
    emp_sw = kddc_data["spectrum_width_ms"]

    # Fill storm ROIs directly from empirical clean weather moments
    for sname in KDDC_STORM_ROIS:
        smask = roi_masks.get(sname)
        if smask is None:
            continue
        sr, sg = np.nonzero(smask)
        idx = flat_lookup[sr, sg]
        zv = emp_z[sr, sg]
        vv = emp_v[sr, sg]
        swv = emp_sw[sr, sg]
        valid = np.isfinite(zv)
        if not np.any(valid):
            continue
        p_lin = np.where(valid, noise_power_lin * (10.0 ** ((np.where(valid, zv, -30.0) - z_offset_db) / 10.0)), 0.0)
        v_in = np.where(np.isfinite(vv), vv, 0.0)
        sw_in = np.where(np.isfinite(swv), np.clip(swv, 0.5, 10.0), 2.2)
        iq_w = synthesize_gaussian_iq(
            n_pulses=cfg_ppi.n_pulses,
            prf_hz=cfg_ppi.prf_hz,
            wavelength_m=cfg_ppi.wavelength_m,
            power_lin=p_lin,
            mean_vel_ms=v_in,
            sigma_v_ms=sw_in,
            n_gates=idx.size,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        # Only populate gates where empirical Z is valid
        v_idx = idx[valid]
        iq_buf[v_idx] = iq_w[valid]

    # Fill wind-farm ROIs with surrounding background weather + USGS turbine I/Q
    sigma_az_deg = cfg_full.beamwidth_deg / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    az_offsets = range(-2, 3)  # +/- 1 deg beamwidth smearing at 0.5 deg spacing

    elev_deg = float(kddc_data.get("elevation_deg", 0.4834))
    radar_feedhorn_msl = float(kddc_data.get("radar_feedhorn_msl_m", RADAR_SITES["KDDC"]["alt_m"]))
    radar_ground_msl = float(kddc_data.get("radar_ground_msl_m", radar_feedhorn_msl - 25.5))
    beam_diag_by_roi: dict[str, dict[str, float]] = {}

    roi_turbines_map: dict[str, list[dict[str, Any]]] = {}
    for wf_name, box in KDDC_WIND_FARM_ROIS.items():
        x0, x1, y0, y1 = box
        wmask = roi_masks[wf_name]
        wr, wg = np.nonzero(wmask)
        widx = flat_lookup[wr, wg]

        if bg_mode == "spatial_ring_interp":
            z_bg_arr, v_bg_arr, sw_bg_arr = _interpolate_surrounding_weather_fields(kddc_data, box)
            bg_stats[wf_name] = {
                "z_bg_dbz": float(np.median(z_bg_arr)) if z_bg_arr.size else 8.0,
                "z_bg_p10_dbz": float(np.percentile(z_bg_arr, 10)) if z_bg_arr.size else 8.0,
                "z_bg_p90_dbz": float(np.percentile(z_bg_arr, 90)) if z_bg_arr.size else 8.0,
                "v_bg_ms": float(np.median(v_bg_arr)) if v_bg_arr.size else 2.0,
                "sw_bg_ms": float(np.median(sw_bg_arr)) if sw_bg_arr.size else 2.0,
            }
            p_bg: float | np.ndarray = noise_power_lin * (10.0 ** ((z_bg_arr - z_offset_db) / 10.0))
            v_bg_in: float | np.ndarray = v_bg_arr
            sw_bg_in: float | np.ndarray = sw_bg_arr
        else:
            z_bg, v_bg, sw_bg = _infer_surrounding_weather_stats(kddc_data, box)
            bg_stats[wf_name] = {"z_bg_dbz": z_bg, "v_bg_ms": v_bg, "sw_bg_ms": sw_bg}
            p_bg = noise_power_lin * (10.0 ** ((z_bg - z_offset_db) / 10.0))
            v_bg_in = v_bg
            sw_bg_in = sw_bg

        iq_buf[widx] = synthesize_gaussian_iq(
            n_pulses=cfg_ppi.n_pulses,
            prf_hz=cfg_ppi.prf_hz,
            wavelength_m=cfg_ppi.wavelength_m,
            power_lin=p_bg,
            mean_vel_ms=v_bg_in,
            sigma_v_ms=sw_bg_in,
            n_gates=widx.size,
            seed=int(rng.integers(0, 2**31 - 1)),
        )

        # Match real USGS turbines inside this ROI
        sub_t = [t for t in turbines if x0 <= t["x_km"] <= x1 and y0 <= t["y_km"] <= y1]
        roi_turbines_map[wf_name] = sub_t
        roi_h_beams: list[float] = []
        roi_g_tots: list[float] = []
        roi_zes: list[float] = []
        roi_terrain_deltas: list[float] = []

        for t_info in sub_t:
            tx = float(t_info["x_km"])
            ty = float(t_info["y_km"])
            t_r_km = math.hypot(tx, ty)
            t_az_deg = math.degrees(math.atan2(tx, ty)) % 360.0
            rd_m = float(t_info.get("rotor_diam_m") or 87.0)
            hh_m = float(t_info.get("hub_height_m") or 80.0)
            radius_m = 0.5 * rd_m
            t_gnd_msl = t_info.get("ground_msl_m")

            # Find nearest polar ray & range gate
            d_az_all = np.abs(az_deg - t_az_deg)
            d_az_all = np.minimum(d_az_all, 360.0 - d_az_all)
            r0 = int(np.argmin(d_az_all))
            g0 = int(np.argmin(np.abs(range_km - t_r_km)))

            if rcs_model in ("four_thirds_earth_terrain", "four_thirds_earth"):
                use_dem = (rcs_model == "four_thirds_earth_terrain") and (t_gnd_msl is not None)
                bw_info = compute_turbine_beam_weighted_ze_dbz(
                    range_m=t_r_km * 1000.0,
                    hub_height_m=hh_m,
                    rotor_radius_m=radius_m,
                    cfg=cfg_full,
                    elevation_deg=elev_deg,
                    sigma_ref_m2=sigma_ref_m2,
                    base_tower_rcs_ratio=0.45,
                    radar_feedhorn_msl_m=radar_feedhorn_msl if use_dem else None,
                    turbine_ground_msl_m=float(t_gnd_msl) if use_dem else None,
                )
                turb_z_dbz = bw_info["ze_dbz"]
                tower_ratio_eff = bw_info["tower_rcs_ratio_eff"]
                roi_h_beams.append(bw_info["beam_height_m"])
                roi_g_tots.append(bw_info["g_total_db"])
                roi_zes.append(turb_z_dbz)
                if t_gnd_msl is not None:
                    roi_terrain_deltas.append(float(t_gnd_msl) - radar_ground_msl)
            else:
                area_scale = (radius_m / 54.0) ** 2
                range_ref = (25.0 / max(t_r_km, 5.0)) ** 0.8
                turb_z_dbz = 44.0 + 10.0 * math.log10(max(area_scale * range_ref, 0.1))
                tower_ratio_eff = 0.45
                roi_zes.append(turb_z_dbz)

            turb_power_lin = noise_power_lin * (10.0 ** ((turb_z_dbz - z_offset_db) / 10.0))

            # Typical utility turbine operating speed (12-16 rpm for smaller rotors, 10-14 for large)
            rpm = 14.5 if radius_m < 35.0 else (12.5 if radius_m < 45.0 else 11.5)
            # Slight yaw diversity across the wind farm around prevailing southerly inflow
            yaw_deg = float(np.clip(62.0 + rng.normal(0.0, 12.0), 25.0, 88.0))
            turb_params = TurbineParams(
                rotor_radius_m=radius_m,
                n_blades=3,
                rpm=rpm,
                yaw_deg=yaw_deg,
                tower_rcs_ratio=tower_ratio_eff,
                blade_segments=20,
                initial_phase_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
                multipath_tail_gates=3,
                multipath_decay=0.28,
            )
            t_res = synthesize_turbine_iq(
                cfg=cfg_ppi,
                turbine=turb_params,
                total_power_lin=turb_power_lin,
                sigma_v_tower_int_ms=0.15,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            iq_t = t_res["iq_total"]

            # Inject with Gaussian azimuth beamwidth smearing & multipath range tails
            for daz_i in az_offsets:
                rr = (r0 + daz_i) % n_rays
                d_ang = abs(az_deg[rr] - t_az_deg)
                d_ang = min(d_ang, 360.0 - d_ang)
                beam_w = math.exp(-0.5 * (d_ang / sigma_az_deg) ** 2)
                if beam_w < 0.08:
                    continue

                for tail_d in range(0, turb_params.multipath_tail_gates + 1):
                    gg = g0 + tail_d
                    if gg >= n_gates:
                        break
                    tail_amp = math.sqrt(float(turb_params.multipath_decay) ** tail_d) if tail_d > 0 else 1.0
                    phi_c = float(rng.uniform(0.0, 2.0 * math.pi))
                    w_tot = beam_w * tail_amp

                    f_idx = int(flat_lookup[rr, gg])
                    if f_idx >= 0:
                        iq_buf[f_idx] += iq_t * (w_tot * np.exp(1j * phi_c))
                        clutter_mask[rr, gg] = True
                        if tail_d == 0 and abs(daz_i) <= 1:
                            turbine_gate_count[rr, gg] += 1

        if roi_zes:
            beam_diag_by_roi[wf_name] = {
                "n_turbines": len(sub_t),
                "median_terrain_delta_m": round(float(np.median(roi_terrain_deltas)), 1) if roi_terrain_deltas else 0.0,
                "median_beam_height_m": round(float(np.median(roi_h_beams)), 1) if roi_h_beams else 0.0,
                "median_two_way_beam_gain_db": round(float(np.median(roi_g_tots)), 2) if roi_g_tots else 0.0,
                "median_single_turbine_ze_dbz": round(float(np.median(roi_zes)), 2),
            }

    # Add thermal receiver noise to every active gate & run pulse-pair moments
    noise_re = rng.standard_normal(iq_buf.shape)
    noise_im = rng.standard_normal(iq_buf.shape)
    iq_buf += (noise_re + 1j * noise_im) * math.sqrt(noise_power_lin / 2.0)

    # Zero-out storm gates that were empirically NaN so masks match KDDC coverage
    valid_active = np.ones(act_r.size, dtype=bool)
    for sname in KDDC_STORM_ROIS:
        smask = roi_masks.get(sname)
        if smask is None:
            continue
        sr, sg = np.nonzero(smask & (~np.isfinite(emp_z)))
        if sr.size > 0:
            valid_active[flat_lookup[sr, sg]] = False

    mom = estimate_moments_pulse_pair(
        iq_buf, prf_hz=cfg_ppi.prf_hz, wavelength_m=cfg_ppi.wavelength_m, noise_power_lin=noise_power_lin
    )
    syn_z_flat = mom["power_db"] + z_offset_db
    syn_z_flat[~valid_active] = np.nan
    syn_v_flat = mom["velocity_ms"].copy()
    syn_v_flat[~valid_active] = np.nan
    syn_sw_flat = mom["spectrum_width_ms"].copy()
    syn_sw_flat[~valid_active] = np.nan

    syn_z[act_r, act_g] = syn_z_flat
    syn_v[act_r, act_g] = syn_v_flat
    syn_sw[act_r, act_g] = syn_sw_flat

    # Sample unbiased beam-smeared I/Q gates per WF ROI (up to 150 active gates each)
    # for matched-dwell, matched-population post-GMAP hypothesis testing.
    max_roi_iq_samples = 150
    roi_iq_samples: dict[str, np.ndarray] = {}
    for wf_name in KDDC_WIND_FARM_ROIS:
        wmask = roi_masks.get(wf_name)
        if wmask is None:
            continue
        wr, wg = np.nonzero(wmask)
        widx = flat_lookup[wr, wg]
        widx = widx[(widx >= 0) & valid_active[widx]]
        if widx.size == 0:
            roi_iq_samples[wf_name] = np.zeros((0, cfg_ppi.n_pulses), dtype=np.complex128)
            continue
        if widx.size > max_roi_iq_samples:
            chosen = rng.choice(widx, size=max_roi_iq_samples, replace=False)
        else:
            chosen = widx
        roi_iq_samples[wf_name] = iq_buf[chosen].copy()

    # 3 representative full-CPI coherent RDM slices anchored to real ROI turbines
    rdm_target_rois = (
        "WF1_Cimarron_East_WNW",
        "WF4_Spearville_ENE",
        "WF5_Bucklin_SE_Embedded",
    )
    rdm_slices: dict[str, dict[str, Any]] = {}
    for wf_name in rdm_target_rois:
        sub_t = roi_turbines_map.get(wf_name, [])
        bg = bg_stats[wf_name]
        n_slice_gates = 40
        base_r_km = float(np.median([t["range_km"] for t in sub_t])) - 0.5 * n_slice_gates * dr_km if sub_t else 25.0
        base_r_km = max(base_r_km, 2.0)
        slice_r_km = base_r_km + np.arange(n_slice_gates, dtype=np.float64) * dr_km
        rd_med = float(np.median([t.get("rotor_diam_m") or 87.0 for t in sub_t])) if sub_t else 87.0
        hh_med = float(np.median([t.get("hub_height_m") or 80.0 for t in sub_t])) if sub_t else 80.0
        r_med_m = (float(np.median([t["range_km"] for t in sub_t])) if sub_t else 30.0) * 1000.0

        # Pick 3-4 representative turbine gates along the central ray
        turb_gates = [14, 18, 23] if wf_name != "WF4_Spearville_ENE" else [12, 16, 20, 25]
        p_bg = noise_power_lin * (10.0 ** ((bg["z_bg_dbz"] - z_offset_db) / 10.0))
        iq_w = synthesize_gaussian_iq(
            n_pulses=cfg_full.n_pulses,
            prf_hz=cfg_full.prf_hz,
            wavelength_m=cfg_full.wavelength_m,
            power_lin=p_bg,
            mean_vel_ms=bg["v_bg_ms"],
            sigma_v_ms=bg["sw_bg_ms"],
            n_gates=n_slice_gates,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        iq_c = np.zeros((n_slice_gates, cfg_full.n_pulses), dtype=np.complex128)
        gnd_med = (
            float(np.median([t["ground_msl_m"] for t in sub_t if t.get("ground_msl_m") is not None]))
            if any(t.get("ground_msl_m") is not None for t in sub_t)
            else None
        )
        if rcs_model in ("four_thirds_earth_terrain", "four_thirds_earth"):
            use_dem_slice = (rcs_model == "four_thirds_earth_terrain") and (gnd_med is not None)
            bw_slice = compute_turbine_beam_weighted_ze_dbz(
                range_m=r_med_m,
                hub_height_m=hh_med,
                rotor_radius_m=0.5 * rd_med,
                cfg=cfg_full,
                elevation_deg=elev_deg,
                sigma_ref_m2=sigma_ref_m2,
                base_tower_rcs_ratio=0.45,
                radar_feedhorn_msl_m=radar_feedhorn_msl if use_dem_slice else None,
                turbine_ground_msl_m=gnd_med if use_dem_slice else None,
            )
            turb_power = noise_power_lin * (10.0 ** ((bw_slice["ze_dbz"] - z_offset_db) / 10.0))
            slice_tower_ratio = bw_slice["tower_rcs_ratio_eff"]
        else:
            turb_power = noise_power_lin * (10.0 ** ((44.0 - z_offset_db) / 10.0))
            slice_tower_ratio = 0.45
        for gi in turb_gates:
            tp = TurbineParams(
                rotor_radius_m=0.5 * rd_med,
                n_blades=3,
                rpm=12.0 if rd_med >= 85.0 else 13.5,
                yaw_deg=65.0,
                tower_rcs_ratio=slice_tower_ratio,
                blade_segments=24,
                initial_phase_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
                multipath_tail_gates=3,
                multipath_decay=0.28,
            )
            tres = synthesize_turbine_iq(
                cfg=cfg_full,
                turbine=tp,
                total_power_lin=turb_power,
                sigma_v_tower_int_ms=0.15,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            iq_c[gi] += tres["iq_total"]
            for td in range(1, tp.multipath_tail_gates + 1):
                if gi + td < n_slice_gates:
                    phi_mp = float(rng.uniform(0.0, 2.0 * math.pi))
                    iq_c[gi + td] += tres["iq_total"] * (
                        math.sqrt(tp.multipath_decay ** td) * np.exp(1j * phi_mp)
                    )

        nr = rng.standard_normal((n_slice_gates, cfg_full.n_pulses))
        ni = rng.standard_normal((n_slice_gates, cfg_full.n_pulses))
        iq_n = (nr + 1j * ni) * math.sqrt(noise_power_lin / 2.0)
        iq_s = iq_w + iq_c + iq_n
        rdm = compute_rdm(
            iq_s,
            prf_hz=cfg_full.prf_hz,
            wavelength_m=cfg_full.wavelength_m,
            range_km=slice_r_km,
            window="blackman",
        )
        rdm["turbine_gates"] = turb_gates
        rdm["bg_stats"] = bg
        rdm["rotor_diam_m"] = rd_med
        rdm_slices[wf_name] = rdm

    return {
        "azimuth_deg": az_deg,
        "range_km": range_km,
        "x_km": kddc_data["x_km"],
        "y_km": kddc_data["y_km"],
        "reflectivity_dbz": syn_z,
        "velocity_ms": syn_v,
        "spectrum_width_ms": syn_sw,
        "clutter_mask": clutter_mask,
        "turbine_gate_count": turbine_gate_count,
        "roi_masks": roi_masks,
        "roi_iq_samples": roi_iq_samples,
        "roi_z_ref_offset_db": z_offset_db,
        "noise_power_lin": noise_power_lin,
        "rdm_slices": rdm_slices,
        "bg_stats": bg_stats,
        "config": cfg_full,
        "n_pulses_ppi": int(n_pulses_ppi),
        "daz_deg": daz_deg,
        "dr_km": dr_km,
        "rcs_model": rcs_model,
        "bg_mode": bg_mode,
        "sigma_ref_m2": float(sigma_ref_m2),
        "beam_height_diagnostics": beam_diag_by_roi,
        "rcs_surrogate_note": (
            f"Probert-Jones + 4/3-Earth + USGS 3DEP per-turbine terrain MSL weighting "
            f"(sigma_ref={sigma_ref_m2:.1f} m^2 = {10.0 * math.log10(max(sigma_ref_m2, 1e-6)):.1f} dBsm, "
            f"elev={elev_deg:.3f} deg, n_pulses_ppi={int(n_pulses_ppi)})"
            if rcs_model == "four_thirds_earth_terrain"
            else (
                f"Probert-Jones + flat 4/3-Earth two-way Gaussian elevation weighting "
                f"(sigma_ref={sigma_ref_m2:.1f} m^2 = {10.0 * math.log10(max(sigma_ref_m2, 1e-6)):.1f} dBsm, "
                f"elev={elev_deg:.3f} deg, n_pulses_ppi={int(n_pulses_ppi)})"
                if rcs_model == "four_thirds_earth"
                else f"Legacy uncalibrated surrogate 44.0 + 10*log10((R/54)^2 * (25/r)^0.8) dBZ (n_pulses_ppi={int(n_pulses_ppi)})"
            )
        ),
        "storm_reference_provenance": "Empirical-Seeded Reference",
        "provenance": "Physics Simulation",
    }
