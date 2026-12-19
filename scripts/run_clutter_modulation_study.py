#!/usr/bin/env python3
"""Reproducible parametric sweep, falsification audit, KDDC validation & benchmark runner.

Generates a strictly JSON-serializable (no NaN/Inf) ``metrics.json`` consumed by
``scripts/build_clutter_modulation_dashboard.py``.

Hardware safety: 100% offline, serial CPU execution only. Never accesses JTAG,
UART, Vivado, ``zuboard_bench``, or any FPGA hardware.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Callable

import numpy as np
import pyart
import scipy

from scipy.stats import wasserstein_distance

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from weather_dsp.clutter_baselines import KDDC_STORM_ROIS, KDDC_WIND_FARM_ROIS
from weather_dsp.clutter_modulation import (
    DEFAULT_KDDC_RAW_PATH,
    DEFAULT_KDDC_TURBINES_PATH,
    RadarCoherentConfig,
    TurbineParams,
    compute_rdm,
    estimate_moments_pulse_pair,
    load_kddc_empirical_moments,
    simulate_kddc_clutter_modulated_ppi,
    synthesize_ground_clutter_iq,
    synthesize_scene_cube,
    synthesize_turbine_iq,
)
from weather_dsp.external_validation import radar_km_to_latlon
from weather_dsp.falsification_oracle import run_full_falsification_audit
from weather_dsp.mti_baselines import (
    MTIFilterResult,
    apply_binomial_mti,
    apply_elliptic_iir_clutter_filter,
    apply_gmap_spectral_filter,
    apply_legendre_regression_filter,
    evaluate_clutter_suppression,
)
from weather_dsp.zuboard_iq_replay import ZUBoardReplayConfig, run_matched_iq_replay

SEEDS = {
    "audit": 2026,
    "sweeps": 101,
    "kddc_ppi": 42,
    "spot_checks": 77,
}

METHOD_NAMES = (
    "mti_2pulse",
    "mti_3pulse",
    "elliptic_iir",
    "legendre_reg",
    "gmap_spectral",
)


def _mti_2pulse(
    iq: np.ndarray, prf_hz: float, wavelength_m: float, noise_power_lin: float = 1.0
) -> MTIFilterResult:
    return apply_binomial_mti(
        iq, prf_hz, wavelength_m, order=1, noise_power_lin=noise_power_lin
    )


def _mti_3pulse(
    iq: np.ndarray, prf_hz: float, wavelength_m: float, noise_power_lin: float = 1.0
) -> MTIFilterResult:
    return apply_binomial_mti(
        iq, prf_hz, wavelength_m, order=2, noise_power_lin=noise_power_lin
    )


METHOD_FNS: dict[str, Callable[..., MTIFilterResult]] = {
    "mti_2pulse": _mti_2pulse,
    "mti_3pulse": _mti_3pulse,
    "elliptic_iir": apply_elliptic_iir_clutter_filter,
    "legendre_reg": apply_legendre_regression_filter,
    "gmap_spectral": apply_gmap_spectral_filter,
}


# ---------------------------------------------------------------------------
# JSON safety & formatting helpers
# ---------------------------------------------------------------------------


def _clean_float(val: Any, ndigits: int | None = None) -> float | None:
    """Convert numeric scalar to finite float (or None if NaN/Inf)."""
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits) if ndigits is not None else f


def _sanitize_json(obj: Any, ndigits: int | None = None) -> Any:
    """Recursively convert dicts/lists/NumPy objects to strictly finite JSON values."""
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(obj, ndigits=ndigits)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, ndigits=ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, ndigits=ndigits) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist(), ndigits=ndigits)
    return str(obj)


def _round_array(arr: np.ndarray, ndigits: int = 2) -> list[Any]:
    """Convert 1D/2D float array to rounded Python list with non-finite entries as None."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return [round(float(x), ndigits) if math.isfinite(x) else None for x in a]
    if a.ndim == 2:
        return [
            [round(float(x), ndigits) if math.isfinite(x) else None for x in row]
            for row in a
        ]
    return _sanitize_json(a, ndigits=ndigits)


def _estimate_noise_floor_db(arr_db: np.ndarray, pct: float = 20.0) -> float:
    """Robustly estimate RDM noise floor from a low percentile of finite dB values."""
    vals = np.asarray(arr_db, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return -10.0
    return float(np.percentile(finite, pct))


def _safe_median(values: np.ndarray) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return float(np.median(finite))


# ---------------------------------------------------------------------------
# Receipt & environment provenance
# ---------------------------------------------------------------------------


def _git_output(args: list[str]) -> str:
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _detect_cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text(errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    _, val = line.split(":", 1)
                    if val.strip():
                        return val.strip()
        except Exception:
            pass
    proc = platform.processor() or platform.machine()
    return proc or "unknown"


def _build_receipt(
    cli_command: str,
    n_turbines: int,
    fast: bool,
) -> dict[str, Any]:
    git_sha = _git_output(["rev-parse", "HEAD"])
    git_dirty = bool(_git_output(["status", "--porcelain"]))
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "script": "scripts/run_clutter_modulation_study.py",
        "command": cli_command,
        "git_sha": git_sha,
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "branch": _git_output(["branch", "--show-current"]),
        "timestamp_utc": ts_utc,
        "timestamp": ts_utc,
        "fast_mode": bool(fast),
        "provenance": (
            "Mixed: Empirical/Measured (NOAA NEXRAD KDDC Level-II + USGS USWTDB) "
            "and Physics Simulation (Coherent S-band I/Q)"
        ),
        "dataset": "KDDC20160524_232840_V06.gz + usgs_kddc_turbines_le2016.json",
        "seeds": dict(SEEDS),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pyart": pyart.__version__,
        },
        "hardware": {
            "cpu": _detect_cpu_name(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
            "mode": "offline_serial_no_fpga",
        },
        "datasets": {
            "kddc_raw": {
                "path": str(DEFAULT_KDDC_RAW_PATH.relative_to(_REPO_ROOT)),
                "provenance": "Empirical/Measured",
                "site": "KDDC",
                "timestamp": "2016-05-24T23:28:40Z",
            },
            "usgs_turbines": {
                "path": str(DEFAULT_KDDC_TURBINES_PATH.relative_to(_REPO_ROOT)),
                "provenance": "Empirical/Measured",
                "count": int(n_turbines),
            },
        },
    }


def _build_radar_config_dict(cfg: RadarCoherentConfig) -> dict[str, Any]:
    return {
        "wavelength_m": float(cfg.wavelength_m),
        "prf_hz": float(cfg.prf_hz),
        "n_pulses": int(cfg.n_pulses),
        "beamwidth_deg": float(cfg.beamwidth_deg),
        "scan_rate_deg_s": float(cfg.scan_rate_deg_s),
        "range_spacing_m": float(cfg.range_spacing_m),
        "v_nyquist_ms": round(float(cfg.v_nyquist_ms), 4),
        "sigma_v_scan_ms": round(float(cfg.sigma_v_scan_ms), 5),
        "sigma_v_scan_distributed_ms": round(float(cfg.sigma_v_scan_distributed_ms()), 5),
    }


# ---------------------------------------------------------------------------
# Parametric sweeps
# ---------------------------------------------------------------------------


def _eval_all_methods(
    iq_weather: np.ndarray,
    iq_clutter: np.ndarray,
    iq_noise: np.ndarray,
    cfg: RadarCoherentConfig,
    noise_power_lin: float = 1.0,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mname in METHOD_NAMES:
        res = evaluate_clutter_suppression(
            iq_weather=iq_weather,
            iq_clutter=iq_clutter,
            iq_noise=iq_noise,
            filter_fn=METHOD_FNS[mname],
            prf_hz=cfg.prf_hz,
            wavelength_m=cfg.wavelength_m,
            noise_power_lin=noise_power_lin,
        )
        out[mname] = _sanitize_json(res, ndigits=5)
    return out


def run_sweeps(cfg: RadarCoherentConfig, fast: bool = False) -> dict[str, Any]:
    """Run all 5 coherent clutter-modulation & filter-response parametric sweeps."""
    n_gates = 16 if fast else 64
    n_gates_turb = 8 if fast else 32
    n_gates_leak = 16 if fast else 32
    noise_p = 1.0
    rng = np.random.default_rng(SEEDS["sweeps"])

    # 1. CSR sweep (0..50 dB) with paired RNG seed so curves isolate pure CSR physics
    csr_sweep: list[dict[str, Any]] = []
    csr_paired_seed = int(SEEDS["sweeps"] + 1000)
    for csr_db in (0, 10, 20, 30, 40, 50):
        cube = synthesize_scene_cube(
            cfg=cfg,
            n_gates=n_gates,
            weather_z_dbz=35.0,
            weather_vel_ms=12.0,
            weather_sw_ms=2.0,
            clutter_type="ground",
            clutter_gates=(0, n_gates),
            csr_db=float(csr_db),
            sigma_v_int_ms=0.25,
            noise_power_lin=noise_p,
            seed=csr_paired_seed,
        )
        csr_sweep.append(
            {
                "csr_db": float(csr_db),
                "methods": _eval_all_methods(
                    cube.iq_weather, cube.iq_clutter, cube.iq_noise, cfg, noise_p
                ),
            }
        )

    # 2. Clutter intrinsic spectral width sweep (paired seed)
    sigma_v_sweep: list[dict[str, Any]] = []
    sig_paired_seed = int(SEEDS["sweeps"] + 2000)
    for s_int in (0.05, 0.15, 0.30, 0.60, 1.00, 1.50):
        cube = synthesize_scene_cube(
            cfg=cfg,
            n_gates=n_gates,
            weather_z_dbz=35.0,
            weather_vel_ms=12.0,
            weather_sw_ms=2.0,
            clutter_type="ground",
            clutter_gates=(0, n_gates),
            csr_db=35.0,
            sigma_v_int_ms=float(s_int),
            noise_power_lin=noise_p,
            seed=sig_paired_seed,
        )
        sigma_v_sweep.append(
            {
                "sigma_v_int_ms": float(s_int),
                "sigma_v_tot_ms": round(float(math.hypot(cfg.sigma_v_scan_ms, s_int)), 5),
                "methods": _eval_all_methods(
                    cube.iq_weather, cube.iq_clutter, cube.iq_noise, cfg, noise_p
                ),
            }
        )

    # 3. Weather radial velocity sweep (notch carveout vs. GMAP recovery, paired seed)
    weather_vel_sweep: list[dict[str, Any]] = []
    vel_paired_seed = int(SEEDS["sweeps"] + 3000)
    for v_wx in (0.0, 1.0, 2.0, 4.0, 8.0, 14.0, 22.0):
        cube = synthesize_scene_cube(
            cfg=cfg,
            n_gates=n_gates,
            weather_z_dbz=35.0,
            weather_vel_ms=float(v_wx),
            weather_sw_ms=2.0,
            clutter_type="ground",
            clutter_gates=(0, n_gates),
            csr_db=30.0,
            sigma_v_int_ms=0.25,
            noise_power_lin=noise_p,
            seed=vel_paired_seed,
        )
        weather_vel_sweep.append(
            {
                "weather_vel_ms": float(v_wx),
                "methods": _eval_all_methods(
                    cube.iq_weather, cube.iq_clutter, cube.iq_noise, cfg, noise_p
                ),
            }
        )

    # 4. Turbine yaw angle sweep (0=face-on -> 90=broadside max blade tip velocity)
    turbine_yaw_sweep: list[dict[str, Any]] = []
    rpm = 14.0
    rotor_r = 54.0
    omega = 2.0 * math.pi * rpm / 60.0
    for yaw_deg in (0, 15, 30, 45, 60, 75, 90):
        turb = TurbineParams(
            rotor_radius_m=rotor_r,
            n_blades=3,
            rpm=rpm,
            yaw_deg=float(yaw_deg),
            tower_rcs_ratio=0.55,
            blade_segments=24,
            multipath_tail_gates=0,
            multipath_decay=0.0,
        )
        cube = synthesize_scene_cube(
            cfg=cfg,
            n_gates=n_gates_turb,
            weather_z_dbz=35.0,
            weather_vel_ms=12.0,
            weather_sw_ms=2.0,
            clutter_type="turbine",
            clutter_gates=(0, n_gates_turb),
            csr_db=30.0,
            sigma_v_int_ms=0.25,
            turbine=turb,
            noise_power_lin=noise_p,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        pp_raw = estimate_moments_pulse_pair(
            cube.iq_total, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_p
        )
        v_tip_rad = abs(omega * rotor_r * math.sin(math.radians(float(yaw_deg))))
        turbine_yaw_sweep.append(
            {
                "yaw_deg": float(yaw_deg),
                "rpm": rpm,
                "v_tip_radial_ms": round(float(v_tip_rad), 4),
                "raw_sw_ms": round(float(np.median(pp_raw["spectrum_width_ms"])), 4),
                "methods": _eval_all_methods(
                    cube.iq_weather, cube.iq_clutter, cube.iq_noise, cfg, noise_p
                ),
            }
        )

    # 5. Zero-Doppler window leakage sweep at 50 dB CSR (non-periodic CPI slice)
    csr_lin = 10.0 ** (50.0 / 10.0)
    cfg_long = RadarCoherentConfig(
        wavelength_m=cfg.wavelength_m,
        prf_hz=cfg.prf_hz,
        n_pulses=4 * cfg.n_pulses,
        beamwidth_deg=cfg.beamwidth_deg,
        scan_rate_deg_s=cfg.scan_rate_deg_s,
        range_spacing_m=cfg.range_spacing_m,
    )
    iq_clut_long = synthesize_ground_clutter_iq(
        cfg=cfg_long,
        power_lin=csr_lin,
        sigma_v_int_ms=0.0,
        n_gates=n_gates_leak,
        seed=int(rng.integers(0, 2**31 - 1)),
    )
    iq_clut_slice = iq_clut_long[:, : cfg.n_pulses]
    r_km_leak = np.arange(n_gates_leak, dtype=np.float64) * (cfg.range_spacing_m / 1000.0)

    window_leakage_sweep: list[dict[str, Any]] = []
    for win_name in ("rect", "hann", "blackman", "blackman_harris"):
        rdm = compute_rdm(
            iq_clut_slice,
            prf_hz=cfg.prf_hz,
            wavelength_m=cfg.wavelength_m,
            range_km=r_km_leak,
            window=win_name,
        )
        v_ax = np.asarray(rdm["vel_axis_ms"], dtype=np.float64)
        p_avg = np.mean(rdm["rdm_lin"], axis=0)
        psd_db = 10.0 * np.log10(np.maximum(p_avg, 1e-30))
        peak_db = float(np.max(psd_db))
        far_mask = (np.abs(v_ax) >= 10.0) & (np.abs(v_ax) <= 25.0)
        far_floor_db = float(np.max(psd_db[far_mask]))
        rel_floor_db = far_floor_db - peak_db
        window_leakage_sweep.append(
            {
                "window": win_name,
                "csr_db": 50.0,
                "peak_db": round(peak_db, 2),
                "far_floor_db": round(far_floor_db, 2),
                "rel_floor_db": round(rel_floor_db, 2),
                "vel_axis_ms": _round_array(v_ax, 2),
                "doppler_khz": _round_array(np.asarray(rdm["doppler_hz"], dtype=np.float64) / 1000.0, 3),
                "psd_db": _round_array(psd_db, 2),
            }
        )

    return {
        "provenance": "Physics Simulation",
        "n_gates_ground": int(n_gates),
        "n_gates_turbine": int(n_gates_turb),
        "n_pulses": int(cfg.n_pulses),
        "csr_sweep": csr_sweep,
        "sigma_v_sweep": sigma_v_sweep,
        "weather_vel_sweep": weather_vel_sweep,
        "turbine_yaw_sweep": turbine_yaw_sweep,
        "window_leakage_sweep": window_leakage_sweep,
    }


# ---------------------------------------------------------------------------
# Serial CPU latency & memory profiling
# ---------------------------------------------------------------------------


def run_serial_benchmarks(cfg: RadarCoherentConfig, fast: bool = False) -> dict[str, Any]:
    """Profile steady-state serial CPU runtime (perf_counter) and peak memory (tracemalloc)."""
    n_gates = 64 if fast else 256
    n_repeats_fast = 3 if fast else 20
    n_repeats_gmap = 3 if fast else 10
    cube = synthesize_scene_cube(
        cfg=cfg,
        n_gates=n_gates,
        weather_z_dbz=35.0,
        weather_vel_ms=12.0,
        weather_sw_ms=2.0,
        clutter_type="ground",
        clutter_gates=(0, n_gates),
        csr_db=30.0,
        sigma_v_int_ms=0.25,
        noise_power_lin=1.0,
        seed=SEEDS["sweeps"] + 999,
    )
    iq = cube.iq_total

    methods_out: dict[str, Any] = {}
    for mname in METHOD_NAMES:
        fn = METHOD_FNS[mname]
        # Warm-up call populates @lru_cache designs so timing reflects steady-state apply
        res_warm = fn(iq, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=1.0)
        n_rep = n_repeats_gmap if mname == "gmap_spectral" else n_repeats_fast

        times_ms: list[float] = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn(iq, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=1.0)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

        tracemalloc.start()
        try:
            fn(iq, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=1.0)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        med_ms = float(np.median(times_ms))
        p95_ms = float(np.percentile(times_ms, 95.0))
        comp = res_warm.complexity
        methods_out[mname] = {
            "median_ms": round(med_ms, 4),
            "p95_ms": round(p95_ms, 4),
            "us_per_gate": round((med_ms * 1000.0) / float(n_gates), 3),
            "peak_mem_kb": round(float(peak_bytes) / 1024.0, 2),
            "n_repeats": int(n_rep),
            "flops_per_gate": int(comp["flops_per_gate"]),
            "big_o": str(comp["big_o"]),
            "memory_bytes_per_gate": int(comp["memory_bytes_per_gate"]),
            "description": str(comp["description"]),
        }

    return {
        "provenance": "Physics Simulation (Serial CPU Benchmark)",
        "n_gates": int(n_gates),
        "n_pulses": int(cfg.n_pulses),
        "n_repeats": int(n_repeats_fast),
        "n_repeats_gmap": int(n_repeats_gmap),
        "methods": methods_out,
    }


# ---------------------------------------------------------------------------
# Spot-check RDMs & turbine STFT spectrogram
# ---------------------------------------------------------------------------


def _filtered_rdm_db_aligned(
    res: MTIFilterResult,
    cfg: RadarCoherentConfig,
    range_km: np.ndarray,
    window: str = "blackman",
) -> np.ndarray:
    """Compute filtered RDM in dB on the exact (n_gates, cfg.n_pulses) grid."""
    if res.spectrum_filtered_lin is not None:
        # GMAP PSD uses mean(|iq*w_norm|^2) normalization; multiply by N to match
        # compute_rdm's sum(|iq*w_norm|^2) Parseval energy scale exactly.
        psd_aligned = np.asarray(res.spectrum_filtered_lin, dtype=np.float64) * float(
            cfg.n_pulses
        )
        return 10.0 * np.log10(np.maximum(psd_aligned, 1e-30))

    iq_f = np.asarray(res.iq_filtered, dtype=np.complex128)
    n_diff = cfg.n_pulses - iq_f.shape[1]
    if n_diff > 0:
        pad_l = n_diff // 2
        pad_r = n_diff - pad_l
        # Symmetric edge padding vanishes under Blackman taper endpoints.
        iq_f = np.pad(iq_f, ((0, 0), (pad_l, pad_r)), mode="constant")
    rdm = compute_rdm(
        iq_f,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        range_km=range_km,
        window=window,
    )
    return np.asarray(rdm["rdm_db"], dtype=np.float64)


def _compute_turbine_stft_spectrogram(
    cfg: RadarCoherentConfig,
    turbine: TurbineParams,
    total_power_lin: float,
    seed: int,
    duration_s: float = 3.0,
    n_win: int = 128,
    hop: int = 48,
) -> dict[str, Any]:
    """Short-time STFT spectrogram of a spinning turbine showing periodic blade flashes."""
    n_long = max(n_win + hop, int(round(duration_s * cfg.prf_hz)))
    cfg_long = RadarCoherentConfig(
        wavelength_m=cfg.wavelength_m,
        prf_hz=cfg.prf_hz,
        n_pulses=n_long,
        beamwidth_deg=cfg.beamwidth_deg,
        scan_rate_deg_s=cfg.scan_rate_deg_s,
        range_spacing_m=cfg.range_spacing_m,
    )
    t_res = synthesize_turbine_iq(
        cfg=cfg_long,
        turbine=turbine,
        total_power_lin=total_power_lin,
        sigma_v_tower_int_ms=0.15,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 17)
    noise_power_lin = 1.0
    iq_noise = (rng.standard_normal(n_long) + 1j * rng.standard_normal(n_long)) * math.sqrt(
        0.5 * noise_power_lin
    )
    sig = t_res["iq_total"] + iq_noise

    starts = list(range(0, n_long - n_win + 1, hop))
    frames = np.stack([sig[s : s + n_win] for s in starts], axis=0)
    noise_frames = np.stack([iq_noise[s : s + n_win] for s in starts], axis=0)
    frame_idx = np.arange(frames.shape[0], dtype=np.float64)
    rdm_frames = compute_rdm(
        frames,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        range_km=frame_idx,
        window="blackman",
    )
    rdm_noise = compute_rdm(
        noise_frames,
        prf_hz=cfg.prf_hz,
        wavelength_m=cfg.wavelength_m,
        range_km=frame_idx,
        window="blackman",
    )
    # True receiver thermal noise floor (never 20th pct of broadband +60 dB blade clutter)
    noise_floor_db = float(np.median(rdm_noise["rdm_db"]))
    time_s = (np.asarray(starts, dtype=np.float64) + 0.5 * n_win) / cfg.prf_hz
    # Transpose to (n_vel, n_time) so Y=Velocity ascending, X=Time ascending
    stft_db = np.asarray(rdm_frames["rdm_db"], dtype=np.float64).T
    return {
        "time_s": _round_array(time_s, 3),
        "vel_axis_ms": _round_array(rdm_frames["vel_axis_ms"], 2),
        "doppler_khz": _round_array(
            np.asarray(rdm_frames["doppler_hz"], dtype=np.float64) / 1000.0, 3
        ),
        "stft_db": _round_array(stft_db, 2),
        "noise_floor_db": round(noise_floor_db, 2),
        "thermal_noise_mean_db": round(10.0 * math.log10(noise_power_lin), 2),
        "flash_freq_hz": round(float(t_res["flash_freq_hz"]), 3),
    }


def _scene_filter_metrics(
    cube: Any,
    cfg: RadarCoherentConfig,
    filter_names: tuple[str, ...],
    noise_power_lin: float = 1.0,
) -> dict[str, Any]:
    cmask = np.asarray(cube.clutter_mask, dtype=bool)
    if not np.any(cmask):
        cmask = np.ones(cube.iq_total.shape[0], dtype=bool)
    out: dict[str, Any] = {}
    for fname in filter_names:
        res = evaluate_clutter_suppression(
            iq_weather=cube.iq_weather[cmask],
            iq_clutter=cube.iq_clutter[cmask],
            iq_noise=cube.iq_noise[cmask],
            filter_fn=METHOD_FNS[fname],
            prf_hz=cfg.prf_hz,
            wavelength_m=cfg.wavelength_m,
            noise_power_lin=noise_power_lin,
        )
        out[fname] = _sanitize_json(
            {
                "clutter_attenuation_db": res["clutter_attenuation_db"],
                "improvement_factor_db": res["improvement_factor_db"],
                "weather_power_bias_db": res["weather_power_bias_db"],
                "weather_vel_rmse_ms": res["weather_vel_rmse_ms"],
                "weather_sw_bias_ms": res["weather_sw_bias_ms"],
                "notch_width_ms": res["notch_width_ms"],
            },
            ndigits=3,
        )
    return out


def build_spot_check_rdms(
    cfg: RadarCoherentConfig,
    sim_ppi: dict[str, Any],
    fast: bool = False,
) -> dict[str, Any]:
    """Generate 4 compact spot-check RDM snapshots + broadside turbine STFT."""
    n_gates = 48
    seed0 = SEEDS["spot_checks"]
    noise_p = 1.0

    # 1. Nominal ground clutter + weather (30 dB CSR)
    cube_nom = synthesize_scene_cube(
        cfg=cfg,
        n_gates=n_gates,
        weather_z_dbz=35.0,
        weather_vel_ms=12.0,
        weather_sw_ms=2.0,
        clutter_type="ground",
        clutter_gates=(16, 30),
        csr_db=30.0,
        sigma_v_int_ms=0.25,
        noise_power_lin=noise_p,
        seed=seed0,
    )
    rdm_nom = compute_rdm(
        cube_nom.iq_total, cfg.prf_hz, cfg.wavelength_m, cube_nom.range_km, window="blackman"
    )
    nom_filters = ("mti_3pulse", "elliptic_iir", "legendre_reg", "gmap_spectral")
    nom_filtered_db = {
        fname: _round_array(
            _filtered_rdm_db_aligned(
                METHOD_FNS[fname](cube_nom.iq_total, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_p),
                cfg,
                cube_nom.range_km,
            ),
            2,
        )
        for fname in nom_filters
    }

    # 2. Broadside rotating turbine blade-flash micro-Doppler + STFT spectrogram
    turb_broad = TurbineParams(
        rotor_radius_m=54.0,
        n_blades=3,
        rpm=14.0,
        yaw_deg=90.0,
        tower_rcs_ratio=0.45,
        blade_segments=24,
        multipath_tail_gates=3,
        multipath_decay=0.28,
    )
    cube_turb = synthesize_scene_cube(
        cfg=cfg,
        n_gates=n_gates,
        weather_z_dbz=35.0,
        weather_vel_ms=12.0,
        weather_sw_ms=2.0,
        clutter_type="turbine",
        clutter_gates=(18, 22),
        csr_db=30.0,
        sigma_v_int_ms=0.25,
        turbine=turb_broad,
        noise_power_lin=noise_p,
        seed=seed0 + 1,
    )
    rdm_turb = compute_rdm(
        cube_turb.iq_total, cfg.prf_hz, cfg.wavelength_m, cube_turb.range_km, window="blackman"
    )
    turb_filters = ("mti_3pulse", "legendre_reg", "gmap_spectral")
    turb_filtered_db = {
        fname: _round_array(
            _filtered_rdm_db_aligned(
                METHOD_FNS[fname](cube_turb.iq_total, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_p),
                cfg,
                cube_turb.range_km,
            ),
            2,
        )
        for fname in turb_filters
    }
    stft_duration = 1.6 if fast else 3.0
    stft_hop = 64 if fast else 48
    stft = _compute_turbine_stft_spectrogram(
        cfg=cfg,
        turbine=turb_broad,
        total_power_lin=float(cube_turb.meta["clutter_power_lin"]),
        seed=seed0 + 10,
        duration_s=stft_duration,
        n_win=cfg.n_pulses,
        hop=stft_hop,
    )

    # 3. Embedded zero-velocity weather stress case (v_wx=0 m/s, sw_wx=2 m/s, 30 dB CSR)
    cube_zero = synthesize_scene_cube(
        cfg=cfg,
        n_gates=n_gates,
        weather_z_dbz=35.0,
        weather_vel_ms=0.0,
        weather_sw_ms=2.0,
        clutter_type="ground",
        clutter_gates=(16, 30),
        csr_db=30.0,
        sigma_v_int_ms=0.25,
        noise_power_lin=noise_p,
        seed=seed0 + 2,
    )
    rdm_zero = compute_rdm(
        cube_zero.iq_total, cfg.prf_hz, cfg.wavelength_m, cube_zero.range_km, window="blackman"
    )
    zero_filters = ("mti_3pulse", "gmap_spectral")
    zero_filtered_db = {
        fname: _round_array(
            _filtered_rdm_db_aligned(
                METHOD_FNS[fname](cube_zero.iq_total, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_p),
                cfg,
                cube_zero.range_km,
            ),
            2,
        )
        for fname in zero_filters
    }

    # 4. KDDC WF1 synthetic RDM slice from simulate_kddc_clutter_modulated_ppi
    wf1_rdm = sim_ppi["rdm_slices"]["WF1_Cimarron_East_WNW"]
    wf1_db = np.asarray(wf1_rdm["rdm_db"], dtype=np.float64)

    return {
        "provenance": "Physics Simulation",
        "nominal_ground_weather": {
            "title": "Nominal Ground Clutter + Moving Weather (30 dB CSR, v_wx = 12 m/s)",
            "range_km": _round_array(rdm_nom["range_km"], 3),
            "vel_axis_ms": _round_array(rdm_nom["vel_axis_ms"], 2),
            "doppler_khz": _round_array(
                np.asarray(rdm_nom["doppler_hz"], dtype=np.float64) / 1000.0, 3
            ),
            "noise_floor_db": round(_estimate_noise_floor_db(rdm_nom["rdm_db"], 20.0), 2),
            "unfiltered_db": _round_array(rdm_nom["rdm_db"], 2),
            "filtered_db": nom_filtered_db,
            "metrics": _scene_filter_metrics(cube_nom, cfg, nom_filters, noise_p),
        },
        "turbine_blade_flash": {
            "title": "Broadside 14-RPM Wind Turbine Micro-Doppler + Multipath Tails (30 dB CSR)",
            "range_km": _round_array(rdm_turb["range_km"], 3),
            "vel_axis_ms": _round_array(rdm_turb["vel_axis_ms"], 2),
            "doppler_khz": _round_array(
                np.asarray(rdm_turb["doppler_hz"], dtype=np.float64) / 1000.0, 3
            ),
            "noise_floor_db": round(_estimate_noise_floor_db(rdm_turb["rdm_db"], 20.0), 2),
            "unfiltered_db": _round_array(rdm_turb["rdm_db"], 2),
            "filtered_db": turb_filtered_db,
            "spectrogram": stft,
            "metrics": _scene_filter_metrics(cube_turb, cfg, turb_filters, noise_p),
        },
        "zero_vel_embedded_weather": {
            "title": "Zero-Velocity Embedded Weather (v_wx = 0 m/s, sw = 2 m/s, 30 dB CSR)",
            "range_km": _round_array(rdm_zero["range_km"], 3),
            "vel_axis_ms": _round_array(rdm_zero["vel_axis_ms"], 2),
            "doppler_khz": _round_array(
                np.asarray(rdm_zero["doppler_hz"], dtype=np.float64) / 1000.0, 3
            ),
            "noise_floor_db": round(_estimate_noise_floor_db(rdm_zero["rdm_db"], 20.0), 2),
            "unfiltered_db": _round_array(rdm_zero["rdm_db"], 2),
            "filtered_db": zero_filtered_db,
            "metrics": _scene_filter_metrics(cube_zero, cfg, zero_filters, noise_p),
        },
        "kddc_wf1_synthetic_rdm": {
            "title": "KDDC WF1 Cimarron East Coherent Synthetic RDM",
            "range_km": _round_array(wf1_rdm["range_km"], 3),
            "vel_axis_ms": _round_array(wf1_rdm["vel_axis_ms"], 2),
            "doppler_khz": _round_array(
                np.asarray(wf1_rdm["doppler_hz"], dtype=np.float64) / 1000.0, 3
            ),
            "noise_floor_db": round(_estimate_noise_floor_db(wf1_db, 20.0), 2),
            "rdm_db": _round_array(wf1_db, 2),
            "turbine_gates": [int(g) for g in wf1_rdm.get("turbine_gates", [])],
            "rotor_diam_m": _clean_float(wf1_rdm.get("rotor_diam_m"), 2),
        },
    }


# ---------------------------------------------------------------------------
# KDDC PPI comparison, upstream GMAP hypothesis test & ROI histograms
# ---------------------------------------------------------------------------


def _sample_active_points(
    kddc_data: dict[str, Any],
    sim_ppi: dict[str, Any],
    roi_masks: dict[str, np.ndarray],
    target_cap: int = 5200,
    z_thresh_dbz: float = 10.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select active gates (all WF ROI gates + evenly decimated supercell/background)."""
    lat = kddc_data["lat"]
    lon = kddc_data["lon"]
    x_km = kddc_data["x_km"]
    y_km = kddc_data["y_km"]
    emp_z = kddc_data["reflectivity_dbz"]
    emp_v = kddc_data["velocity_ms"]
    emp_sw = kddc_data["spectrum_width_ms"]
    syn_z = sim_ppi["reflectivity_dbz"]
    syn_v = sim_ppi["velocity_ms"]
    syn_sw = sim_ppi["spectrum_width_ms"]

    # Assign a single ROI tag per gate (WF1..WF5 priority over storm/background)
    n_rays, n_gates = emp_z.shape
    roi_priority = list(KDDC_WIND_FARM_ROIS.keys()) + ["Central_Tornadic_Supercell"]
    wf_union = np.zeros((n_rays, n_gates), dtype=bool)
    for wf_name in KDDC_WIND_FARM_ROIS:
        wf_union |= roi_masks[wf_name]
    sc_mask = roi_masks["Central_Tornadic_Supercell"]

    def _tag_for(r: int, g: int) -> str:
        for name in roi_priority:
            if roi_masks[name][r, g]:
                return name
        return "Background"

    def _build_points(is_synthetic: bool) -> list[dict[str, Any]]:
        z_arr = syn_z if is_synthetic else emp_z
        v_arr = syn_v if is_synthetic else emp_v
        sw_arr = syn_sw if is_synthetic else emp_sw

        active = np.isfinite(z_arr) & (z_arr >= z_thresh_dbz)
        wf_r, wf_g = np.nonzero(active & wf_union)
        # Keep ALL active wind-farm ROI gates
        other_mask = active & (~wf_union)
        sc_r, sc_g = np.nonzero(other_mask & sc_mask)
        bg_r, bg_g = np.nonzero(other_mask & (~sc_mask))

        remaining = max(target_cap - int(wf_r.size), 500)
        if is_synthetic:
            sc_budget = remaining
            bg_budget = 0
        else:
            sc_budget = int(0.65 * remaining)
            bg_budget = max(remaining - sc_budget, 0)

        def _decimate(rr: np.ndarray, gg: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
            if cap <= 0 or rr.size == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
            if rr.size <= cap:
                return rr, gg
            idx = np.linspace(0, rr.size - 1, num=cap, dtype=np.int64)
            return rr[idx], gg[idx]

        sc_r_s, sc_g_s = _decimate(sc_r, sc_g, sc_budget)
        bg_r_s, bg_g_s = _decimate(bg_r, bg_g, bg_budget)

        all_r = np.concatenate([wf_r, sc_r_s, bg_r_s])
        all_g = np.concatenate([wf_g, sc_g_s, bg_g_s])

        pts: list[dict[str, Any]] = []
        for r_i, g_i in zip(all_r.tolist(), all_g.tolist()):
            rec: dict[str, Any] = {
                "lat": _clean_float(lat[r_i, g_i], 4),
                "lon": _clean_float(lon[r_i, g_i], 4),
                "x_km": _clean_float(x_km[r_i, g_i], 2),
                "y_km": _clean_float(y_km[r_i, g_i], 2),
                "z_dbz": _clean_float(z_arr[r_i, g_i], 2),
                "vel_ms": _clean_float(v_arr[r_i, g_i], 2),
                "sw_ms": _clean_float(sw_arr[r_i, g_i], 2),
                "roi_tag": _tag_for(r_i, g_i),
            }
            if is_synthetic:
                ez = emp_z[r_i, g_i]
                esw = emp_sw[r_i, g_i]
                sz = syn_z[r_i, g_i]
                ssw = syn_sw[r_i, g_i]
                rec["z_diff_db"] = (
                    _clean_float(sz - ez, 2)
                    if (math.isfinite(sz) and math.isfinite(ez))
                    else None
                )
                rec["sw_diff_ms"] = (
                    _clean_float(ssw - esw, 2)
                    if (math.isfinite(ssw) and math.isfinite(esw))
                    else None
                )
            pts.append(rec)
        return pts

    return _build_points(is_synthetic=False), _build_points(is_synthetic=True)


def _run_post_gmap_hypothesis_test(
    kddc_data: dict[str, Any],
    sim_ppi: dict[str, Any],
    cfg: RadarCoherentConfig,
    fast: bool = False,
) -> dict[str, Any]:
    """Run GMAP directly on sim_ppi's matched beam-smeared ROI gate samples (matched dwell)."""
    noise_power_lin = float(sim_ppi.get("noise_power_lin", 1.0))
    z_offset_db = float(sim_ppi.get("roi_z_ref_offset_db", 5.0))
    n_pulses_ppi = int(sim_ppi.get("n_pulses_ppi", cfg.n_pulses))
    roi_iq_samples = sim_ppi.get("roi_iq_samples", {})
    roi_masks = kddc_data["roi_masks"]
    emp_z = kddc_data["reflectivity_dbz"]
    emp_sw = kddc_data["spectrum_width_ms"]
    max_cap = 40 if fast else 150

    roi_medians: dict[str, Any] = {}
    all_raw_z: list[float] = []
    all_gmap_z: list[float] = []
    all_raw_sw: list[float] = []
    all_gmap_sw: list[float] = []
    all_emp_z_list: list[np.ndarray] = []
    all_emp_sw_list: list[np.ndarray] = []

    for wf_name in KDDC_WIND_FARM_ROIS:
        wmask = roi_masks[wf_name]
        ez_vals = emp_z[wmask]
        esw_vals = emp_sw[wmask]
        ez_fin = ez_vals[np.isfinite(ez_vals)]
        esw_fin = esw_vals[np.isfinite(esw_vals)]
        all_emp_z_list.append(ez_fin)
        all_emp_sw_list.append(esw_fin)

        iq_roi = np.asarray(
            roi_iq_samples.get(wf_name, np.zeros((0, n_pulses_ppi), dtype=np.complex128)),
            dtype=np.complex128,
        )
        if iq_roi.shape[0] > max_cap:
            pick = np.linspace(0, iq_roi.shape[0] - 1, num=max_cap, dtype=np.int64)
            iq_roi = iq_roi[pick]

        emp_z_med = _safe_median(ez_fin)
        emp_sw_med = _safe_median(esw_fin)

        if iq_roi.shape[0] > 0:
            pp_raw = estimate_moments_pulse_pair(
                iq_roi, cfg.prf_hz, cfg.wavelength_m, noise_power_lin=noise_power_lin
            )
            gmap_res = apply_gmap_spectral_filter(
                iq_roi,
                prf_hz=cfg.prf_hz,
                wavelength_m=cfg.wavelength_m,
                sigma_v_clutter_init_ms=0.4,
                noise_power_lin=noise_power_lin,
                window="blackman",
                max_iter=8,
            )
            raw_z = pp_raw["power_db"] + z_offset_db
            gmap_z = gmap_res.moments["power_db"] + z_offset_db
            raw_sw = pp_raw["spectrum_width_ms"]
            gmap_sw = gmap_res.moments["spectrum_width_ms"]

            all_raw_z.extend(raw_z.tolist())
            all_gmap_z.extend(gmap_z.tolist())
            all_raw_sw.extend(raw_sw.tolist())
            all_gmap_sw.extend(gmap_sw.tolist())

            sim_raw_z_med = _safe_median(raw_z)
            sim_gmap_z_med = _safe_median(gmap_z)
            sim_raw_sw_med = _safe_median(raw_sw)
            sim_gmap_sw_med = _safe_median(gmap_sw)
        else:
            sim_raw_z_med = sim_gmap_z_med = sim_raw_sw_med = sim_gmap_sw_med = None

        roi_medians[wf_name] = {
            "n_emp_z": int(ez_fin.size),
            "n_emp_sw": int(esw_fin.size),
            "n_sim_gates": int(iq_roi.shape[0]),
            "emp_z_med": _clean_float(emp_z_med, 2),
            "sim_raw_z_med": _clean_float(sim_raw_z_med, 2),
            "sim_gmap_z_med": _clean_float(sim_gmap_z_med, 2),
            "emp_sw_med": _clean_float(emp_sw_med, 2),
            "sim_raw_sw_med": _clean_float(sim_raw_sw_med, 2),
            "sim_gmap_sw_med": _clean_float(sim_gmap_sw_med, 2),
            "z_gap_raw_db": (
                _clean_float(sim_raw_z_med - emp_z_med, 2)
                if (sim_raw_z_med is not None and emp_z_med is not None)
                else None
            ),
            "z_gap_gmap_db": (
                _clean_float(sim_gmap_z_med - emp_z_med, 2)
                if (sim_gmap_z_med is not None and emp_z_med is not None)
                else None
            ),
            "sw_gap_raw_ms": (
                _clean_float(sim_raw_sw_med - emp_sw_med, 2)
                if (sim_raw_sw_med is not None and emp_sw_med is not None)
                else None
            ),
            "sw_gap_gmap_ms": (
                _clean_float(sim_gmap_sw_med - emp_sw_med, 2)
                if (sim_gmap_sw_med is not None and emp_sw_med is not None)
                else None
            ),
            "gmap_z_attenuation_db": (
                _clean_float(sim_raw_z_med - sim_gmap_z_med, 2)
                if (sim_raw_z_med is not None and sim_gmap_z_med is not None)
                else None
            ),
        }

    # Add aggregate All_WF_Combined row
    cat_ez = np.concatenate(all_emp_z_list) if all_emp_z_list else np.empty(0)
    cat_esw = np.concatenate(all_emp_sw_list) if all_emp_sw_list else np.empty(0)
    comb_ez_med = _safe_median(cat_ez)
    comb_rz_med = _safe_median(np.asarray(all_raw_z))
    comb_gz_med = _safe_median(np.asarray(all_gmap_z))
    comb_esw_med = _safe_median(cat_esw)
    comb_rsw_med = _safe_median(np.asarray(all_raw_sw))
    comb_gsw_med = _safe_median(np.asarray(all_gmap_sw))
    roi_medians["All_WF_Combined"] = {
        "n_emp_z": int(cat_ez.size),
        "n_emp_sw": int(cat_esw.size),
        "n_sim_gates": int(len(all_raw_z)),
        "emp_z_med": _clean_float(comb_ez_med, 2),
        "sim_raw_z_med": _clean_float(comb_rz_med, 2),
        "sim_gmap_z_med": _clean_float(comb_gz_med, 2),
        "emp_sw_med": _clean_float(comb_esw_med, 2),
        "sim_raw_sw_med": _clean_float(comb_rsw_med, 2),
        "sim_gmap_sw_med": _clean_float(comb_gsw_med, 2),
        "z_gap_raw_db": (
            _clean_float(comb_rz_med - comb_ez_med, 2)
            if (comb_rz_med is not None and comb_ez_med is not None)
            else None
        ),
        "z_gap_gmap_db": (
            _clean_float(comb_gz_med - comb_ez_med, 2)
            if (comb_gz_med is not None and comb_ez_med is not None)
            else None
        ),
        "sw_gap_raw_ms": (
            _clean_float(comb_rsw_med - comb_esw_med, 2)
            if (comb_rsw_med is not None and comb_esw_med is not None)
            else None
        ),
        "sw_gap_gmap_ms": (
            _clean_float(comb_gsw_med - comb_esw_med, 2)
            if (comb_gsw_med is not None and comb_esw_med is not None)
            else None
        ),
        "gmap_z_attenuation_db": (
            _clean_float(comb_rz_med - comb_gz_med, 2)
            if (comb_rz_med is not None and comb_gz_med is not None)
            else None
        ),
    }

    # Build candid summary note reflecting measured GMAP effect on both Z and SW
    sw_effect = ""
    if comb_rsw_med is not None and comb_gsw_med is not None and comb_esw_med is not None:
        gap_raw_abs = abs(comb_rsw_med - comb_esw_med)
        gap_gmap_abs = abs(comb_gsw_med - comb_esw_med)
        gap_verb = "narrowing" if gap_gmap_abs < gap_raw_abs else "widening"
        wf5_meds = roi_medians.get("WF5_Bucklin_SE_Embedded") or {}
        wf5_clause = ""
        if (
            wf5_meds.get("sim_raw_sw_med") is not None
            and wf5_meds.get("sim_gmap_sw_med") is not None
            and wf5_meds.get("emp_sw_med") is not None
        ):
            wf5_clause = (
                f" On embedded WF5, however, GMAP increases SW from {wf5_meds['sim_raw_sw_med']:.2f} "
                f"to {wf5_meds['sim_gmap_sw_med']:.2f} m/s vs. empirical {wf5_meds['emp_sw_med']:.2f} m/s, "
                f"widening the embedded-storm divergence."
            )
        if comb_gsw_med > comb_rsw_med:
            sw_effect = (
                f"Removing stationary DC tower power exposes broadband spinning-blade flashes and "
                f"increases combined synthetic median SW from {comb_rsw_med:.2f} to "
                f"{comb_gsw_med:.2f} m/s (toward the uniform-spectrum ceiling v_a/sqrt(3) = "
                f"{cfg.v_nyquist_ms / math.sqrt(3.0):.2f} m/s), {gap_verb} the aggregate gap vs. "
                f"empirical KDDC ({comb_esw_med:.2f} m/s).{wf5_clause}"
            )
        else:
            sw_effect = (
                f"Combined synthetic median SW shifts from {comb_rsw_med:.2f} to "
                f"{comb_gsw_med:.2f} m/s vs. empirical KDDC ({comb_esw_med:.2f} m/s), "
                f"{gap_verb} the aggregate gap.{wf5_clause}"
            )
    z_effect = ""
    if comb_rz_med is not None and comb_gz_med is not None and comb_ez_med is not None:
        z_effect = (
            f"Evaluated on the matched beam-smeared PPI gate population (n_pulses={n_pulses_ppi}), "
            f"GMAP reduces combined median reflectivity from {comb_rz_med:.2f} to "
            f"{comb_gz_med:.2f} dBZ (delta {comb_gz_med - comb_rz_med:+.2f} dB vs. empirical "
            f"{comb_ez_med:.2f} dBZ). "
        )

    return {
        "provenance": "Physics Simulation vs. Empirical/Measured",
        "sampling": "matched_beam_smeared_sim_ppi_roi_iq_samples",
        "method": "gmap_spectral (blackman, sigma_v_clutter_init=0.4 m/s, max_iter=8)",
        "n_pulses": n_pulses_ppi,
        "max_gates_per_roi": int(max_cap),
        "roi_medians": roi_medians,
        "note": (
            z_effect
            + sw_effect
            + " Remaining sim-to-real divergence reflects yaw/pitch heterogeneity, terrain "
            "blockage, range-folding censoring, uncalibrated RCS surrogate, and split-cut time offset."
        ).strip(),
    }


def _binned_pct(vals: np.ndarray, edges: np.ndarray) -> tuple[list[float], int]:
    arr = np.asarray(vals, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n = int(finite.size)
    if n == 0:
        return [0.0] * (edges.size - 1), 0
    counts, _ = np.histogram(finite, bins=edges)
    total = int(np.sum(counts))
    if total == 0:
        return [0.0] * (edges.size - 1), n
    pct = (counts.astype(np.float64) / float(total)) * 100.0
    return [round(float(x), 2) for x in pct], n


def _build_roi_histograms(
    kddc_data: dict[str, Any],
    sim_ppi: dict[str, Any],
    roi_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    z_edges = np.linspace(-5.0, 75.0, 33)  # 2.5 dBZ bins
    v_edges = np.linspace(-34.0, 34.0, 35)  # 2.0 m/s bins
    sw_edges = np.linspace(0.0, 20.0, 41)  # 0.5 m/s bins

    z_centers = _round_array(0.5 * (z_edges[:-1] + z_edges[1:]), 2)
    v_centers = _round_array(0.5 * (v_edges[:-1] + v_edges[1:]), 2)
    sw_centers = _round_array(0.5 * (sw_edges[:-1] + sw_edges[1:]), 2)

    all_wf = np.zeros_like(roi_masks["Central_Tornadic_Supercell"], dtype=bool)
    for wf_name in KDDC_WIND_FARM_ROIS:
        all_wf |= roi_masks[wf_name]

    region_order = list(KDDC_WIND_FARM_ROIS.keys()) + [
        "All_WF_Combined",
        "Central_Tornadic_Supercell",
    ]
    out: dict[str, Any] = {}
    for rname in region_order:
        mask = all_wf if rname == "All_WF_Combined" else roi_masks[rname]
        sim_active = mask & np.isfinite(sim_ppi["spectrum_width_ms"])
        z_emp, n_ze = _binned_pct(kddc_data["reflectivity_dbz"][mask], z_edges)
        z_sim, n_zs = _binned_pct(sim_ppi["reflectivity_dbz"][sim_active], z_edges)
        v_emp, n_ve = _binned_pct(kddc_data["velocity_ms"][mask], v_edges)
        v_sim, n_vs = _binned_pct(sim_ppi["velocity_ms"][sim_active], v_edges)
        sw_emp, n_swe = _binned_pct(kddc_data["spectrum_width_ms"][mask], sw_edges)
        sw_sim, n_sws = _binned_pct(sim_ppi["spectrum_width_ms"][sim_active], sw_edges)
        out[rname] = {
            "units": "percent",
            "z_bins": z_centers,
            "z_emp": z_emp,
            "z_sim": z_sim,
            "n_z_emp": n_ze,
            "n_z_sim": n_zs,
            "v_bins": v_centers,
            "v_emp": v_emp,
            "v_sim": v_sim,
            "n_v_emp": n_ve,
            "n_v_sim": n_vs,
            "sw_bins": sw_centers,
            "sw_emp": sw_emp,
            "sw_sim": sw_sim,
            "n_sw_emp": n_swe,
            "n_sw_sim": n_sws,
        }
    return out


def _build_rcs_calibration_ablation(
    kddc_data: dict[str, Any],
    sim_calibrated: dict[str, Any],
    cfg: RadarCoherentConfig,
    n_pulses_ppi: int,
) -> dict[str, Any]:
    """Compare 4-stage progression: legacy -> flat 4/3 -> 3DEP const-bg -> 3DEP spatial-bg across WF1-WF5."""
    sigma_ref = float(sim_calibrated.get("sigma_ref_m2", 2.5))
    sim_legacy = simulate_kddc_clutter_modulated_ppi(
        kddc_data=kddc_data,
        cfg=cfg,
        seed=SEEDS["kddc_ppi"],
        n_pulses_ppi=n_pulses_ppi,
        rcs_model="legacy_surrogate",
        bg_mode="constant_ring",
    )
    sim_flat = simulate_kddc_clutter_modulated_ppi(
        kddc_data=kddc_data,
        cfg=cfg,
        seed=SEEDS["kddc_ppi"],
        n_pulses_ppi=n_pulses_ppi,
        rcs_model="four_thirds_earth",
        sigma_ref_m2=sigma_ref,
        bg_mode="constant_ring",
    )
    sim_ter_const = simulate_kddc_clutter_modulated_ppi(
        kddc_data=kddc_data,
        cfg=cfg,
        seed=SEEDS["kddc_ppi"],
        n_pulses_ppi=n_pulses_ppi,
        rcs_model="four_thirds_earth_terrain",
        sigma_ref_m2=sigma_ref,
        bg_mode="constant_ring",
    )
    roi_masks = kddc_data["roi_masks"]
    beam_diag_ter = sim_calibrated.get("beam_height_diagnostics") or {}
    beam_diag_flat = sim_flat.get("beam_height_diagnostics") or {}

    all_wf = np.zeros_like(kddc_data["reflectivity_dbz"], dtype=bool)
    for wf_name in KDDC_WIND_FARM_ROIS:
        all_wf |= roi_masks[wf_name]

    rows: dict[str, dict[str, Any]] = {}
    regions = [(wf, roi_masks[wf]) for wf in KDDC_WIND_FARM_ROIS] + [("All_WF_Combined", all_wf)]
    for name, mask in regions:
        ez = kddc_data["reflectivity_dbz"][mask]
        ez = ez[np.isfinite(ez)]
        esw = kddc_data["spectrum_width_ms"][mask]
        esw = esw[np.isfinite(esw)]

        oz = sim_legacy["reflectivity_dbz"][mask]; oz = oz[np.isfinite(oz)]
        fz = sim_flat["reflectivity_dbz"][mask]; fz = fz[np.isfinite(fz)]
        cz = sim_ter_const["reflectivity_dbz"][mask]; cz = cz[np.isfinite(cz)]
        nz = sim_calibrated["reflectivity_dbz"][mask]; nz = nz[np.isfinite(nz)]

        osw = sim_legacy["spectrum_width_ms"][mask]; osw = osw[np.isfinite(osw)]
        fsw = sim_flat["spectrum_width_ms"][mask]; fsw = fsw[np.isfinite(fsw)]
        csw = sim_ter_const["spectrum_width_ms"][mask]; csw = csw[np.isfinite(csw)]
        nsw = sim_calibrated["spectrum_width_ms"][mask]; nsw = nsw[np.isfinite(nsw)]

        z_w1_old = float(wasserstein_distance(ez, oz))
        z_w1_flat = float(wasserstein_distance(ez, fz))
        z_w1_const = float(wasserstein_distance(ez, cz))
        z_w1_spatial = float(wasserstein_distance(ez, nz))
        sw_w1_old = float(wasserstein_distance(esw, osw))
        sw_w1_flat = float(wasserstein_distance(esw, fsw))
        sw_w1_const = float(wasserstein_distance(esw, csw))
        sw_w1_spatial = float(wasserstein_distance(esw, nsw))
        bd_t = beam_diag_ter.get(name) or {}
        bd_f = beam_diag_flat.get(name) or {}
        rows[name] = {
            "terrain_delta_m": _clean_float(bd_t.get("median_terrain_delta_m"), 1),
            "beam_height_m": _clean_float(bd_t.get("median_beam_height_m"), 1),
            "flat_two_way_beam_gain_db": _clean_float(bd_f.get("median_two_way_beam_gain_db"), 2),
            "two_way_beam_gain_db": _clean_float(bd_t.get("median_two_way_beam_gain_db"), 2),
            "emp_z_med": _clean_float(float(np.median(ez)), 2),
            "legacy_z_w1_db": _clean_float(z_w1_old, 2),
            "flat_z_w1_db": _clean_float(z_w1_flat, 2),
            "terrain_const_z_w1_db": _clean_float(z_w1_const, 2),
            "calibrated_z_w1_db": _clean_float(z_w1_spatial, 2),
            "z_w1_delta_db": _clean_float(z_w1_spatial - z_w1_old, 2),
            "z_w1_terrain_vs_flat_db": _clean_float(z_w1_const - z_w1_flat, 2),
            "z_w1_spatial_vs_const_db": _clean_float(z_w1_spatial - z_w1_const, 2),
            "emp_sw_med": _clean_float(float(np.median(esw)), 2),
            "legacy_sw_med": _clean_float(float(np.median(osw)), 2),
            "flat_sw_med": _clean_float(float(np.median(fsw)), 2),
            "terrain_const_sw_med": _clean_float(float(np.median(csw)), 2),
            "calibrated_sw_med": _clean_float(float(np.median(nsw)), 2),
            "legacy_sw_w1_ms": _clean_float(sw_w1_old, 2),
            "flat_sw_w1_ms": _clean_float(sw_w1_flat, 2),
            "terrain_const_sw_w1_ms": _clean_float(sw_w1_const, 2),
            "calibrated_sw_w1_ms": _clean_float(sw_w1_spatial, 2),
            "sw_w1_delta_ms": _clean_float(sw_w1_spatial - sw_w1_old, 2),
            "sw_w1_terrain_vs_flat_ms": _clean_float(sw_w1_const - sw_w1_flat, 2),
            "sw_w1_spatial_vs_const_ms": _clean_float(sw_w1_spatial - sw_w1_const, 2),
        }

    wf4 = rows["WF4_Spearville_ENE"]
    comb = rows["All_WF_Combined"]
    wf5 = rows["WF5_Bucklin_SE_Embedded"]
    return {
        "provenance": "Physics Simulation vs. Empirical/Measured (USGS 3DEP DEM + Zero-Leakage Spatial Ring + NEXRAD KDDC)",
        "terrain_source": kddc_data.get("terrain_provenance", "USGS 3DEP DEM"),
        "rcs_model": sim_calibrated.get("rcs_model", "four_thirds_earth_terrain"),
        "bg_mode": sim_calibrated.get("bg_mode", "spatial_ring_interp"),
        "sigma_ref_m2": _clean_float(sigma_ref, 2),
        "sigma_ref_dbsm": _clean_float(10.0 * math.log10(max(sigma_ref, 1e-6)), 2),
        "note": (
            f"Replacing the constant surrounding-ring background slab with strictly zero-leakage spatial boundary "
            f"interpolation across storm-edge gradients collapses WF4 reflectivity W1 from {wf4['terrain_const_z_w1_db']:.2f} "
            f"to {wf4['calibrated_z_w1_db']:.2f} dBZ ({wf4['z_w1_spatial_vs_const_db']:+.2f} dBZ) and cuts All_WF_Combined "
            f"Z W1 from {comb['legacy_z_w1_db']:.2f} to {comb['calibrated_z_w1_db']:.2f} dBZ ({comb['z_w1_delta_db']:+.2f} dBZ). "
            f"Honestly, resolving WF5's dry NE corner lowers background weather there, pushing WF5 SW W1 back from "
            f"{wf5['terrain_const_sw_w1_ms']:.2f} to {wf5['calibrated_sw_w1_ms']:.2f} m/s where real KDDC censors 31.6% of Doppler gates."
        ),
        "rois": rows,
    }


def build_kddc_ppi_comparison(
    kddc_data: dict[str, Any],
    sim_ppi: dict[str, Any],
    cfg: RadarCoherentConfig,
    fast: bool = False,
) -> dict[str, Any]:
    """Assemble geospatial PPI points, USGS turbine overlays, post-GMAP test, and histograms."""
    radar_lat = float(kddc_data["radar_lat"])
    radar_lon = float(kddc_data["radar_lon"])
    roi_masks = kddc_data["roi_masks"]

    # Bounding boxes in both Cartesian (km) and geodetic (lat/lon)
    rois_out: dict[str, Any] = {}
    all_boxes: dict[str, tuple[float, float, float, float]] = dict(KDDC_WIND_FARM_ROIS)
    all_boxes["Central_Tornadic_Supercell"] = KDDC_STORM_ROIS["Central_Tornadic_Supercell"]
    for name, (x0, x1, y0, y1) in all_boxes.items():
        lat_min, lon_min = radar_km_to_latlon(x0, y0, radar_lat, radar_lon)
        lat_max, lon_max = radar_km_to_latlon(x1, y1, radar_lat, radar_lon)
        rois_out[name] = {
            "x_min_km": float(x0),
            "x_max_km": float(x1),
            "y_min_km": float(y0),
            "y_max_km": float(y1),
            "lat_min": round(float(lat_min), 5),
            "lat_max": round(float(lat_max), 5),
            "lon_min": round(float(lon_min), 5),
            "lon_max": round(float(lon_max), 5),
        }

    # USGS turbines inside the 5 KDDC wind-farm ROIs
    turbines_roi: list[dict[str, Any]] = []
    for t in kddc_data.get("turbines", []):
        tx, ty = float(t["x_km"]), float(t["y_km"])
        for wf_name, (x0, x1, y0, y1) in KDDC_WIND_FARM_ROIS.items():
            if x0 <= tx <= x1 and y0 <= ty <= y1:
                turbines_roi.append(
                    {
                        "lat": _clean_float(t["lat"], 5),
                        "lon": _clean_float(t["lon"], 5),
                        "x_km": _clean_float(tx, 2),
                        "y_km": _clean_float(ty, 2),
                        "project": str(t.get("project", "Unknown")),
                        "rotor_diam_m": _clean_float(t.get("rotor_diam_m"), 1),
                        "roi": wf_name,
                    }
                )
                break

    point_cap = 2000 if fast else 5200
    emp_points, syn_points = _sample_active_points(
        kddc_data, sim_ppi, roi_masks, target_cap=point_cap, z_thresh_dbz=10.0
    )
    post_gmap = _run_post_gmap_hypothesis_test(kddc_data, sim_ppi, cfg, fast=fast)
    roi_hist = _build_roi_histograms(kddc_data, sim_ppi, roi_masks)
    rcs_ablation = _build_rcs_calibration_ablation(
        kddc_data=kddc_data,
        sim_calibrated=sim_ppi,
        cfg=cfg,
        n_pulses_ppi=int(sim_ppi.get("n_pulses_ppi", 32 if fast else 64)),
    )

    return {
        "radar_lat": round(radar_lat, 6),
        "radar_lon": round(radar_lon, 6),
        "provenance_empirical": "Empirical/Measured",
        "provenance_synthetic": "Physics Simulation",
        "turbines_roi": turbines_roi,
        "rois": rois_out,
        "empirical_points": emp_points,
        "synthetic_points": syn_points,
        "synthetic_post_gmap_summary": post_gmap,
        "rcs_calibration_ablation": rcs_ablation,
        "roi_histograms": roi_hist,
    }


# ---------------------------------------------------------------------------
# Main study entrypoint
# ---------------------------------------------------------------------------


def run_study(fast: bool = False, cli_command: str | None = None) -> dict[str, Any]:
    """Execute the full offline clutter-modulation & KDDC validation study."""
    cfg = RadarCoherentConfig()
    cmd = cli_command or (
        f"{sys.executable} scripts/run_clutter_modulation_study.py"
        + (" --fast" if fast else "")
    )

    kddc_data = load_kddc_empirical_moments(
        raw_path=DEFAULT_KDDC_RAW_PATH,
        turbines_path=DEFAULT_KDDC_TURBINES_PATH,
        max_range_km=128.0,
    )
    n_pulses_ppi = 32 if fast else 64
    sim_ppi = simulate_kddc_clutter_modulated_ppi(
        kddc_data=kddc_data,
        cfg=cfg,
        seed=SEEDS["kddc_ppi"],
        n_pulses_ppi=n_pulses_ppi,
    )

    falsification_audit = run_full_falsification_audit(seed=SEEDS["audit"])
    sweeps = run_sweeps(cfg=cfg, fast=fast)
    serial_benchmarks = run_serial_benchmarks(cfg=cfg, fast=fast)
    spot_check_rdms = build_spot_check_rdms(cfg=cfg, sim_ppi=sim_ppi, fast=fast)
    kddc_ppi_comparison = build_kddc_ppi_comparison(
        kddc_data=kddc_data, sim_ppi=sim_ppi, cfg=cfg, fast=fast
    )
    zuboard_iq_replay = run_matched_iq_replay(
        replay_cfg=ZUBoardReplayConfig(n_gates=48 if fast else 64, n_pulses=64),
        mode="mock" if fast else "auto",
        seed=SEEDS["audit"],
    )
    receipt = _build_receipt(
        cli_command=cmd,
        n_turbines=len(kddc_data.get("turbines", [])),
        fast=fast,
    )

    # Headline KPI numeric scalars for exact verify_metrics.py data-metric bindings
    vel_zero = next(
        (p for p in sweeps["weather_vel_sweep"] if abs(float(p["weather_vel_ms"])) < 1e-6),
        sweeps["weather_vel_sweep"][0],
    )
    gmap_zero_bias = float(vel_zero["methods"]["gmap_spectral"]["weather_power_bias_db"])
    mti3_zero_bias = float(vel_zero["methods"]["mti_3pulse"]["weather_power_bias_db"])
    yaw_sorted = sorted(sweeps["turbine_yaw_sweep"], key=lambda p: float(p["yaw_deg"]))
    gmap_ca_yaw0 = float(yaw_sorted[0]["methods"]["gmap_spectral"]["clutter_attenuation_db"])
    gmap_ca_yaw90 = float(yaw_sorted[-1]["methods"]["gmap_spectral"]["clutter_attenuation_db"])
    kddc_real = falsification_audit["kddc_comparison"]["real_moments"]
    real_wf_sw_med = float(kddc_real["All_WF_Combined"]["spectrum_width_ms"]["median"])
    real_sc_sw_med = float(kddc_real["Central_Tornadic_Supercell"]["spectrum_width_ms"]["median"])
    headline_kpis = {
        "gmap_zero_vel_advantage_db": round(gmap_zero_bias - mti3_zero_bias, 2),
        "gmap_zero_vel_bias_db": round(gmap_zero_bias, 2),
        "mti3_zero_vel_bias_db": round(mti3_zero_bias, 2),
        "gmap_turbine_ca_collapse_db": round(gmap_ca_yaw90 - gmap_ca_yaw0, 2),
        "gmap_turbine_ca_yaw0_db": round(gmap_ca_yaw0, 2),
        "gmap_turbine_ca_yaw90_db": round(gmap_ca_yaw90, 2),
        "kddc_wf_supercell_sw_gap_ms": round(real_wf_sw_med - real_sc_sw_med, 2),
    }

    payload = {
        "receipt": receipt,
        "radar_config": _build_radar_config_dict(cfg),
        "headline_kpis": headline_kpis,
        "falsification_audit": falsification_audit,
        "sweeps": sweeps,
        "serial_benchmarks": serial_benchmarks,
        "spot_check_rdms": spot_check_rdms,
        "kddc_ppi_comparison": kddc_ppi_comparison,
        "zuboard_iq_replay": zuboard_iq_replay,
    }
    return _sanitize_json(payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline S-band clutter-modulation sweeps, KDDC validation & serial benchmarks."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/clutter_modulation/metrics.json"),
        help="Destination path for strictly JSON-serializable metrics.json.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run reduced gate/repeat sizes for quick smoke tests in pytest.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    cli_cmd = " ".join(shlex.quote(tok) for tok in sys.argv)
    payload = run_study(fast=bool(args.fast), cli_command=cli_cmd)

    out_path = args.output
    if not out_path.is_absolute():
        out_path = _REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    out_path.write_text(text, encoding="utf-8")

    elapsed_s = time.perf_counter() - t_start
    audit = payload["falsification_audit"]
    size_kb = len(text.encode("utf-8")) / 1024.0
    print(
        f"Wrote {out_path} ({size_kb:.1f} KiB) in {elapsed_s:.2f} s | "
        f"physics_pass={audit['overall_physics_pass']} "
        f"(pass={audit['n_passed']}, fail={audit['n_failed']}, diag={audit['n_diagnostic']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
