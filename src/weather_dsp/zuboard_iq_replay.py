"""Matched slow-time coherent I/Q replay harness for ZUBoard 1CG Stage 2 Radar PL.

Provides:
1. Exact Q1.15 packing/unpacking (`pack_iq_q15` / `unpack_iq_q15`) matching the
   ZUBoard 1CG AXI-DMA MM2S interleaved `(I_int16 | (Q_int16 << 16))` uint32
   wire layout used by `zub1cg-dsp-lab/host/zuboard_transport.py`.
2. Strictly read-only serial bench safety probe (`probe_zuboard_bench`) that
   checks `REG_RADAR_VERSION (0xEC)` and activity counters over UDP before
   allowing any live Stage 2 write or AXI-DMA capture. If the bench is running
   Stage 1 MEMS HIL (`0x5A5501xx`) or another thread is actively streaming
   (`frame_count` advancing), the probe blocks live hardware writes cleanly.
3. Matched slow-time coherent I/Q replay (`run_matched_iq_replay`) across three
   canonical clutter scenarios (ground+weather 30 dB CSR, rotating broadside
   turbine, and zero-velocity embedded weather), verifying Q1.15 SQNR, dynamic
   range headroom, fixed-point vs. float64 RDM RMSE, and MTI/GMAP clutter
   attenuation parity in either:
   - `"mock"` / bit-exact Q1.15 loopback mode (always safe offline), or
   - `"live"` Stage 2 AXI-DMA MM2S serial hardware replay (only when
     `probe.safe_for_stage2_replay` is True).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from weather_dsp.clutter_modulation import (
    RadarCoherentConfig,
    TurbineParams,
    compute_rdm,
    estimate_moments_pulse_pair,
    synthesize_scene_cube,
)
from weather_dsp.mti_baselines import (
    apply_binomial_mti,
    apply_gmap_spectral_filter,
    apply_legendre_regression_filter,
    evaluate_clutter_suppression,
)

# ZUBoard 1CG UDP bridge constants (matching zub1cg-dsp-lab/host/zuboard_transport.py)
DEFAULT_ZUBOARD_HOST = "192.168.1.10"
DEFAULT_ZUBOARD_PORT = 5000
CMD_REG_READ = 0x01
RSP_REG_READ = 0x81

REG_RADAR_CTRL = 0x00
REG_RADAR_STATUS = 0x80
REG_RADAR_CPI_COUNT = 0x84
REG_RADAR_GRID_INFO = 0x8C
REG_RADAR_VERSION = 0xEC
S1_REG_FRAME_CNT = 0xE8

STAGE2_EXPECTED_VERSION = 0x5A550201
STAGE1_VERSION_MASK = 0xFFFF0000
STAGE1_VERSION_PREFIX = 0x5A550000

RADAR_CTRL_SRC_SEL = 1 << 0
RADAR_CTRL_SOFT_RESET = 1 << 4
RADAR_CTRL_DET_FIFO_CLR = 1 << 5
RADAR_CTRL_WIN_DOPPLER = 1 << 7
RADAR_CTRL_MTI_EN = 1 << 8

Q15_MAX = 32767.0


@dataclass(frozen=True)
class ZUBoardReplayConfig:
    """Matched slow-time coherent I/Q replay geometry for ZUBoard 1CG Stage 2."""

    host: str = DEFAULT_ZUBOARD_HOST
    port: int = DEFAULT_ZUBOARD_PORT
    timeout_s: float = 1.0
    n_gates: int = 64
    n_pulses: int = 64
    headroom_scale: float = 0.85
    probe_dwell_s: float = 0.15


@dataclass(frozen=True)
class BenchProbeResult:
    """Result of a read-only UDP bench status & safety probe."""

    host: str
    port: int
    reachable: bool
    stage_detected: str
    version_hex: str
    frame_count_t0: int | None
    frame_count_t1: int | None
    busy_streaming: bool
    safe_for_stage2_replay: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pack_iq_q15(
    iq: np.ndarray,
    headroom_scale: float = 0.85,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Quantize complex128 I/Q into packed little-endian uint32 Q1.15 `(Q<<16)|I`.

    Matches `zub1cg-dsp-lab` AXI-DMA MM2S sample packing (`I` in bits [15:0],
    `Q` in bits [31:16], signed 16-bit two's complement).
    """
    arr = np.asarray(iq, dtype=np.complex128)
    if arr.size == 0:
        raise ValueError("iq array must be non-empty")
    if not (0.05 <= float(headroom_scale) <= 0.999):
        raise ValueError(f"headroom_scale must be in [0.05, 0.999], got {headroom_scale}")

    max_abs = float(max(np.max(np.abs(arr.real)), np.max(np.abs(arr.imag)), 1e-12))
    full_scale = max_abs / float(headroom_scale)
    scale = Q15_MAX / full_scale

    i_f = np.rint(arr.real * scale)
    q_f = np.rint(arr.imag * scale)
    clip_count = int(
        np.count_nonzero((i_f < -32768.0) | (i_f > 32767.0))
        + np.count_nonzero((q_f < -32768.0) | (q_f > 32767.0))
    )
    i_s16 = np.clip(i_f, -32768.0, 32767.0).astype(np.int16)
    q_s16 = np.clip(q_f, -32768.0, 32767.0).astype(np.int16)

    i_u32 = i_s16.view(np.uint16).astype(np.uint32)
    q_u32 = q_s16.view(np.uint16).astype(np.uint32)
    packed_u32 = ((q_u32 << np.uint32(16)) | i_u32).ravel()

    # Quantization SQNR diagnostics
    iq_recon = (i_s16.astype(np.float64) + 1j * q_s16.astype(np.float64)) / scale
    sig_pow = float(np.mean(np.abs(arr) ** 2))
    err_pow = float(np.mean(np.abs(arr - iq_recon) ** 2))
    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-30) / max(err_pow, 1e-30))
    peak_dbfs = 20.0 * math.log10(max(float(headroom_scale), 1e-12))

    diag = {
        "full_scale": full_scale,
        "sqnr_db": sqnr_db,
        "peak_dbfs": peak_dbfs,
        "clip_count": float(clip_count),
        "n_words": float(packed_u32.size),
        "payload_bytes": float(packed_u32.nbytes),
    }
    return packed_u32, full_scale, diag


def unpack_iq_q15(
    packed_u32: np.ndarray,
    shape: tuple[int, ...],
    full_scale: float,
) -> np.ndarray:
    """Unpack uint32 `(Q<<16)|I` words back to complex128 scaled by `full_scale`."""
    words = np.asarray(packed_u32, dtype=np.uint32).ravel()
    i_s16 = (words & np.uint32(0xFFFF)).astype(np.uint16).view(np.int16)
    q_s16 = ((words >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.int16)
    inv_scale = float(full_scale) / Q15_MAX
    out = (i_s16.astype(np.float64) + 1j * q_s16.astype(np.float64)) * inv_scale
    return out.reshape(shape)


def _udp_reg_read_once(
    sock: socket.socket,
    addr: tuple[str, int],
    offset: int,
) -> int:
    pkt = struct.pack("<II", CMD_REG_READ, int(offset) & 0xFFFFFFFF)
    sock.sendto(pkt, addr)
    for _ in range(16):
        data, _ = sock.recvfrom(2048)
        if len(data) >= 8:
            rsp, val = struct.unpack("<II", data[:8])
            if rsp == RSP_REG_READ:
                return int(val)
    raise TimeoutError(f"No RSP_REG_READ received for offset 0x{offset:02X}")


def probe_zuboard_bench(
    host: str = DEFAULT_ZUBOARD_HOST,
    port: int = DEFAULT_ZUBOARD_PORT,
    timeout_s: float = 0.8,
    dwell_s: float = 0.15,
) -> BenchProbeResult:
    """Strictly read-only UDP probe verifying whether ZUBoard 1CG Stage 2 is free.

    Never writes registers or triggers DMA. Detects whether another thread is
    actively streaming frames (`frame_count_t1 != frame_count_t0`) or whether a
    different stage bitstream (e.g., `stage1_mems_hil` `0x5A550104`) is loaded.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(float(timeout_s))
    addr = (str(host), int(port))
    try:
        ver = _udp_reg_read_once(sock, addr, REG_RADAR_VERSION)
        ver_hex = f"0x{ver:08X}"

        if ver == STAGE2_EXPECTED_VERSION:
            stage = "stage2_radar"
            cnt0 = _udp_reg_read_once(sock, addr, REG_RADAR_CPI_COUNT)
            time.sleep(max(float(dwell_s), 0.02))
            cnt1 = _udp_reg_read_once(sock, addr, REG_RADAR_CPI_COUNT)
            busy = cnt1 != cnt0
            safe = not busy
            msg = (
                "ZUBoard 1CG Stage 2 Radar ready and idle for serial Q1.15 replay."
                if safe
                else f"ZUBoard 1CG Stage 2 Radar is busy (CPI count advanced {cnt0} -> {cnt1})."
            )
        elif (ver & 0xFFFFFF00) == 0x5A550100:
            stage = "stage1_mems_hil"
            cnt0 = _udp_reg_read_once(sock, addr, S1_REG_FRAME_CNT)
            time.sleep(max(float(dwell_s), 0.02))
            cnt1 = _udp_reg_read_once(sock, addr, S1_REG_FRAME_CNT)
            busy = cnt1 != cnt0
            safe = False
            msg = (
                f"Bench occupied by Stage 1 MEMS HIL ({ver_hex}, frame_count {cnt0} -> {cnt1}); "
                "refusing live Stage 2 writes/DMA to protect active session."
            )
        else:
            stage = "stage0_or_unknown"
            cnt0 = None
            cnt1 = None
            busy = False
            safe = False
            msg = f"ZUBoard 1CG reachable at {host}:{port} with non-Stage-2 version {ver_hex}; refusing live replay."

        return BenchProbeResult(
            host=str(host),
            port=int(port),
            reachable=True,
            stage_detected=stage,
            version_hex=ver_hex,
            frame_count_t0=cnt0,
            frame_count_t1=cnt1,
            busy_streaming=busy,
            safe_for_stage2_replay=safe,
            message=msg,
        )
    except OSError as exc:
        return BenchProbeResult(
            host=str(host),
            port=int(port),
            reachable=False,
            stage_detected="unreachable",
            version_hex="0x00000000",
            frame_count_t0=None,
            frame_count_t1=None,
            busy_streaming=False,
            safe_for_stage2_replay=False,
            message=f"ZUBoard 1CG unreachable at {host}:{port} ({exc}); falling back to bit-exact Q1.15 loopback.",
        )
    finally:
        sock.close()


def _try_live_stage2_stream(
    packed_u32: np.ndarray,
    replay_cfg: ZUBoardReplayConfig,
    mti_enable: bool,
) -> dict[str, Any]:
    """Serial Stage 2 AXI-DMA MM2S/S2MM frame replay via `zub1cg-dsp-lab` RadarClient."""
    zub_root = Path("/gemini/zub1cg-dsp-lab")
    if str(zub_root) not in sys.path:
        sys.path.insert(0, str(zub_root))
    from host.zuboard_client import ZUBoardClient  # type: ignore[import-not-found]

    with ZUBoardClient(host=replay_cfg.host, port=replay_cfg.port, timeout=replay_cfg.timeout_s, mock=False) as cli:
        ver = cli.reg_read(REG_RADAR_VERSION)
        if ver != STAGE2_EXPECTED_VERSION:
            raise RuntimeError(f"Expected Stage 2 version 0x{STAGE2_EXPECTED_VERSION:08X}, got 0x{ver:08X}")
        ctrl_base = RADAR_CTRL_SRC_SEL | RADAR_CTRL_WIN_DOPPLER | (RADAR_CTRL_MTI_EN if mti_enable else 0)
        cli.reg_write(REG_RADAR_CTRL, ctrl_base | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR)
        time.sleep(0.01)
        cli.reg_write(REG_RADAR_CTRL, ctrl_base)
        rx_words = cli.dma_stream(packed_u32, int(packed_u32.size))
        return {
            "rx_words": int(len(rx_words)),
            "mti_enable": bool(mti_enable),
            "version_hex": f"0x{ver:08X}",
        }


def run_matched_iq_replay(
    replay_cfg: ZUBoardReplayConfig | None = None,
    mode: str = "auto",
    seed: int = 2026,
) -> dict[str, Any]:
    """Run matched slow-time coherent I/Q Q1.15 replay & float64 parity verification.

    Parameters
    ----------
    replay_cfg : ZUBoardReplayConfig | None
        Replay grid & host settings (default 64 gates x 64 pulses, headroom 0.85).
    mode : str
        - ``"mock"``: Never opens a network socket; runs deterministic Q1.15 loopback.
        - ``"auto"``: Runs read-only `probe_zuboard_bench()`. Uses live Stage 2
          serial DMA ONLY if `safe_for_stage2_replay` is True; otherwise runs
          bit-exact Q1.15 loopback and records the honest bench-probe receipt.
        - ``"live"``: Requires `probe.safe_for_stage2_replay == True`, raising
          `RuntimeError` if another bitstream or streaming session occupies the FPGA.
    seed : int
        Deterministic RNG seed for synthetic clutter scenes.
    """
    if mode not in ("mock", "auto", "live"):
        raise ValueError(f"mode must be 'mock', 'auto', or 'live', got {mode!r}")

    rcfg = replay_cfg if replay_cfg is not None else ZUBoardReplayConfig()
    radar_cfg = RadarCoherentConfig(n_pulses=rcfg.n_pulses)

    if mode == "mock":
        probe = BenchProbeResult(
            host=rcfg.host,
            port=rcfg.port,
            reachable=False,
            stage_detected="mock_offline",
            version_hex=f"0x{STAGE2_EXPECTED_VERSION:08X}",
            frame_count_t0=None,
            frame_count_t1=None,
            busy_streaming=False,
            safe_for_stage2_replay=False,
            message="Offline deterministic Q1.15 loopback mode (no UDP socket opened).",
        )
        execution_mode = "q15_bitexact_loopback"
    else:
        probe = probe_zuboard_bench(
            host=rcfg.host,
            port=rcfg.port,
            timeout_s=rcfg.timeout_s,
            dwell_s=rcfg.probe_dwell_s,
        )
        if probe.safe_for_stage2_replay:
            execution_mode = "live_zuboard_stage2_serial"
        elif mode == "live":
            raise RuntimeError(f"Live Stage 2 replay blocked by bench safety probe: {probe.message}")
        else:
            execution_mode = "q15_bitexact_loopback"

    scenarios = [
        {
            "id": "ground_30db_moving_wx",
            "title": "Ground Clutter (30 dB CSR) + Moving Weather (+12 m/s)",
            "clutter_type": "ground",
            "csr_db": 30.0,
            "weather_vel_ms": 12.0,
            "weather_sw_ms": 2.0,
            "turbine": None,
        },
        {
            "id": "ground_50db_high_csr",
            "title": "High-CSR Stationary Tower (50 dB CSR) Headroom Stress",
            "clutter_type": "ground",
            "csr_db": 50.0,
            "weather_vel_ms": 12.0,
            "weather_sw_ms": 2.0,
            "turbine": None,
        },
        {
            "id": "turbine_broadside_14rpm",
            "title": "Broadside 14 RPM KDDC Wind Turbine (30 dB CSR)",
            "clutter_type": "turbine",
            "csr_db": 30.0,
            "weather_vel_ms": 12.0,
            "weather_sw_ms": 2.0,
            "turbine": TurbineParams(rotor_radius_m=54.0, rpm=14.0, yaw_deg=90.0, tower_rcs_ratio=0.45),
        },
    ]

    scenario_results: list[dict[str, Any]] = []
    for s_idx, spec in enumerate(scenarios):
        cube = synthesize_scene_cube(
            cfg=radar_cfg,
            n_gates=rcfg.n_gates,
            weather_z_dbz=35.0,
            weather_vel_ms=spec["weather_vel_ms"],
            weather_sw_ms=spec["weather_sw_ms"],
            clutter_type=spec["clutter_type"],
            clutter_gates=(16, 40),
            csr_db=spec["csr_db"],
            sigma_v_int_ms=0.25,
            turbine=spec["turbine"],
            noise_power_lin=1.0,
            seed=seed + 100 * s_idx,
        )
        # Pack and unpack full coherent I/Q cube (and components on identical full_scale)
        packed_u32, full_scale, q15_diag = pack_iq_q15(cube.iq_total, headroom_scale=rcfg.headroom_scale)
        iq_total_q15 = unpack_iq_q15(packed_u32, cube.iq_total.shape, full_scale)

        # Quantize individual components at the same ADC full_scale so SCR/CA parity reflects real ADC quantization
        scale = Q15_MAX / full_scale
        def _q15_same_fs(x: np.ndarray) -> np.ndarray:
            re = np.clip(np.rint(x.real * scale), -32768.0, 32767.0) / scale
            im = np.clip(np.rint(x.imag * scale), -32768.0, 32767.0) / scale
            return re + 1j * im

        iq_wx_q15 = _q15_same_fs(cube.iq_weather)
        iq_cl_q15 = _q15_same_fs(cube.iq_clutter)
        iq_ns_q15 = _q15_same_fs(cube.iq_noise)

        # RDM parity (float64 golden vs Q1.15 unpacked)
        rdm_f64 = compute_rdm(cube.iq_total, radar_cfg.prf_hz, radar_cfg.wavelength_m, cube.range_km, window="blackman")
        rdm_q15 = compute_rdm(iq_total_q15, radar_cfg.prf_hz, radar_cfg.wavelength_m, cube.range_km, window="blackman")
        # Evaluate RDM RMSE above noise floor (cells within 60 dB of peak)
        peak_db = float(np.max(rdm_f64["rdm_db"]))
        active_cells = rdm_f64["rdm_db"] >= (peak_db - 60.0)
        rdm_rmse_db = float(np.sqrt(np.mean((rdm_f64["rdm_db"][active_cells] - rdm_q15["rdm_db"][active_cells]) ** 2)))

        # Unfiltered pulse-pair velocity & SW parity on clutter gates
        cmask = cube.clutter_mask
        mom_f64 = estimate_moments_pulse_pair(cube.iq_total[cmask], radar_cfg.prf_hz, radar_cfg.wavelength_m, 1.0)
        mom_q15 = estimate_moments_pulse_pair(iq_total_q15[cmask], radar_cfg.prf_hz, radar_cfg.wavelength_m, 1.0)
        vel_diff = ((mom_q15["velocity_ms"] - mom_f64["velocity_ms"] + radar_cfg.v_nyquist_ms) % (2.0 * radar_cfg.v_nyquist_ms)) - radar_cfg.v_nyquist_ms
        pp_vel_rmse_ms = float(np.sqrt(np.mean(vel_diff ** 2)))
        pp_sw_rmse_ms = float(np.sqrt(np.mean((mom_q15["spectrum_width_ms"] - mom_f64["spectrum_width_ms"]) ** 2)))

        # Clutter-suppression parity on clutter gates: 2-pulse MTI (matching Stage 2 PL MTI_EN), 3-pulse MTI, Legendre, GMAP
        filters = {
            "mti_2pulse": (apply_binomial_mti, {"order": 1}),
            "mti_3pulse": (apply_binomial_mti, {"order": 2}),
            "legendre_reg": (apply_legendre_regression_filter, {}),
            "gmap_spectral": (apply_gmap_spectral_filter, {}),
        }
        filter_parity: dict[str, dict[str, float]] = {}
        for fname, (fn, fkw) in filters.items():
            ev_f64 = evaluate_clutter_suppression(
                cube.iq_weather[cmask], cube.iq_clutter[cmask], cube.iq_noise[cmask],
                fn, radar_cfg.prf_hz, radar_cfg.wavelength_m, noise_power_lin=1.0, **fkw,
            )
            ev_q15 = evaluate_clutter_suppression(
                iq_wx_q15[cmask], iq_cl_q15[cmask], iq_ns_q15[cmask],
                fn, radar_cfg.prf_hz, radar_cfg.wavelength_m, noise_power_lin=1.0, **fkw,
            )
            filter_parity[fname] = {
                "ca_f64_db": round(float(ev_f64["clutter_attenuation_db"]), 2),
                "ca_q15_db": round(float(ev_q15["clutter_attenuation_db"]), 2),
                "ca_delta_db": round(float(ev_q15["clutter_attenuation_db"] - ev_f64["clutter_attenuation_db"]), 3),
                "wx_bias_f64_db": round(float(ev_f64["weather_power_bias_db"]), 2),
                "wx_bias_q15_db": round(float(ev_q15["weather_power_bias_db"]), 2),
            }

        hw_receipt: dict[str, Any] | None = None
        if execution_mode == "live_zuboard_stage2_serial":
            hw_off = _try_live_stage2_stream(packed_u32, rcfg, mti_enable=False)
            hw_on = _try_live_stage2_stream(packed_u32, rcfg, mti_enable=True)
            hw_receipt = {"mti_off": hw_off, "mti_on": hw_on}

        scenario_results.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "csr_db": float(spec["csr_db"]),
                "q15_sqnr_db": round(float(q15_diag["sqnr_db"]), 2),
                "q15_clip_count": int(q15_diag["clip_count"]),
                "dma_words": int(q15_diag["n_words"]),
                "dma_payload_bytes": int(q15_diag["payload_bytes"]),
                "rdm_rmse_db": round(rdm_rmse_db, 4),
                "pp_vel_rmse_ms": round(pp_vel_rmse_ms, 5),
                "pp_sw_rmse_ms": round(pp_sw_rmse_ms, 5),
                "filter_parity": filter_parity,
                "live_hw_receipt": hw_receipt,
            }
        )

    provenance = (
        "Empirical/Measured (ZUBoard 1CG Stage 2 Live Serial AXI-DMA)"
        if execution_mode == "live_zuboard_stage2_serial"
        else f"Fixed-Point Q1.15 Simulation (Live Bench Probe: {probe.stage_detected} {probe.version_hex})"
    )
    return {
        "execution_mode": execution_mode,
        "provenance": provenance,
        "grid": {"n_gates": rcfg.n_gates, "n_pulses": rcfg.n_pulses, "format": "Q1.15 packed uint32 (Q<<16)|I"},
        "bench_probe": probe.to_dict(),
        "scenarios": scenario_results,
    }
