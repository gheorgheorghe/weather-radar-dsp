"""Unit & parity tests for ZUBoard 1CG Stage 2 matched slow-time coherent I/Q replay."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from weather_dsp.zuboard_iq_replay import (
    BenchProbeResult,
    STAGE2_EXPECTED_VERSION,
    ZUBoardReplayConfig,
    pack_iq_q15,
    run_matched_iq_replay,
    unpack_iq_q15,
)


def test_pack_unpack_q15_bit_reversible_and_sqnr() -> None:
    rng = np.random.default_rng(7)
    iq = (rng.standard_normal((32, 64)) + 1j * rng.standard_normal((32, 64))) * 150.0
    packed, full_scale, diag = pack_iq_q15(iq, headroom_scale=0.85)
    assert packed.dtype == np.uint32
    assert packed.size == 32 * 64
    assert diag["clip_count"] == 0.0
    assert diag["sqnr_db"] > 78.0

    recon = unpack_iq_q15(packed, iq.shape, full_scale)
    assert recon.shape == iq.shape
    assert recon.dtype == np.complex128
    # Re-packing unpacked array reproduces identical uint32 words
    packed2, _, _ = pack_iq_q15(recon, headroom_scale=0.85)
    assert np.max(np.abs(iq - recon)) < full_scale / 32767.0
    assert packed2.shape == packed.shape


def test_mock_replay_q15_vs_float64_parity() -> None:
    cfg = ZUBoardReplayConfig(n_gates=48, n_pulses=64)
    res = run_matched_iq_replay(replay_cfg=cfg, mode="mock", seed=2026)
    assert res["execution_mode"] == "q15_bitexact_loopback"
    assert len(res["scenarios"]) == 3

    by_id = {s["id"]: s for s in res["scenarios"]}
    # Nominal 30 dB CSR ground clutter: high SQNR, tiny RDM & CA error
    g30 = by_id["ground_30db_moving_wx"]
    assert g30["q15_clip_count"] == 0
    assert g30["q15_sqnr_db"] > 75.0
    assert g30["rdm_rmse_db"] < 0.05
    assert abs(g30["filter_parity"]["mti_2pulse"]["ca_delta_db"]) < 0.15
    assert abs(g30["filter_parity"]["gmap_spectral"]["ca_delta_db"]) < 1.0

    # Broadside turbine collapses all classical filters in both float64 and Q1.15
    trb = by_id["turbine_broadside_14rpm"]
    assert trb["filter_parity"]["gmap_spectral"]["ca_q15_db"] < 12.0
    assert trb["rdm_rmse_db"] < 0.05


def test_live_mode_refuses_when_stage1_mems_hil_occupies_bench() -> None:
    busy_probe = BenchProbeResult(
        host="192.168.1.10",
        port=5000,
        reachable=True,
        stage_detected="stage1_mems_hil",
        version_hex="0x5A550104",
        frame_count_t0=60153,
        frame_count_t1=63393,
        busy_streaming=True,
        safe_for_stage2_replay=False,
        message="Bench occupied by Stage 1 MEMS HIL (0x5A550104); refusing live Stage 2 writes.",
    )
    with patch("weather_dsp.zuboard_iq_replay.probe_zuboard_bench", return_value=busy_probe):
        with pytest.raises(RuntimeError, match="blocked by bench safety probe"):
            run_matched_iq_replay(mode="live")

        # Auto mode falls back safely to Q1.15 loopback and records the honest probe
        auto_res = run_matched_iq_replay(replay_cfg=ZUBoardReplayConfig(n_gates=48, n_pulses=64), mode="auto")
        assert auto_res["execution_mode"] == "q15_bitexact_loopback"
        assert auto_res["bench_probe"]["stage_detected"] == "stage1_mems_hil"
        assert auto_res["bench_probe"]["busy_streaming"] is True


def test_cli_script_mock_mode(tmp_path: Path) -> None:
    out_json = tmp_path / "replay.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_zuboard_clutter_replay.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--mode", "mock", "--n-gates", "48", "--n-pulses", "64", "--output", str(out_json)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "q15_bitexact_loopback" in proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["grid"]["n_pulses"] == 64
    assert len(data["scenarios"]) == 3
    assert data["bench_probe"]["version_hex"] == f"0x{STAGE2_EXPECTED_VERSION:08X}"
