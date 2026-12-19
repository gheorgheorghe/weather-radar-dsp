#!/usr/bin/env python3
"""Serial CLI runner for ZUBoard 1CG Stage 2 matched slow-time coherent I/Q replay.

Safety invariant:
- Always runs strictly serially (never in parallel workers).
- Before any live write or AXI-DMA transfer, executes a read-only UDP probe
  (`probe_zuboard_bench`) checking both bitstream stage (`0x5A550201` Stage 2
  Radar) and streaming activity (`frame_count`). If Stage 1 MEMS HIL or another
  active session occupies the FPGA, refuses hardware writes and falls back to
  bit-exact Q1.15 loopback (`--mode auto`) or exits cleanly (`--mode live`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from weather_dsp.zuboard_iq_replay import (  # noqa: E402
    DEFAULT_ZUBOARD_HOST,
    DEFAULT_ZUBOARD_PORT,
    ZUBoardReplayConfig,
    run_matched_iq_replay,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run matched slow-time coherent I/Q Q1.15 replay on ZUBoard 1CG (or bit-exact loopback)."
    )
    parser.add_argument("--mode", choices=("auto", "mock", "live"), default="auto")
    parser.add_argument("--host", default=DEFAULT_ZUBOARD_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_ZUBOARD_PORT)
    parser.add_argument("--n-gates", type=int, default=64)
    parser.add_argument("--n-pulses", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/clutter_modulation/zuboard_iq_replay.json"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = ZUBoardReplayConfig(
        host=args.host,
        port=args.port,
        n_gates=args.n_gates,
        n_pulses=args.n_pulses,
    )
    res = run_matched_iq_replay(replay_cfg=cfg, mode=args.mode, seed=args.seed)
    out_path = args.output if args.output.is_absolute() else (_REPO_ROOT / args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    probe = res["bench_probe"]
    print(f"Mode: {res['execution_mode']} | Bench: {probe['stage_detected']} ({probe['version_hex']}) | safe_stage2={probe['safe_for_stage2_replay']}")
    print(f"Probe note: {probe['message']}")
    for sc in res["scenarios"]:
        m2 = sc["filter_parity"]["mti_2pulse"]
        gm = sc["filter_parity"]["gmap_spectral"]
        print(
            f"  {sc['id']:25s}: SQNR={sc['q15_sqnr_db']:5.2f} dB, clips={sc['q15_clip_count']}, "
            f"RDM_RMSE={sc['rdm_rmse_db']:.4f} dB | MTI2 CA f64={m2['ca_f64_db']:.1f} q15={m2['ca_q15_db']:.1f} | "
            f"GMAP CA f64={gm['ca_f64_db']:.1f} q15={gm['ca_q15_db']:.1f}"
        )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
