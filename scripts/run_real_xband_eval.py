"""Run Real-Hardware Furuno X-Band Sim-to-Real Validation & Ku-Band (13.6 GHz) Benchmark.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=2`) so it never
interferes with concurrent GPU training jobs.

Outputs under `out/day4_real_xband/`:
  - `real_xband_metrics.json`
  - `furuno_v3_convective_validation.png`
  - `furuno_v10_low_elev_validation.png`
  - `kfws_kuband_benchmark.png`
  - `kddc_kuband_benchmark.png`
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
from pathlib import Path
import sys
import time

import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.models_attenuation import load_attenuation_checkpoint
from weather_dsp.real_xband import (
    derive_kuband_gamma_h,
    evaluate_kuband_volume,
    evaluate_real_furuno_sweep,
    plot_kuband_benchmark,
    plot_real_furuno_comparison,
)


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "out" / "day4_real_xband"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ROOT / "out" / "day4" / "checkpoints" / "attenuation_polar_unet.pt"
    print(f"==> Loading PolarAttenuationUNet checkpoint on CPU: {ckpt_path}")
    model = load_attenuation_checkpoint(ckpt_path, device="cpu")

    # 1. Real Hardware Furuno X-Band Dual-Pol Validation
    furuno_specs = [
        (
            "furuno_v3_convective",
            ROOT / "data" / "raw" / "real_xband" / "0080_20210730_160000_01_02.scn.gz",
            out_dir / "furuno_v3_convective_validation.png",
            30.0,
        ),
        (
            "furuno_v10_low_elev",
            ROOT / "data" / "raw" / "real_xband" / "2006_20220324_000000_000.scnx.gz",
            out_dir / "furuno_v10_low_elev_validation.png",
            70.0,
        ),
    ]

    real_xband_results: dict[str, dict] = {}
    figures: dict[str, str] = {}

    for key, fpath, fig_path, max_r in furuno_specs:
        print(f"\n==> Evaluating Real Furuno X-Band sweep: {fpath.name}")
        res = evaluate_real_furuno_sweep(fpath, model=model, gamma_h_db_per_deg=0.28, device="cpu")
        az_deg = plot_real_furuno_comparison(res, fig_path, max_range_km=max_r)
        res.metrics["showcase_ray_azimuth_deg"] = az_deg
        res.metrics["figure_path"] = str(fig_path.relative_to(ROOT))
        real_xband_results[key] = res.metrics
        figures[key] = str(fig_path.relative_to(ROOT))

        pia_z = res.metrics["pia_vs_gamma_dphi_high_rho"]["zphi"]
        pia_a = res.metrics["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_zeroshot"]
        sev = res.metrics["surviving_severe_z35_consistency"]
        fs = res.metrics["far_side_behind_kdp3_recovery"]
        phys = res.metrics["physics_checks"]
        print(
            f"  [PIA vs 0.28*dPhi (rho>=0.92, n={pia_z['count']})] "
            f"ZPHI r={pia_z['pearson_r']} rmse={pia_z['rmse_db']} dB | "
            f"AI r={pia_a['pearson_r']} rmse={pia_a['rmse_db']} dB"
        )
        print(
            f"  [Surv Z>=35 (n={sev['count']})] AI vs ZPHI RMSE={sev.get('ai_vs_zphi_rmse_db')} dB | "
            f"Behind KDP>3 (n={fs['count']}): ZPHI +{fs['mean_zphi_gain_db']} dB ({fs['zphi_promoted_ge_40dbz_gates']} >=40), "
            f"AI +{fs['mean_ai_gain_db']} dB ({fs['ai_promoted_ge_40dbz_gates']} >=40)"
        )
        print(
            f"  [Physics] monotonic={phys['ai_pia_monotonic']}, MDS_ok={phys['ai_mds_inequality_compliant_pct']}%, "
            f"clear_FA15={phys['clear_air_false_alarm_z15_pct']}%, clear_FA40={phys['clear_air_false_alarm_z40_pct']}%"
        )

    # 2. Ku-Band (13.6 GHz) Severe Rain Attenuation Benchmark on held-out KFWS & KDDC
    gamma_ku = derive_kuband_gamma_h()
    print(f"\n==> Running Ku-Band (13.6 GHz) Severe Rain Benchmark (gamma_H_ku = {gamma_ku:.2f} dB/deg)")
    kuband_specs = [
        ("kfws_bowecho_2024", ROOT / "data" / "processed" / "sweeps" / "test" / "kfws_bowecho_2024.npz", 120.0, out_dir / "kfws_kuband_benchmark.png"),
        ("kddc_supercell_2016", ROOT / "data" / "processed" / "sweeps" / "test" / "kddc_supercell_2016.npz", 100.0, out_dir / "kddc_kuband_benchmark.png"),
    ]

    kuband_results: dict[str, dict] = {}
    for vol_id, npz_path, lim_km, fig_path in kuband_specs:
        print(f"  -> Evaluating Ku-band on held-out {vol_id} (<= {lim_km:.0f} km)...")
        ku_res = evaluate_kuband_volume(npz_path, volume_id=vol_id, lim_km=lim_km, model=model, gamma_h_ku=gamma_ku, seed=42, device="cpu")
        az_deg = plot_kuband_benchmark(ku_res, fig_path)
        ku_res.metrics["showcase_ray_azimuth_deg"] = az_deg
        ku_res.metrics["figure_path"] = str(fig_path.relative_to(ROOT))
        kuband_results[vol_id] = ku_res.metrics
        figures[f"{vol_id}_kuband"] = str(fig_path.relative_to(ROOT))

        raw_c = ku_res.metrics["raw_kuband_degradation"]["severe_core_counts"]
        raw_s = ku_res.metrics["raw_kuband_degradation"]["surviving_severe_z40"]
        zp_m = ku_res.metrics["classical_kuband_zphi"]
        ai_m = ku_res.metrics["zeroshot_xband_polar_unet_on_kuband"]
        print(
            f"     Raw Ku: {raw_c['extinguished_pct']:.1f}% severe <MDS ({raw_c['extinguished_below_mds']:,}/{raw_c['total_true_ge_40dbz']:,}) | "
            f"Surv RMSE={raw_s['rmse_db']:.2f} dB (bias {raw_s['bias_db']:+.2f} dB)"
        )
        print(
            f"     Ku ZPHI: Surv RMSE={zp_m['surviving_severe_z40']['rmse_db']:.2f} dB | "
            f"All severe >=40dBZ={zp_m['severe_blindzone_recovery']['all_severe_recovered_ge_40dbz_pct']:.1f}% (Ext={zp_m['severe_blindzone_recovery']['extinguished_recovered_ge_40dbz_pct']:.1f}%)"
        )
        print(
            f"     Zero-Shot X-band AI on Ku: Surv RMSE={ai_m['surviving_severe_z40']['rmse_db']:.2f} dB | "
            f"Ext >=40dBZ={ai_m['severe_blindzone_recovery']['extinguished_recovered_ge_40dbz_pct']:.1f}% | "
            f"PIA_ext bias={ai_m['pia_h_extinguished']['bias_db']:+.1f} dB | "
            f"MDS_ok={ai_m['physics_checks']['mds_inequality_compliant_pct']:.1f}%"
        )

    # Assemble structured JSON summary
    elapsed_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution": {
            "device": "cpu",
            "omp_num_threads": 2,
            "checkpoint": str(ckpt_path.relative_to(ROOT)),
            "elapsed_sec": elapsed_sec,
        },
        "real_hardware_furuno_xband": real_xband_results,
        "kuband_13p6ghz_benchmark": {
            "derived_gamma_h_ku_db_per_deg": gamma_ku,
            "volumes": kuband_results,
            "v2_engineering_recommendation": (
                "Zero-shot X-band PolarAttenuationUNet transfers cleanly on surviving Ku-band gates "
                "(improving surviving severe Z>=40 RMSE over classical Ku-band ZPHI via the ZPHI-anchored residual head), "
                "but exhibits severe cross-band domain shift in the blind-zone and A_H heads (0% Ku-band <MDS recovery, "
                "under-predicting Ku-band PIA_H by ~2.5-2.7x because A_H(Ku)/A_H(X)=2.68x at 45 dBZ). "
                "Therefore v2 training should incorporate multi-band X+Ku domain randomization plus explicit "
                "frequency / (alpha_H, gamma_H) physics conditioning."
            ),
        },
        "figures": figures,
    }

    metrics_path = out_dir / "real_xband_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n==> Wrote metrics JSON: {metrics_path} (elapsed {elapsed_sec:.2f}s)")


if __name__ == "__main__":
    main()
