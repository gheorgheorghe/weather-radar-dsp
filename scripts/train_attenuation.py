"""Train & evaluate Day 4 Physics-Constrained PolarAttenuationUNet on RTX 5070.

Trains strictly on `data/processed/patches/attenuation_train.npz`, selects checkpoint
strictly on `attenuation_val.npz` (`KLSX`, `KLBB`), and evaluates zero-shot on held-out
`KFWS` & `KDDC` full `(720, 512)` sweeps against classical Testud (2000) ZPHI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cmweather  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.dataset import (
    AttenuationSimConfig,
    build_attenuation_sweep_sample,
    get_catalog_by_split,
    load_standardized_sweep,
    score_attenuation_predictions,
)
from weather_dsp.models_attenuation import (
    AttenuationTrainConfig,
    benchmark_attenuation_latency,
    evaluate_attenuation_sweep_physics,
    load_attenuation_checkpoint,
    predict_attenuation_sweep,
    train_attenuation_model,
)

BG = "#0d1117"
PANEL_BG = "#11161f"
FG = "#e6edf3"
MUTED = "#8b949e"
RING = "#30363d"


def _style_ppi(ax: plt.Axes, lim_km: float, title: str, edge: str = RING) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_xlim(-lim_km, lim_km)
    ax.set_ylim(-lim_km, lim_km)
    ax.set_aspect("equal")
    ax.set_title(title, color=FG, fontsize=9.5, fontweight="bold", pad=6)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_edgecolor(edge)
        sp.set_linewidth(1.1)
    theta = np.linspace(0, 2 * np.pi, 240)
    for r in (40.0, 80.0, 120.0):
        if r <= lim_km * 1.05:
            ax.plot(r * np.cos(theta), r * np.sin(theta), color=RING, lw=0.6, ls="--", alpha=0.7)
    ax.plot(0, 0, marker="+", color="#ffffff", ms=5, mew=1.0)


def plot_attenuation_showdown(
    sweep,
    sample,
    ai_preds: dict[str, np.ndarray],
    zphi_metrics: dict,
    ai_metrics: dict,
    lim_km: float,
    out_path: Path,
) -> None:
    """4-panel PPI comparison: Raw X-band -> Classical ZPHI -> PolarAttenuationUNet -> S-Band Truth."""
    valid = sample.inputs[6] > 0.5
    z_obs = np.ma.masked_where(~valid, sample.inputs[0] * 80.0 - 20.0)
    z_zphi = np.ma.masked_where(~np.isfinite(sample.zphi_prior_z_dbz), sample.zphi_prior_z_dbz)
    z_ai_raw = ai_preds["z_pred_dbz"]
    z_ai = np.ma.masked_where((~valid) & (ai_preds["echo_prob"] < 0.35) & (z_ai_raw < 5.0), z_ai_raw)
    z_true = np.ma.masked_where(~sample.true_valid_mask, sample.targets[0])

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 12.6), facecolor=BG)
    fig.suptitle(
        f"Day 4 Zero-Shot X-Band Attenuation Recovery — Held-Out {sweep.site} ({sweep.timestamp[:16]}Z)\n"
        f"Classical ZPHI vs. Physics-Constrained PolarAttenuationUNet Across Surviving & Extinguished <MDS Blind Zones",
        color=FG,
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    zphi_ext_rec = zphi_metrics["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
    zphi_all_rec = zphi_metrics["severe_blindzone_recovery"]["all_severe_recovered_ge_40dbz_pct"]
    zphi_surv_rmse = zphi_metrics["surviving_severe_z40"]["rmse_db"]

    ai_ext_rec = ai_metrics["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
    ai_all_rec = ai_metrics["severe_blindzone_recovery"]["all_severe_recovered_ge_40dbz_pct"]
    ai_ext_w5 = ai_metrics["severe_blindzone_recovery"]["extinguished_within_5db_pct"]
    ai_surv_rmse = ai_metrics["surviving_severe_z40"]["rmse_db"]
    ai_ext_rmse = ai_metrics["extinguished_severe_z40"]["rmse_db"]
    ai_mds_ok = ai_metrics["physics_checks"]["mds_inequality_compliant_pct"]

    panels = [
        (axes[0, 0], z_obs, "1. Observed X-Band Z_obs (Severe Rain Shadow)", "#f85149",
         f"Extinguished <MDS severe:\n{zphi_metrics['severe_blindzone_recovery']['extinguished_severe_gates']:,} gates ({zphi_metrics['severe_blindzone_recovery']['extinguished_pct']:.1f}%)"),
        (axes[0, 1], z_zphi, "2. Classical ZPHI (Testud 2000) — Blind Below MDS", "#d29922",
         f"Surv Z≥40 RMSE : {zphi_surv_rmse:.2f} dB\nExt <MDS rec≥40: {zphi_ext_rec:.1f}%\nAll severe rec : {zphi_all_rec:.1f}%"),
        (axes[1, 0], z_ai, "3. AI+Physics PolarAttenuationUNet (Zero-Shot)", "#3fb950",
         f"Surv Z≥40 RMSE : {ai_surv_rmse:.2f} dB\nExt <MDS RMSE  : {ai_ext_rmse:.2f} dB\nExt rec≥40/±5dB: {ai_ext_rec:.1f}% / {ai_ext_w5:.1f}%\nAll severe rec : {ai_all_rec:.1f}% | MDS ok: {ai_mds_ok:.1f}%"),
        (axes[1, 1], z_true, "4. Unattenuated S-Band NEXRAD Ground Truth", "#58a6ff",
         f"Total severe Z≥40:\n{zphi_metrics['severe_blindzone_recovery']['total_severe_gates']:,} gates\nRed contour = <MDS blind zone"),
    ]

    last_mesh = None
    ext_f = sample.extinguished_mask.astype(float)
    for k, (ax, arr, title, edge, badge) in enumerate(panels):
        _style_ppi(ax, lim_km, title, edge=edge)
        last_mesh = ax.pcolormesh(
            sweep.x_km, sweep.y_km, arr, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True
        )
        if k in (1, 2, 3) and np.any(sample.extinguished_mask):
            ax.contour(sweep.x_km, sweep.y_km, ext_f, levels=[0.5], colors=["#ff7b72"], linewidths=0.75, alpha=0.85)
        ax.text(
            0.03,
            0.03,
            badge,
            transform=ax.transAxes,
            color=FG,
            fontsize=8.0,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=edge, alpha=0.90, lw=0.9),
        )

    if last_mesh is not None:
        cax = fig.add_axes([0.925, 0.14, 0.015, 0.72])
        cbar = fig.colorbar(last_mesh, cax=cax)
        cbar.set_label("Reflectivity Z (dBZ)", color=FG, fontsize=10)
        cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8.5)
        cbar.outline.set_edgecolor(RING)

    fig.tight_layout(rect=[0, 0, 0.915, 0.935])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def plot_radial_physics_trace(
    sweep,
    sample,
    ai_preds: dict[str, np.ndarray],
    out_path: Path,
    lim_km: float = 120.0,
) -> float:
    """1D radial physics trace through the ray with maximum extinguished severe gates."""
    in_dom = sweep.range_km[None, :] <= lim_km
    ext_sev_per_ray = np.sum(sample.extinguished_mask & sample.severe_mask & in_dom, axis=1)
    ray_idx = int(np.argmax(ext_sev_per_ray))
    az_deg = float(sweep.azimuth_deg[ray_idx])

    r = sweep.range_km
    dom = r <= lim_km
    valid = sample.inputs[6, ray_idx, dom] > 0.5
    ext = sample.extinguished_mask[ray_idx, dom]

    z_obs = np.where(valid, sample.inputs[0, ray_idx, dom] * 80.0 - 20.0, np.nan)
    z_zphi = sample.zphi_prior_z_dbz[ray_idx, dom]
    z_ai = ai_preds["z_pred_dbz"][ray_idx, dom]
    z_true = np.where(sample.true_valid_mask[ray_idx, dom], sample.targets[0, ray_idx, dom], np.nan)

    pia_true = sample.targets[1, ray_idx, dom]
    pia_zphi = sample.zphi_prior_pia_db[ray_idx, dom]
    pia_ai = ai_preds["pia_pred_db"][ray_idx, dom]
    mds_r = sample.mds_curve_dbz[dom]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.8, 7.6), sharex=True, facecolor=BG)
    fig.suptitle(
        f"Day 4 Radial Physics Trace — Held-Out {sweep.site} (Azimuth {az_deg:.1f}°)\n"
        f"Blind-Zone Reflectivity Recovery & Monotonic Cumulative PIA_H Consistency",
        color=FG,
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )

    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL_BG)
        ax.grid(True, color=RING, ls="--", lw=0.6, alpha=0.7)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_edgecolor(RING)
        if np.any(ext):
            ax.fill_between(r[dom], -100, 200, where=ext, color="#f85149", alpha=0.14, label="Extinguished <MDS Blind Zone")

    ax1.plot(r[dom], z_true, color="#58a6ff", lw=2.1, label="S-Band Ground Truth Z")
    ax1.plot(r[dom], z_obs, color="#8b949e", lw=1.2, ls=":", label="Observed X-Band Z_obs")
    ax1.plot(r[dom], z_zphi, color="#d29922", lw=1.6, ls="--", label="Classical ZPHI (drops out <MDS)")
    ax1.plot(r[dom], z_ai, color="#3fb950", lw=2.0, label="PolarAttenuationUNet (AI+Physics)")
    ax1.plot(r[dom], mds_r, color="#ff7b72", lw=1.0, ls="-.", alpha=0.85, label="MDS(r) Noise Floor")
    ax1.set_ylim(-15, 72)
    ax1.set_ylabel("Reflectivity Z (dBZ)", color=FG, fontsize=9.5)
    ax1.legend(loc="upper right", fontsize=8.0, facecolor=BG, edgecolor=RING, labelcolor=FG, ncol=2)

    ax2.plot(r[dom], pia_true, color="#58a6ff", lw=2.1, label="True Two-Way PIA_H (dB)")
    ax2.plot(r[dom], pia_zphi, color="#d29922", lw=1.6, ls="--", label="Classical ZPHI PIA_H (stalls <MDS)")
    ax2.plot(r[dom], pia_ai, color="#3fb950", lw=2.0, label="PolarAttenuationUNet Monotonic PIA_H")
    ax2.set_ylim(0, max(float(np.nanmax(pia_true)), float(np.nanmax(pia_ai))) * 1.12 + 2.0)
    ax2.set_xlabel("Range from Radar (km)", color=FG, fontsize=9.5)
    ax2.set_ylabel("Two-Way PIA_H (dB)", color=FG, fontsize=9.5)
    ax2.legend(loc="upper left", fontsize=8.2, facecolor=BG, edgecolor=RING, labelcolor=FG)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=155, facecolor=BG)
    plt.close(fig)
    return round(az_deg, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark Day 4 PolarAttenuationUNet")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    processed_dir = ROOT / "data" / "processed"
    out_dir = ROOT / "out" / "day4"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ckpt_dir / "attenuation_polar_unet.pt"

    if args.eval_only and ckpt_path.exists():
        print(f"==> Loading existing attenuation checkpoint: {ckpt_path}")
        model = load_attenuation_checkpoint(ckpt_path, device=device)
        train_report = json.loads((ckpt_dir / "attenuation_train_history.json").read_text())
    else:
        print(f"==> Training PolarAttenuationUNet on {device} ({args.epochs} epochs, bs={args.batch_size}, base_ch={args.base_ch})...")
        cfg = AttenuationTrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            base_ch=args.base_ch,
        )
        model, train_report = train_attenuation_model(
            train_shard=processed_dir / "patches" / "attenuation_train.npz",
            val_shard=processed_dir / "patches" / "attenuation_val.npz",
            out_dir=ckpt_dir,
            config=cfg,
            device=device,
            verbose=True,
        )
        print(
            f"==> Attenuation training complete in {train_report['train_elapsed_sec']}s "
            f"(best epoch {train_report['best_epoch']}, peak VRAM {train_report['peak_train_vram_mb']} MB)"
        )

    # Zero-shot evaluation on val and held-out test full sweeps
    eval_results: dict = {"val": {}, "test": {}}
    plot_outputs: list[str] = []

    for split in ("val", "test"):
        for spec in get_catalog_by_split(split):
            sweep = load_standardized_sweep(processed_dir / "sweeps" / split / f"{spec.volume_id}.npz")
            canon_seed = 42 if spec.volume_id == "kfws_bowecho_2024" else (43 if spec.volume_id == "kddc_supercell_2016" else 100)
            sample = build_attenuation_sweep_sample(
                sweep, volume_id=spec.volume_id, split=split, sim_cfg=AttenuationSimConfig(seed=canon_seed)
            )
            zphi_scores = score_attenuation_predictions(
                sample.zphi_prior_z_dbz, sample.zphi_prior_pia_db, sample, sweep.range_km, lim_km=spec.eval_lim_km
            )
            ai_preds = predict_attenuation_sweep(model, sample, device=device)
            ai_scores = evaluate_attenuation_sweep_physics(ai_preds, sample, sweep.range_km, lim_km=spec.eval_lim_km)

            eval_results[split][spec.volume_id] = {
                "site": spec.site,
                "eval_lim_km": spec.eval_lim_km,
                "zphi_baseline": zphi_scores,
                "polar_attenuation_unet": ai_scores,
            }

            z_s = zphi_scores["surviving_severe_z40"]["rmse_db"]
            a_s = ai_scores["surviving_severe_z40"]["rmse_db"]
            a_e = ai_scores["extinguished_severe_z40"]["rmse_db"]
            a_rec_ext = ai_scores["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
            a_rec_all = ai_scores["severe_blindzone_recovery"]["all_severe_recovered_ge_40dbz_pct"]
            z_rec_all = zphi_scores["severe_blindzone_recovery"]["all_severe_recovered_ge_40dbz_pct"]
            a_w5_ext = ai_scores["severe_blindzone_recovery"]["extinguished_within_5db_pct"]
            mds_ok = ai_scores["physics_checks"]["mds_inequality_compliant_pct"]
            fa40 = ai_scores["physics_checks"]["clear_air_false_alarm_z40_pct"]
            print(
                f"  [{split.upper()}] {spec.site}: Surv Z≥40 RMSE {z_s:.2f} -> {a_s:.2f} dB | "
                f"Ext <MDS RMSE={a_e:.2f} dB, Ext rec≥40={a_rec_ext:.1f}% (±5dB={a_w5_ext:.1f}%) | "
                f"All severe rec {z_rec_all:.1f}% -> {a_rec_all:.1f}% | MDS ok={mds_ok:.1f}% | Clear FA≥40={fa40:.3f}%"
            )

            if split == "test":
                ppi_png = out_dir / f"{spec.site.lower()}_attenuation_ai_showdown.png"
                plot_attenuation_showdown(sweep, sample, ai_preds, zphi_scores, ai_scores, spec.eval_lim_km, ppi_png)
                plot_outputs.append(str(ppi_png.relative_to(ROOT)))

                if spec.site == "KFWS":
                    rad_png = out_dir / "kfws_attenuation_ai_radial.png"
                    az_diag = plot_radial_physics_trace(sweep, sample, ai_preds, rad_png, lim_km=spec.eval_lim_km)
                    eval_results[split][spec.volume_id]["diagnostic_radial_az_deg"] = az_diag
                    plot_outputs.append(str(rad_png.relative_to(ROOT)))

    print("==> Benchmarking full-sweep (1, 7, 720, 512) edge latency...")
    latency = benchmark_attenuation_latency(model, device=device, onnx_dir=ckpt_dir / "onnx")
    print(json.dumps(latency, indent=2))

    summary = {
        "train_summary": {k: v for k, v in train_report.items() if k != "history"},
        "eval_sweeps": eval_results,
        "latency_benchmark": latency,
        "outputs": plot_outputs,
    }
    summary_path = out_dir / "attenuation_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved attenuation metrics -> {summary_path}")


if __name__ == "__main__":
    main()
