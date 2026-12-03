"""Train & evaluate Day 4 PolarClutterUNet on RTX 5070.

Trains strictly on `data/processed/patches/clutter_train.npz`, selects checkpoint
strictly on `clutter_val.npz` (`KLSX`, `KLBB`), and evaluates zero-shot on:
1. The 5 real KDDC Kansas wind farms vs. 71 dBZ supercell / Tornado Debris Signature
   (TDS) Pareto curve (direct apples-to-apples showdown vs. Day 2 Fuzzy-Logic CMD).
2. Embedded wind-farm reflectivity inpainting accuracy on held-out synthetic sweeps
   vs. classical polar Gaussian inpainting.
3. Full-sweep `(1, 10, 720, 512)` edge-latency benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cmweather  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.clutter_baselines import (
    FuzzyClutterConfig,
    KDDC_STORM_ROIS,
    KDDC_WIND_FARM_ROIS,
    evaluate_generic_clutter_summary,
    evaluate_kddc_clutter_baseline,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
    run_naive_rhohv_clutter_excision,
)
from weather_dsp.dataset import (
    build_clutter_features_from_sweep,
    load_standardized_sweep,
    synthesize_wind_farm_clutter,
)
from weather_dsp.models_clutter import (
    ClutterTrainConfig,
    benchmark_clutter_latency,
    evaluate_clutter_on_synthetic_sweep,
    load_clutter_checkpoint,
    predict_clutter_sweep,
    train_clutter_model,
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
    for r in (40.0, 80.0):
        ax.plot(r * np.cos(theta), r * np.sin(theta), color=RING, lw=0.6, ls="--", alpha=0.7)
    ax.plot(0, 0, marker="+", color="#ffffff", ms=5, mew=1.0)


def plot_kddc_clutter_showdown(
    kddc,
    fuzzy_res,
    ai_res,
    fuzzy_metrics: dict,
    ai_metrics: dict,
    out_path: Path,
) -> None:
    """2x2 KDDC PPI showdown: Raw -> Fuzzy CMD -> PolarClutterUNet -> Excision Difference."""
    lim = 70.0
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 12.6), facecolor=BG)
    fig.suptitle(
        "Day 4 Zero-Shot Wind-Farm Clutter Excision — Held-Out KDDC (Dodge City, KS 2016-05-24)\n"
        "5 Real Kansas Wind Farms (Green Boxes) vs. Tornadic Supercell Hail/TDS Cores (Magenta Boxes)",
        color=FG,
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )

    f_wf = fuzzy_metrics["wind_farms_overall"]["excised_recall_pct"]
    f_tds = fuzzy_metrics["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"]
    f_core = fuzzy_metrics["supercell_preservation"]["core_false_carveout_pct"]

    a_wf = ai_metrics["wind_farms_overall"]["excised_recall_pct"]
    a_blk = ai_metrics["wind_farms_overall"]["cleanly_blanked_pct"]
    a_tds = ai_metrics["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"]
    a_core = ai_metrics["supercell_preservation"]["core_false_carveout_pct"]

    panels = [
        (axes[0, 0], kddc.reflectivity, "1. Raw KDDC Reflectivity Z (5 Real Wind Farms + 71 dBZ Supercell)", "#58a6ff",
         f"Real WF gates Z≥25: {fuzzy_metrics['wind_farms_overall']['total_gates_z_ge_25']:,}\nSupercell TDS/hail: {fuzzy_metrics['supercell_preservation']['low_rho_hail_tds_gates']:,}"),
        (axes[0, 1], fuzzy_res.z_inpainted_dbz, "2. Classical Fuzzy-Logic CMD (thr=0.45)", "#d29922",
         f"Wind-Farm Recall : {f_wf:.1f}%\nSupercell Core FP: {f_core:.1f}%\nHail/TDS Carveout: {f_tds:.1f}%"),
        (axes[1, 0], ai_res.z_inpainted_dbz, f"3. PolarClutterUNet Zero-Shot (thr={ai_res.config.score_threshold:.2f})", "#3fb950",
         f"Wind-Farm Recall : {a_wf:.1f}% (blanked {a_blk:.1f}%)\nSupercell Core FP: {a_core:.1f}%\nHail/TDS Carveout: {a_tds:.1f}%"),
    ]

    last_mesh = None
    for ax, arr, title, edge, badge in panels:
        _style_ppi(ax, lim, title, edge=edge)
        last_mesh = ax.pcolormesh(kddc.x_km, kddc.y_km, arr, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True)
        for x0, x1, y0, y1 in KDDC_WIND_FARM_ROIS.values():
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#3fb950", lw=1.15, ls="--"))
        for x0, x1, y0, y1 in KDDC_STORM_ROIS.values():
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ff3b6b", lw=1.0, ls=":"))
        ax.text(
            0.03,
            0.03,
            badge,
            transform=ax.transAxes,
            color=FG,
            fontsize=8.2,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=edge, alpha=0.90, lw=0.9),
        )

    # Panel 4: Neural Clutter Probability Heatmap (0..1)
    ax4 = axes[1, 1]
    _style_ppi(ax4, lim, "4. PolarClutterUNet Clutter Likelihood Map P(wind_farm)", "#a371f7")
    prob_ma = np.ma.masked_where(~np.isfinite(ai_res.clutter_score), ai_res.clutter_score)
    m4 = ax4.pcolormesh(kddc.x_km, kddc.y_km, prob_ma, cmap="inferno", vmin=0.0, vmax=1.0, shading="auto", rasterized=True)
    for x0, x1, y0, y1 in KDDC_WIND_FARM_ROIS.values():
        ax4.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#3fb950", lw=1.15, ls="--"))
    for x0, x1, y0, y1 in KDDC_STORM_ROIS.values():
        ax4.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ff3b6b", lw=1.0, ls=":"))
    c4 = fig.colorbar(m4, ax=ax4, fraction=0.044, pad=0.02)
    c4.set_label("P(Wind-Farm Clutter)", color=FG, fontsize=8.5)
    c4.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
    c4.outline.set_edgecolor(RING)

    if last_mesh is not None:
        cax = fig.add_axes([0.925, 0.54, 0.015, 0.35])
        cbar = fig.colorbar(last_mesh, cax=cax)
        cbar.set_label("Reflectivity Z (dBZ)", color=FG, fontsize=9.5)
        cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
        cbar.outline.set_edgecolor(RING)

    fig.tight_layout(rect=[0, 0, 0.915, 0.935])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def plot_kddc_pareto_breakthrough(
    naive_metrics: dict,
    fuzzy_pareto: list[dict],
    ai_pareto: list[dict],
    out_path: Path,
) -> None:
    """Plot KDDC Pareto frontier: Wind-Farm Recall vs. Supercell Hail/TDS False Carveout."""
    fig, ax = plt.subplots(figsize=(9.5, 6.2), facecolor=BG)
    ax.set_facecolor(PANEL_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(RING)
    ax.grid(True, color=RING, ls="--", lw=0.65, alpha=0.75)
    ax.tick_params(colors=MUTED, labelsize=9)

    # Target breakthrough quadrant
    ax.axvspan(0, 5.0, ymin=0.90, ymax=1.0, color="#3fb950", alpha=0.12, label="Target Zone (≥90% WF Recall, <5% TDS FP)")
    ax.axvline(5.0, color="#3fb950", ls=":", lw=1.0, alpha=0.6)
    ax.axhline(95.0, color="#3fb950", ls=":", lw=1.0, alpha=0.6)

    # Classical Fuzzy CMD Pareto
    fx = [p["low_rho_hail_tds_false_carveout_pct"] for p in fuzzy_pareto]
    fy = [p["wind_farm_recall_pct"] for p in fuzzy_pareto]
    ax.plot(fx, fy, color="#d29922", marker="o", lw=2.2, ms=6.5, label="Classical Fuzzy-Logic CMD Pareto Sweep")
    for p in fuzzy_pareto:
        if p["threshold"] in (0.35, 0.45, 0.65):
            ax.annotate(
                f"t={p['threshold']:.2f}",
                (p["low_rho_hail_tds_false_carveout_pct"], p["wind_farm_recall_pct"]),
                textcoords="offset points",
                xytext=(6, -10),
                color="#d29922",
                fontsize=8.0,
            )

    # Naive rho_hv point
    ax.scatter(
        [naive_metrics["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"]],
        [naive_metrics["wind_farms_overall"]["excised_recall_pct"]],
        color="#f85149",
        marker="X",
        s=110,
        zorder=5,
        label="Naive ρ_hv < 0.88 (100% TDS carved)",
    )

    # PolarClutterUNet Pareto
    ax_x = [p["low_rho_hail_tds_false_carveout_pct"] for p in ai_pareto]
    ax_y = [p["wind_farm_recall_pct"] for p in ai_pareto]
    ax.plot(ax_x, ax_y, color="#3fb950", marker="s", lw=2.5, ms=7.0, label="PolarClutterUNet (Zero-Shot on Real KDDC)")
    for p in ai_pareto:
        if p["threshold"] in (0.05, 0.25, 0.50, 0.70):
            ax.annotate(
                f"t={p['threshold']:.2f}",
                (p["low_rho_hail_tds_false_carveout_pct"], p["wind_farm_recall_pct"]),
                textcoords="offset points",
                xytext=(6, 4),
                color="#3fb950",
                fontsize=8.2,
                fontweight="bold",
            )

    ax.set_xlim(-2, 104)
    ax.set_ylim(55, 101.5)
    ax.set_xlabel("False Carveout on Supercell Low-ρ_hv Hail / Tornado Debris Gates (%) — Lower is Better", color=FG, fontsize=9.8)
    ax.set_ylabel("Excision Recall Across 5 Real KDDC Wind Farms (%) — Higher is Better", color=FG, fontsize=9.8)
    ax.set_title(
        "Breaking the Classical Clutter Pareto Wall — Real KDDC Zero-Shot Showdown",
        color=FG,
        fontsize=11.8,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower left", fontsize=8.6, facecolor=BG, edgecolor=RING, labelcolor=FG)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark Day 4 PolarClutterUNet")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    processed_dir = ROOT / "data" / "processed"
    out_dir = ROOT / "out" / "day4"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ckpt_dir / "clutter_polar_unet.pt"

    if args.eval_only and ckpt_path.exists():
        print(f"==> Loading existing clutter checkpoint: {ckpt_path}")
        model = load_clutter_checkpoint(ckpt_path, device=device)
        train_report = json.loads((ckpt_dir / "clutter_train_history.json").read_text())
    else:
        print(f"==> Training PolarClutterUNet on {device} ({args.epochs} epochs, bs={args.batch_size}, base_ch={args.base_ch})...")
        cfg = ClutterTrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            base_ch=args.base_ch,
        )
        model, train_report = train_clutter_model(
            train_shard=processed_dir / "patches" / "clutter_train.npz",
            val_shard=processed_dir / "patches" / "clutter_val.npz",
            out_dir=ckpt_dir,
            config=cfg,
            device=device,
            verbose=True,
        )
        print(
            f"==> Clutter training complete in {train_report['train_elapsed_sec']}s "
            f"(best epoch {train_report['best_epoch']}, peak VRAM {train_report['peak_train_vram_mb']} MB)"
        )

    # 1. Zero-shot evaluation on real untouched KDDC sweep (5 real KS wind farms vs. supercell TDS!)
    print("==> Zero-shot evaluation on real KDDC (5 real Kansas wind farms vs. 71 dBZ supercell TDS)...")
    kddc = load_standardized_sweep(processed_dir / "sweeps" / "test" / "kddc_supercell_2016.npz")
    kddc_tex = extract_dualpol_textures(kddc)
    kddc_feats = build_clutter_features_from_sweep(kddc)

    naive_res = run_naive_rhohv_clutter_excision(kddc, rho_threshold=0.88, textures=kddc_tex)
    naive_metrics = evaluate_kddc_clutter_baseline(kddc, naive_res, lim_km=100.0)

    fuzzy_t45 = run_fuzzy_clutter_excision(kddc, config=FuzzyClutterConfig(name="fuzzy_cmd_t45", score_threshold=0.45), textures=kddc_tex)
    fuzzy_t45_metrics = evaluate_kddc_clutter_baseline(kddc, fuzzy_t45, lim_km=100.0)

    fuzzy_pareto = []
    for thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        fr = run_fuzzy_clutter_excision(kddc, config=FuzzyClutterConfig(score_threshold=thr), textures=kddc_tex)
        fm = evaluate_kddc_clutter_baseline(kddc, fr, lim_km=100.0)
        fuzzy_pareto.append({
            "threshold": thr,
            "wind_farm_recall_pct": fm["wind_farms_overall"]["excised_recall_pct"],
            "wind_farm_blanked_pct": fm["wind_farms_overall"]["cleanly_blanked_pct"],
            "supercell_core_false_carveout_pct": fm["supercell_preservation"]["core_false_carveout_pct"],
            "low_rho_hail_tds_false_carveout_pct": fm["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
        })

    # Run neural inference once on KDDC and sweep probability thresholds cleanly
    ai_t50_res, ai_raw = predict_clutter_sweep(
        model, kddc, threshold=0.50, device=device, textures=kddc_tex, features=kddc_feats, method_name="polar_clutter_unet_t50"
    )
    ai_t50_metrics = evaluate_kddc_clutter_baseline(kddc, ai_t50_res, lim_km=100.0)

    ai_pareto = []
    ai_detail_by_thr = {}
    for thr in (0.02, 0.05, 0.10, 0.25, 0.35, 0.50, 0.65, 0.80):
        ar, _ = predict_clutter_sweep(
            model, kddc, threshold=thr, device=device, textures=kddc_tex, features=kddc_feats, method_name=f"polar_clutter_unet_t{int(round(thr*100)):02d}"
        )
        am = evaluate_kddc_clutter_baseline(kddc, ar, lim_km=100.0)
        ai_detail_by_thr[f"{thr:.2f}"] = am
        ai_pareto.append({
            "threshold": thr,
            "wind_farm_recall_pct": am["wind_farms_overall"]["excised_recall_pct"],
            "wind_farm_blanked_pct": am["wind_farms_overall"]["cleanly_blanked_pct"],
            "supercell_core_false_carveout_pct": am["supercell_preservation"]["core_false_carveout_pct"],
            "low_rho_hail_tds_false_carveout_pct": am["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
        })
        print(
            f"  [KDDC Real thr={thr:.2f}] WF recall={am['wind_farms_overall']['excised_recall_pct']:.1f}% "
            f"(blanked={am['wind_farms_overall']['cleanly_blanked_pct']:.1f}%) | "
            f"Core FP={am['supercell_preservation']['core_false_carveout_pct']:.1f}% | "
            f"TDS/Hail FP={am['supercell_preservation']['low_rho_hail_tds_false_carveout_pct']:.1f}%"
        )

    # 2. Generic KFWS severe-core preservation check
    kfws = load_standardized_sweep(processed_dir / "sweeps" / "test" / "kfws_bowecho_2024.npz")
    kfws_ai_res, _ = predict_clutter_sweep(model, kfws, threshold=0.50, device=device, method_name="polar_clutter_unet_t50")
    kfws_generic = evaluate_generic_clutter_summary(kfws, kfws_ai_res, lim_km=120.0)
    print(f"  [KFWS Real thr=0.50] Severe Z≥45 FP={kfws_generic['severe_z45_false_carveout_pct']:.2f}% | Severe low-rho FP={kfws_generic['severe_low_rho_false_carveout_pct']:.2f}%")

    # 3. Synthetic embedded-clutter inpainting benchmark on held-out KFWS & KDDC
    synth_eval = {}
    for vol_name, sw, seed in (("kfws_synth", kfws, 1900), ("kddc_synth", kddc, 2000)):
        syn = synthesize_wind_farm_clutter(sw, n_farms=5, embedded_fraction=0.5, seed=seed)
        z_clean = np.ma.filled(sw.reflectivity, -20.0).astype(np.float32)
        ev = evaluate_clutter_on_synthetic_sweep(
            model,
            syn.cluttered_sweep,
            syn.clutter_mask,
            syn.embedded_clutter_mask,
            syn.supervision_mask,
            syn.storm_tds_mask,
            z_clean,
            threshold=0.50,
            device=device,
        )
        synth_eval[vol_name] = ev
        print(
            f"  [{vol_name}] WF F1={ev['clutter_f1_pct']:.1f}% (rec={ev['clutter_recall_pct']:.1f}%, emb={ev['embedded_clutter_recall_pct']:.1f}%) | "
            f"TDS FP={ev['storm_tds_false_carveout_pct']:.2f}% | "
            f"Embedded Inpaint RMSE: Neural {ev['embedded_inpaint_neural_rmse_db']} vs Gaussian {ev['embedded_inpaint_gaussian_rmse_db']} dB"
        )

    # Render plots
    showdown_png = out_dir / "kddc_clutter_ai_showdown.png"
    pareto_png = out_dir / "kddc_clutter_pareto_breakthrough.png"
    plot_kddc_clutter_showdown(kddc, fuzzy_t45, ai_t50_res, fuzzy_t45_metrics, ai_t50_metrics, showdown_png)
    plot_kddc_pareto_breakthrough(naive_metrics, fuzzy_pareto, ai_pareto, pareto_png)

    # 4. Edge-latency benchmark
    print("==> Benchmarking full-sweep (1, 10, 720, 512) edge latency...")
    latency = benchmark_clutter_latency(model, device=device, onnx_dir=ckpt_dir / "onnx")
    print(json.dumps(latency, indent=2))

    summary = {
        "train_summary": {k: v for k, v in train_report.items() if k != "history"},
        "kddc_real_benchmarks": {
            "naive_rhohv": naive_metrics,
            "fuzzy_cmd_t45": fuzzy_t45_metrics,
            "polar_clutter_unet_t50": ai_t50_metrics,
            "fuzzy_pareto_sweep": fuzzy_pareto,
            "polar_clutter_unet_pareto_sweep": ai_pareto,
            "polar_clutter_unet_by_threshold": ai_detail_by_thr,
        },
        "kfws_real_generic": kfws_generic,
        "heldout_synthetic_inpainting": synth_eval,
        "latency_benchmark": latency,
        "outputs": [
            str(showdown_png.relative_to(ROOT)),
            str(pareto_png.relative_to(ROOT)),
        ],
    }
    summary_path = out_dir / "clutter_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved clutter metrics -> {summary_path}")


if __name__ == "__main__":
    main()
