"""Train, evaluate, export (ONNX FP32/INT8), and visualize 12-Channel PolarClutterUNetV2.

Trains on KDDC-calibrated wide-azimuth `(12, 128, 256)` patches (`clutter_v2_train.npz`,
either 21-volume or 66-volume national catalog), selects checkpoint strictly on
`clutter_v2_val.npz` (`KLSX`, `KLBB`), and evaluates strictly zero-shot on:
  1. Held-out real `KDDC` (5 USGS Kansas wind farms vs. 71 dBZ Dodge City tornadic supercell TDS)
     across a full threshold Pareto sweep vs. Classical Fuzzy-Logic CMD & v1 PolarClutterUNet.
  2. Held-out `clutter_v2_test.npz` (embedded wind-farm recall, TDS FP, neural vs. Gaussian inpainting).
  3. Full-sweep `(1, 12, 720, 512)` ONNX opset-17 FP32 + INT8 export, parity, and edge latency.

Outputs cleanly under `out/day4_clutter_v2/` without modifying existing `out/day4/*`.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import cmweather  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.clutter_baselines import (
    KDDC_STORM_ROIS,
    KDDC_WIND_FARM_ROIS,
    evaluate_kddc_clutter_baseline,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
    run_naive_rhohv_clutter_excision,
)
from weather_dsp.dataset import ClutterPatchDataset, load_standardized_sweep
from weather_dsp.models_attenuation import _update_ema, count_parameters_and_macs
from weather_dsp.models_clutter import (
    CLUTTER_V2_INPUT_CHANNELS,
    ClutterExcisionLoss,
    ClutterTrainConfig,
    PolarClutterUNetV2,
    _eval_clutter_val,
    augment_clutter_batch_gpu,
    build_clutter_v2_features_from_sweep,
    load_clutter_checkpoint,
    predict_clutter_sweep,
)

# Carbon Graphite dark theme for new plots
CG_BG = "#15171A"
CG_PANEL = "#111316"
CG_INK = "#ECEEF2"
CG_MUTED = "#8F97A3"
CG_BORDER = "#272B31"
CG_RING = "#363C45"


class _ClutterV2OnnxWrap(torch.nn.Module):
    def __init__(self, net: PolarClutterUNetV2) -> None:
        super().__init__()
        self.net = net

    def forward(self, x_polar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(x_polar)
        return out["clutter_logits"], out["weather_behind_logits"], out["z_inpaint_dbz"]


def export_and_benchmark_clutter_v2(
    model: PolarClutterUNetV2,
    device: torch.device,
    onnx_dir: Path,
) -> dict[str, Any]:
    """Export PolarClutterUNetV2 to ONNX opset-17 FP32 + INT8 and benchmark full-sweep latency."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = deepcopy(model).to("cpu").eval()
    n_params, macs = count_parameters_and_macs(
        model_cpu, input_shape=(1, len(CLUTTER_V2_INPUT_CHANNELS), 720, 512)
    )
    x_dummy = torch.zeros((1, len(CLUTTER_V2_INPUT_CHANNELS), 720, 512), dtype=torch.float32)

    fp32_path = onnx_dir / "clutter_v2_unet_fp32.onnx"
    int8_path = onnx_dir / "clutter_v2_unet_int8.onnx"
    torch.onnx.export(
        _ClutterV2OnnxWrap(model_cpu),
        (x_dummy,),
        str(fp32_path),
        opset_version=17,
        input_names=["x_polar"],
        output_names=["clutter_logits", "weather_behind_logits", "z_inpaint_dbz"],
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

    # Parity & CPU latency check
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    rng = np.random.default_rng(7)
    x_np = rng.normal(0.0, 0.5, size=(1, len(CLUTTER_V2_INPUT_CHANNELS), 720, 512)).astype(np.float32)
    x_np[:, 9] = 1.0
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(x_np))["clutter_logits"].numpy()

    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
    _ = sess_fp32.run(None, {"x_polar": x_np})
    t0 = time.perf_counter()
    ort_fp32 = sess_fp32.run(None, {"x_polar": x_np})
    cpu_fp32_ms = (time.perf_counter() - t0) * 1000.0
    fp32_max_diff = float(np.max(np.abs(ort_fp32[0] - pt_out)))

    sess_int8 = ort.InferenceSession(str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"])
    _ = sess_int8.run(None, {"x_polar": x_np})
    t0 = time.perf_counter()
    _ = sess_int8.run(None, {"x_polar": x_np})
    cpu_int8_ms = (time.perf_counter() - t0) * 1000.0

    # GPU BF16 latency
    gpu_bf16_ms = None
    if device.type == "cuda":
        model.eval()
        xg = torch.from_numpy(x_np).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(xg)
            torch.cuda.synchronize()
            tg0 = time.perf_counter()
            for _ in range(10):
                _ = model(xg)
            torch.cuda.synchronize()
            gpu_bf16_ms = (time.perf_counter() - tg0) * 1000.0 / 10.0

    return {
        "n_params": int(n_params),
        "gmacs_full_sweep": round(macs / 1e9, 2),
        "onnx_fp32_mb": round(fp32_path.stat().st_size / 1e6, 2),
        "onnx_int8_mb": round(int8_path.stat().st_size / 1e6, 2),
        "onnx_fp32_max_logit_diff": round(fp32_max_diff, 6),
        "timings_ms": {
            "cuda_bf16_ms": round(gpu_bf16_ms, 2) if gpu_bf16_ms is not None else None,
            "onnx_cpu_fp32_ms": round(cpu_fp32_ms, 1),
            "onnx_cpu_int8_ms": round(cpu_int8_ms, 1),
        },
    }


def train_clutter_v2_model(
    train_shard: Path,
    val_shard: Path,
    out_dir: Path,
    config: ClutterTrainConfig,
    device: torch.device,
    verbose: bool = True,
) -> tuple[PolarClutterUNetV2, dict[str, Any]]:
    """Train 12-channel PolarClutterUNetV2, selecting strictly on `val_shard`."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds = ClutterPatchDataset(train_shard, augment_az_flip=True)
    val_ds = ClutterPatchDataset(val_shard, augment_az_flip=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = PolarClutterUNetV2(
        in_channels=len(CLUTTER_V2_INPUT_CHANNELS),
        base_ch=config.base_ch,
        circular_az=True,
        dropout=config.dropout,
    ).to(device)
    ema_model = deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = ClutterExcisionLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = config.use_amp and device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_score = float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_steps = 0
        for batch in train_loader:
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            if config.use_feature_jitter:
                bdev["inputs"] = augment_clutter_batch_gpu(bdev["inputs"])
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(config.use_amp and device.type == "cuda")):
                out = model(bdev["inputs"])
                loss, _ = criterion(out, bdev)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                optimizer.step()
            eff_decay = min(config.ema_decay, 1.0 - 1.0 / (epoch * len(train_loader) + 1.0))
            _update_ema(ema_model, model, eff_decay)
            train_loss_sum += float(loss.detach().item())
            n_steps += 1

        scheduler.step()
        train_loss = round(train_loss_sum / max(n_steps, 1), 4)
        eval_net = ema_model if epoch >= 4 else model
        val_m = _eval_clutter_val(eval_net, val_loader, criterion, device, config.use_amp)

        if val_m["val_loss"] < best_score:
            best_score = val_m["val_loss"]
            best_epoch = epoch
            best_val_metrics = dict(val_m)
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}

        history.append({"epoch": epoch, "lr": round(float(optimizer.param_groups[0]["lr"]), 6), "train_loss": train_loss, **val_m})
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == config.epochs or epoch == best_epoch):
            print(
                f"  [ClutV2 Ep {epoch:02d}/{config.epochs}] tr={train_loss:.3f} | val={val_m['val_loss']:.3f} | "
                f"WF rec={val_m['val_recall_pct']:.1f}% F1={val_m['val_f1_pct']:.1f}% | "
                f"emb={val_m['val_embedded_recall_pct']:.1f}% | TDS_FP={val_m['val_tds_false_carveout_pct']:.2f}% | "
                f"inp={val_m['val_embedded_inpaint_rmse_db']:.2f}dB" + (" *" if epoch == best_epoch else ""),
                flush=True,
            )

    elapsed_sec = round(time.perf_counter() - t_start, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    ckpt_path = out_dir / "clutter_v2_polar_unet.pt"
    torch.save(
        {
            "model_class": "PolarClutterUNetV2",
            "model_kwargs": {
                "in_channels": len(CLUTTER_V2_INPUT_CHANNELS),
                "base_ch": config.base_ch,
                "circular_az": True,
                "dropout": config.dropout,
            },
            "state_dict": best_state,
            "train_config": asdict(config),
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
        },
        ckpt_path,
    )
    report = {
        "checkpoint_path": str(ckpt_path),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_elapsed_sec": elapsed_sec,
        "peak_train_vram_mb": peak_vram_mb,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "train_config": asdict(config),
        "history": history,
    }
    (out_dir / "clutter_v2_train_history.json").write_text(json.dumps(report, indent=2) + "\n")
    return model, report


def plot_kddc_v2_showdown(kddc, fuzzy_res, ai_res, fuzzy_m: dict, ai_m: dict, out_path: Path) -> None:
    """Carbon Graphite 2x2 KDDC real wind-farm vs. 71 dBZ supercell TDS showdown."""
    lim = 70.0
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 12.2), facecolor=CG_BG)
    fig.suptitle(
        "PolarClutterUNetV2 (12-ch Geometry-Aware, 66-Storm Catalog) — Zero-Shot Held-Out KDDC\n"
        "5 Real Kansas Wind Farms (Mint) vs. 71 dBZ Tornadic Supercell Hail/TDS Cores (Coral)",
        color=CG_INK,
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    panels = [
        (axes[0, 0], kddc.reflectivity, "1. Raw KDDC Reflectivity Z (dBZ)", "#4DA3FF",
         f"Real WF Z>=25: {fuzzy_m['wind_farms_overall']['total_gates_z_ge_25']:,}\nSupercell TDS: {fuzzy_m['supercell_preservation']['low_rho_hail_tds_gates']:,}"),
        (axes[0, 1], fuzzy_res.z_inpainted_dbz, "2. Classical Fuzzy-Logic CMD (thr=0.45)", "#E8B339",
         f"WF Recall: {fuzzy_m['wind_farms_overall']['excised_recall_pct']:.1f}%\nCore FP  : {fuzzy_m['supercell_preservation']['core_false_carveout_pct']:.1f}%\nTDS FP   : {fuzzy_m['supercell_preservation']['low_rho_hail_tds_false_carveout_pct']:.1f}%"),
        (axes[1, 0], ai_res.z_inpainted_dbz, f"3. PolarClutterUNetV2 Zero-Shot (thr={ai_res.config.score_threshold:.2f})", "#2EC492",
         f"WF Recall: {ai_m['wind_farms_overall']['excised_recall_pct']:.1f}%\nCore FP  : {ai_m['supercell_preservation']['core_false_carveout_pct']:.1f}%\nTDS FP   : {ai_m['supercell_preservation']['low_rho_hail_tds_false_carveout_pct']:.2f}%"),
    ]
    theta = np.linspace(0, 2 * np.pi, 240)
    for ax, arr, title, edge, badge in panels:
        ax.set_facecolor(CG_PANEL)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(title, color=CG_INK, fontsize=9.5, fontweight="bold")
        ax.tick_params(colors=CG_MUTED, labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_edgecolor(edge)
        ax.pcolormesh(kddc.x_km, kddc.y_km, arr, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True)
        for r in (40.0, 80.0):
            ax.plot(r * np.cos(theta), r * np.sin(theta), color=CG_RING, lw=0.6, ls="--", alpha=0.7)
        for x0, x1, y0, y1 in KDDC_WIND_FARM_ROIS.values():
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#2EC492", lw=1.1, ls="--"))
        for x0, x1, y0, y1 in KDDC_STORM_ROIS.values():
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#F06A50", lw=1.0, ls=":"))
        ax.text(0.03, 0.03, badge, transform=ax.transAxes, color=CG_INK, fontsize=8.2, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=CG_BG, edgecolor=edge, alpha=0.9))

    ax4 = axes[1, 1]
    ax4.set_facecolor(CG_PANEL)
    ax4.set_xlim(-lim, lim)
    ax4.set_ylim(-lim, lim)
    ax4.set_aspect("equal")
    ax4.set_title("4. PolarClutterUNetV2 Clutter Likelihood P(wind_farm)", color=CG_INK, fontsize=9.5, fontweight="bold")
    ax4.tick_params(colors=CG_MUTED, labelsize=7.5)
    for sp in ax4.spines.values():
        sp.set_edgecolor("#B084F5")
    prob_ma = np.ma.masked_where(~np.isfinite(ai_res.clutter_score), ai_res.clutter_score)
    ax4.pcolormesh(kddc.x_km, kddc.y_km, prob_ma, cmap="viridis", vmin=0.0, vmax=1.0, shading="auto", rasterized=True)
    for x0, x1, y0, y1 in KDDC_WIND_FARM_ROIS.values():
        ax4.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#2EC492", lw=1.1, ls="--"))
    for x0, x1, y0, y1 in KDDC_STORM_ROIS.values():
        ax4.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#F06A50", lw=1.0, ls=":"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150, facecolor=CG_BG)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate 12-ch PolarClutterUNetV2 on clutter_v2 shards")
    parser.add_argument("--patches-dir", type=Path, default=ROOT / "data" / "processed" / "patches_v2")
    parser.add_argument("--sweeps-dir", type=Path, default=ROOT / "data" / "processed" / "sweeps")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "out" / "day4_clutter_v2")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ckpt_dir / "clutter_v2_polar_unet.pt"

    if args.eval_only and ckpt_path.exists():
        model = load_clutter_checkpoint(ckpt_path, device=device)
        train_report = json.loads((ckpt_dir / "clutter_v2_train_history.json").read_text())
    else:
        cfg = ClutterTrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            base_ch=args.base_ch,
            seed=args.seed,
            num_workers=args.num_workers,
        )
        model, train_report = train_clutter_v2_model(
            train_shard=args.patches_dir / "clutter_v2_train.npz",
            val_shard=args.patches_dir / "clutter_v2_val.npz",
            out_dir=ckpt_dir,
            config=cfg,
            device=device,
            verbose=True,
        )

    # 1. Held-out real KDDC 5-wind-farm vs. 71 dBZ supercell TDS evaluation
    kddc = load_standardized_sweep(args.sweeps_dir / "test" / "kddc_supercell_2016.npz")
    tex_kddc = extract_dualpol_textures(kddc)
    feats_12 = build_clutter_v2_features_from_sweep(kddc)
    fuzzy_res = run_fuzzy_clutter_excision(kddc, textures=tex_kddc)
    naive_res = run_naive_rhohv_clutter_excision(kddc, textures=tex_kddc)
    fuzzy_m = evaluate_kddc_clutter_baseline(kddc, fuzzy_res)
    naive_m = evaluate_kddc_clutter_baseline(kddc, naive_res)

    ai_res_50, _ = predict_clutter_sweep(
        model, kddc, threshold=0.50, device=device, textures=tex_kddc, features=feats_12, method_name="polar_clutter_unet_v2"
    )
    ai_m_50 = evaluate_kddc_clutter_baseline(kddc, ai_res_50)

    pareto_rows = []
    for thr in (0.25, 0.35, 0.45, 0.50, 0.60, 0.65, 0.75, 0.85):
        r_t, _ = predict_clutter_sweep(
            model, kddc, threshold=thr, device=device, textures=tex_kddc, features=feats_12, method_name="polar_clutter_unet_v2"
        )
        m_t = evaluate_kddc_clutter_baseline(kddc, r_t)
        pareto_rows.append(
            {
                "threshold": thr,
                "wf_recall_pct": m_t["wind_farms_overall"]["excised_recall_pct"],
                "wf_clean_blanked_pct": m_t["wind_farms_overall"]["cleanly_blanked_pct"],
                "embedded_wf5_recall_pct": m_t["wind_farms_per_roi"]["WF5_Bucklin_SE_Embedded"]["excised_recall_pct"],
                "core_fp_pct": m_t["supercell_preservation"]["core_false_carveout_pct"],
                "tds_fp_pct": m_t["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"],
            }
        )

    # 2. Held-out test shard evaluation (val-style patch metrics on clutter_v2_test.npz)
    test_shard = args.patches_dir / "clutter_v2_test.npz"
    test_patch_metrics = None
    if test_shard.exists():
        test_loader = DataLoader(ClutterPatchDataset(test_shard, augment_az_flip=False), batch_size=8, shuffle=False)
        test_patch_metrics = _eval_clutter_val(model, test_loader, ClutterExcisionLoss(), device, use_amp=True)

    # 3. ONNX FP32/INT8 export & latency benchmark
    latency = export_and_benchmark_clutter_v2(model, device=device, onnx_dir=ckpt_dir / "onnx")
    plot_path = out_dir / "kddc_clutter_v2_showdown.png"
    plot_kddc_v2_showdown(kddc, fuzzy_res, ai_res_50, fuzzy_m, ai_m_50, plot_path)

    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_class": "PolarClutterUNetV2",
        "train_summary": {k: v for k, v in train_report.items() if k != "history"},
        "kddc_real_eval": {
            "naive_rhohv": naive_m,
            "fuzzy_cmd_045": fuzzy_m,
            "polar_clutter_unet_v2_050": ai_m_50,
            "pareto_sweep": pareto_rows,
        },
        "test_patch_metrics": test_patch_metrics,
        "latency_benchmark": latency,
    }
    metrics_path = out_dir / "clutter_v2_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[KDDC Real Zero-Shot @ thr=0.50] WF Recall={ai_m_50['wind_farms_overall']['excised_recall_pct']:.1f}% | "
        f"WF5 Embedded={ai_m_50['wind_farms_per_roi']['WF5_Bucklin_SE_Embedded']['excised_recall_pct']:.1f}% | "
        f"Core FP={ai_m_50['supercell_preservation']['core_false_carveout_pct']:.2f}% | "
        f"TDS FP={ai_m_50['supercell_preservation']['low_rho_hail_tds_false_carveout_pct']:.2f}%"
    )
    print(f"Saved -> {metrics_path}")


if __name__ == "__main__":
    main()
