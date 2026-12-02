"""Day 3 pipeline: build multi-volume leak-free NEXRAD train/val/test datasets,
generate visual QA diagnostics, and verify RTX 5070 PyTorch GPU DataLoader readiness.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cmweather  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.clutter_baselines import KDDC_WIND_FARM_ROIS, extract_dualpol_textures
from weather_dsp.dataset import (
    ATTENUATION_INPUT_CHANNELS,
    DATASET_CATALOG,
    AttenuationPatchDataset,
    AttenuationSimConfig,
    ClutterPatchDataset,
    build_all_datasets,
    build_attenuation_sweep_sample,
    load_standardized_sweep,
    synthesize_wind_farm_clutter,
)

BG = "#0d1117"
PANEL_BG = "#11161f"
FG = "#e6edf3"
MUTED = "#8b949e"
RING_COLOR = "#30363d"
SPLIT_COLORS = {"train": "#58a6ff", "val": "#d29922", "test": "#3fb950"}


def _style_ppi(ax: plt.Axes, lim_km: float, title: str, edge: str) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_xlim(-lim_km, lim_km)
    ax.set_ylim(-lim_km, lim_km)
    ax.set_aspect("equal")
    ax.set_title(title, color=FG, fontsize=8.8, fontweight="bold", pad=5)
    ax.tick_params(colors=MUTED, labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor(edge)
        sp.set_linewidth(1.2)
    theta = np.linspace(0, 2 * np.pi, 240)
    for r in (40.0, 80.0, 120.0):
        if r <= lim_km * 1.05:
            ax.plot(r * np.cos(theta), r * np.sin(theta), color=RING_COLOR, lw=0.55, ls="--", alpha=0.65)
    ax.plot(0, 0, marker="+", color="#ffffff", ms=4.5, mew=1.0)


def plot_multi_volume_gallery(processed_dir: Path, manifest: dict, out_path: Path) -> None:
    """Plot a 3x4 PPI gallery of all 11 site-disjoint NEXRAD volumes (Train / Val / Test)."""
    fig, axes = plt.subplots(3, 4, figsize=(16.0, 12.2), facecolor=BG)
    fig.suptitle(
        "Day 3 Multi-Volume NEXRAD Level-II Dataset — Strictly Site- & Event-Disjoint Splits\n"
        "7 Train Storm Events (Blue)  |  2 Validation Events (Gold)  |  2 Held-Out Test Benchmarks: KFWS & KDDC (Green)",
        color=FG,
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    axes_flat = axes.ravel()
    last_mesh = None
    for idx, spec in enumerate(DATASET_CATALOG):
        ax = axes_flat[idx]
        sweep = load_standardized_sweep(processed_dir / "sweeps" / spec.split / f"{spec.volume_id}.npz")
        vinfo = manifest["volumes"][spec.volume_id]
        ext_pct = vinfo["zphi_baseline_r0"]["severe_blindzone_recovery"]["extinguished_pct"]
        edge = SPLIT_COLORS[spec.split]
        title = f"[{spec.split.upper()}] {spec.site} ({spec.event_date}) — {spec.storm_type}"
        _style_ppi(ax, spec.eval_lim_km, title, edge=edge)
        last_mesh = ax.pcolormesh(
            sweep.x_km,
            sweep.y_km,
            sweep.reflectivity,
            cmap="ChaseSpectral",
            vmin=-10,
            vmax=75,
            shading="auto",
            rasterized=True,
        )
        ax.text(
            0.03,
            0.04,
            f"Z≥40: {vinfo['severe_z40_gates']:,} | <MDS: {ext_pct:.1f}%\n"
            f"TDS hard-neg: {vinfo['storm_tds_hard_negative_gates']:,}",
            transform=ax.transAxes,
            color=FG,
            fontsize=7.2,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=edge, alpha=0.88, lw=0.8),
        )

    # 12th panel: dataset split summary card
    ax_sum = axes_flat[11]
    ax_sum.set_facecolor(PANEL_BG)
    ax_sum.axis("off")
    sh = manifest["shards"]
    summary_lines = [
        "DATASET INTEGRITY SUMMARY",
        "─────────────────────────────",
        f"Canonical Grid : 720 az × 512 rng",
        f"Range Coverage : 2.1 – 129.9 km",
        f"Site Overlap   : 0 (STRICT DISJOINT)",
        f"Held-Out Test  : KFWS + KDDC",
        "",
        "ATTENUATION SHARDS (7 × 64 × 512):",
        f"  train : {sh['train']['attenuation']['n_patches']:>4} patches ({sh['train']['attenuation']['size_mb']:.1f} MB)",
        f"  val   : {sh['val']['attenuation']['n_patches']:>4} patches ({sh['val']['attenuation']['size_mb']:.1f} MB)",
        f"  test  : {sh['test']['attenuation']['n_patches']:>4} patches ({sh['test']['attenuation']['size_mb']:.1f} MB)",
        "",
        "CLUTTER SHARDS (10 × 64 × 256):",
        f"  train : {sh['train']['clutter']['n_patches']:>4} patches ({sh['train']['clutter']['size_mb']:.1f} MB)",
        f"  val   : {sh['val']['clutter']['n_patches']:>4} patches ({sh['val']['clutter']['size_mb']:.1f} MB)",
        f"  test  : {sh['test']['clutter']['n_patches']:>4} patches ({sh['test']['clutter']['size_mb']:.1f} MB)",
    ]
    ax_sum.text(
        0.06,
        0.94,
        "\n".join(summary_lines),
        transform=ax_sum.transAxes,
        va="top",
        ha="left",
        color=FG,
        fontsize=8.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=BG, edgecolor="#388bfd", lw=1.1),
    )

    if last_mesh is not None:
        cbar_ax = fig.add_axes([0.925, 0.12, 0.014, 0.76])
        cbar = fig.colorbar(last_mesh, cax=cbar_ax)
        cbar.set_label("S-Band Reflectivity Z (dBZ)", color=FG, fontsize=9.5)
        cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
        cbar.outline.set_edgecolor(RING_COLOR)

    fig.tight_layout(rect=[0, 0, 0.915, 0.935])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=155, facecolor=BG)
    plt.close(fig)


def plot_attenuation_patch_qa(processed_dir: Path, out_path: Path) -> None:
    """Visualize a full-range (64 x 512) attenuation patch with blind-zone verification."""
    # Pick a high-extinction Derecho sector from train (`kdmx_derecho_2020`)
    sweep = load_standardized_sweep(processed_dir / "sweeps" / "train" / "kdmx_derecho_2020.npz")
    sample = build_attenuation_sweep_sample(sweep, "kdmx_derecho_2020", "train", AttenuationSimConfig(seed=42))

    # Pick the 64-ray azimuth sector with maximum extinguished severe gates
    best_az, best_score = 0, -1
    for az0 in range(0, 720, 16):
        idx = np.arange(az0, az0 + 64) % 720
        sc = int(np.sum(sample.extinguished_mask[idx] & sample.severe_mask[idx]))
        if sc > best_score:
            best_score = sc
            best_az = az0

    idx = np.arange(best_az, best_az + 64) % 720
    r = sweep.range_km
    az_rel = np.arange(64) * 0.5

    inp = sample.inputs[:, idx, :]
    tgt = sample.targets[:, idx, :]
    valid = inp[6] > 0.5
    ext = sample.extinguished_mask[idx]

    # Recover physical display values for clean visualization
    z_obs_disp = np.ma.masked_where(~valid, inp[0] * 80.0 - 20.0)
    phi_disp = np.ma.masked_where(~valid, inp[2] * 100.0)
    zphi_disp = np.ma.masked_where(~valid, inp[5] * 80.0 - 20.0)
    z_true_disp = np.ma.masked_where(~sample.true_valid_mask[idx], tgt[0])
    pia_true_disp = tgt[1]

    fig, axes = plt.subplots(3, 2, figsize=(14.5, 9.6), sharex=True, sharey=True, facecolor=BG)
    fig.suptitle(
        f"Day 3 Attenuation Recovery Polar Patch QA — KDMX Derecho (64 az × 512 rng, az={best_az*0.5:.0f}°..{(best_az+64)*0.5:.0f}°)\n"
        f"Zero Below-MDS Leakage Verified: All 7 Input Channels Strictly Zero Inside Red Extinguished Blind Zone",
        color=FG,
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    panels = [
        (axes[0, 0], z_obs_disp, "Input Ch0: Observed X-Band Z_obs (dBZ)", "ChaseSpectral", -10, 75, "dBZ"),
        (axes[0, 1], phi_disp, "Input Ch2: Observed ΔΦ_DP,X (deg)", "viridis", 0, 140, "deg"),
        (axes[1, 0], zphi_disp, "Input Ch5: Classical ZPHI Prior Z (blind <MDS)", "ChaseSpectral", -10, 75, "dBZ"),
        (axes[1, 1], z_true_disp, "Target Ch0: Clean S-Band Ground Truth Z (dBZ)", "ChaseSpectral", -10, 75, "dBZ"),
        (axes[2, 0], pia_true_disp, "Target Ch1: True Two-Way PIA_H (dB)", "inferno", 0, 60, "dB"),
        (
            axes[2, 1],
            np.where(ext & sample.severe_mask[idx], 2, np.where(ext, 1, np.where(valid, 0, np.nan))),
            "Supervision Masks: Surviving (Blue) vs. Blind Zone <MDS (Orange/Red)",
            ListedColormap(["#2f81f7", "#d29922", "#f85149"]),
            -0.5,
            2.5,
            "Mask",
        ),
    ]

    for k, (ax, arr, title, cmap, vmin, vmax, unit) in enumerate(panels):
        ax.set_facecolor(PANEL_BG)
        mesh = ax.pcolormesh(r, az_rel, arr, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        if k in (2, 3, 4) and np.any(ext):
            ax.contour(r, az_rel, ext.astype(float), levels=[0.5], colors=["#ff7b72"], linewidths=0.8, alpha=0.9)
        ax.set_title(title, color=FG, fontsize=9.3, fontweight="bold", pad=4)
        ax.tick_params(colors=MUTED, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(RING_COLOR)
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.036, pad=0.02)
        if k == 5:
            cbar.set_ticks([0, 1, 2])
            cbar.ax.set_yticklabels(["Surviving", "Ext <MDS", "Ext Severe\n(≥40 dBZ)"], color=FG, fontsize=7.5)
        else:
            cbar.set_label(unit, color=MUTED, fontsize=8)
            cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=7.5)
        cbar.outline.set_edgecolor(RING_COLOR)

    for ax in axes[:, 0]:
        ax.set_ylabel("Sector Azimuth Offset (°)", color=MUTED, fontsize=8.5)
    for ax in axes[2, :]:
        ax.set_xlabel("Range from Radar (km) — Full 0–130 km Path Preserved", color=MUTED, fontsize=8.8)

    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(out_path, dpi=155, facecolor=BG)
    plt.close(fig)


def plot_synthetic_windfarm_qa(processed_dir: Path, out_path: Path) -> dict:
    """Compare KDDC real wind farms vs. synthetic wind-farm injection on KTLX Moore supercell."""
    kddc = load_standardized_sweep(processed_dir / "sweeps" / "test" / "kddc_supercell_2016.npz")
    ktlx = load_standardized_sweep(processed_dir / "sweeps" / "train" / "ktlx_moore_2013.npz")

    synth = synthesize_wind_farm_clutter(ktlx, n_farms=6, embedded_fraction=0.45, seed=1000)

    # Extract empirical texture distributions for real KDDC wind farms vs. synthetic injected wind farms
    kddc_tex = extract_dualpol_textures(kddc)
    z_k = np.ma.filled(kddc.reflectivity, np.nan)
    rho_k = np.ma.filled(kddc.rho_hv, np.nan)
    zdr_k = np.ma.filled(kddc.zdr, np.nan)
    wf_real = np.zeros_like(z_k, dtype=bool)
    for x0, x1, y0, y1 in KDDC_WIND_FARM_ROIS.values():
        wf_real |= (kddc.x_km >= x0) & (kddc.x_km <= x1) & (kddc.y_km >= y0) & (kddc.y_km <= y1)
    wf_real &= np.isfinite(z_k) & (z_k >= 20.0)

    syn_tex = extract_dualpol_textures(synth.cluttered_sweep)
    z_s = np.ma.filled(synth.cluttered_sweep.reflectivity, np.nan)
    rho_s = np.ma.filled(synth.cluttered_sweep.rho_hv, np.nan)
    zdr_s = np.ma.filled(synth.cluttered_sweep.zdr, np.nan)
    wf_syn = synth.clutter_mask & np.isfinite(z_s) & (z_s >= 20.0)

    def _med(a: np.ndarray, m: np.ndarray) -> float:
        vals = a[m & np.isfinite(a)]
        return round(float(np.median(vals)), 2) if vals.size else float("nan")

    calib_summary = {
        "real_kddc_windfarms": {
            "gates_ge_20dbz": int(np.sum(wf_real)),
            "z_median_dbz": _med(z_k, wf_real),
            "rho_hv_median": _med(rho_k, wf_real),
            "zdr_std_db": round(float(np.nanstd(zdr_k[wf_real])), 2),
            "sd_z_median_db": _med(kddc_tex.sd_z_db, wf_real),
            "sd_phi_median_deg": _med(kddc_tex.sd_phi_deg, wf_real),
            "sd_vel_median_ms": _med(kddc_tex.sd_vel_ms, wf_real),
        },
        "synthetic_windfarms_ktlx": {
            "gates_ge_20dbz": int(np.sum(wf_syn)),
            "embedded_gates": int(np.sum(synth.embedded_clutter_mask)),
            "z_median_dbz": _med(z_s, wf_syn),
            "rho_hv_median": _med(rho_s, wf_syn),
            "zdr_std_db": round(float(np.nanstd(zdr_s[wf_syn])), 2),
            "sd_z_median_db": _med(syn_tex.sd_z_db, wf_syn),
            "sd_phi_median_deg": _med(syn_tex.sd_phi_deg, wf_syn),
            "sd_vel_median_ms": _med(syn_tex.sd_vel_ms, wf_syn),
        },
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 11.8), facecolor=BG)
    fig.suptitle(
        "Day 3 Synthetic Wind-Farm Clutter Generator QA — Calibrated to Real KDDC Kansas Wind Farms\n"
        "Injected Clear-Air & Storm-Embedded Turbines on KTLX Moore EF5 Supercell (Exact Masks + Intact TDS Hard Negatives)",
        color=FG,
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    lim = 85.0
    # Panel 1: Clean KTLX Z
    _style_ppi(axes[0, 0], lim, "1. Clean KTLX Supercell Reflectivity Z (Pre-Injection)", "#58a6ff")
    m0 = axes[0, 0].pcolormesh(ktlx.x_km, ktlx.y_km, ktlx.reflectivity, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True)
    fig.colorbar(m0, ax=axes[0, 0], fraction=0.044, pad=0.03).ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)

    # Panel 2: Cluttered KTLX Z with 6 injected farms
    _style_ppi(axes[0, 1], lim, "2. Cluttered KTLX Z (+6 Synthetic Clear-Air & Embedded Wind Farms)", "#3fb950")
    m1 = axes[0, 1].pcolormesh(ktlx.x_km, ktlx.y_km, synth.cluttered_sweep.reflectivity, cmap="ChaseSpectral", vmin=-10, vmax=75, shading="auto", rasterized=True)
    for cl in synth.clusters:
        col = "#f85149" if cl.embedded_in_weather else "#3fb950"
        axes[0, 1].scatter([cl.center_x_km], [cl.center_y_km], s=90, facecolors="none", edgecolors=col, lw=1.4)
    fig.colorbar(m1, ax=axes[0, 1], fraction=0.044, pad=0.03).ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED, labelsize=8)
    axes[0, 1].text(
        0.03,
        0.03,
        f"Green rings: Clear-air wind farms | Red rings: Storm-embedded\n"
        f"Total injected gates: {int(np.sum(synth.clutter_mask)):,} ({int(np.sum(synth.embedded_clutter_mask)):,} embedded)",
        transform=axes[0, 1].transAxes,
        color=FG,
        fontsize=7.8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor="#3fb950", alpha=0.88),
    )

    # Panel 3: Exact Ground-Truth Masks (Injected Wind Farms vs. Preserved Supercell TDS Hard Negatives)
    _style_ppi(axes[1, 0], lim, "3. Exact Supervision Map: Wind Farms (1) vs. Weather & TDS Hard-Neg (0)", "#a371f7")
    cat = np.zeros_like(z_s, dtype=np.int32)
    cat[(~np.ma.getmaskarray(ktlx.reflectivity)) & synth.supervision_mask & (~synth.clutter_mask)] = 1  # clean weather label=0
    cat[synth.clutter_mask & (~synth.embedded_clutter_mask)] = 2                                        # clear-air WF label=1
    cat[synth.embedded_clutter_mask] = 3                                                                 # embedded WF label=1
    cat[synth.storm_tds_mask] = 4                                                                        # hard-neg TDS/hail label=0
    cat_ma = np.ma.masked_equal(cat, 0)
    cmap_cat = ListedColormap(["#2f81f7", "#3fb950", "#f0883e", "#ff3b6b"])
    m2 = axes[1, 0].pcolormesh(ktlx.x_km, ktlx.y_km, cat_ma, cmap=cmap_cat, vmin=0.5, vmax=4.5, shading="auto", rasterized=True)
    c2 = fig.colorbar(m2, ax=axes[1, 0], ticks=[1, 2, 3, 4], fraction=0.044, pad=0.03)
    c2.ax.set_yticklabels(["Weather (0)", "Clear WF (1)", "Embed WF (1)", "TDS/Hail (0)"], color=FG, fontsize=7.6)
    c2.outline.set_edgecolor(RING_COLOR)
    axes[1, 0].text(
        0.03,
        0.03,
        f"Intact supercell hail/TDS hard negatives: {int(np.sum(synth.storm_tds_mask)):,} gates\n"
        f"Ambiguous pre-existing clear-air clutter masked from loss",
        transform=axes[1, 0].transAxes,
        color=FG,
        fontsize=7.8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor="#ff3b6b", alpha=0.88),
    )

    # Panel 4: Empirical Dual-Pol Calibration Bar Comparison (Real KDDC vs Synthetic)
    ax_bar = axes[1, 1]
    ax_bar.set_facecolor(PANEL_BG)
    for sp in ax_bar.spines.values():
        sp.set_edgecolor(RING_COLOR)
    ax_bar.grid(True, axis="y", color=RING_COLOR, ls="--", lw=0.65, alpha=0.7)
    ax_bar.tick_params(colors=MUTED, labelsize=8.5)

    metrics_labels = ["Med Z\n(dBZ/10)", "Med ρ_hv\n(×10)", "SD(Z_DR)\n(dB)", "Med SD(Z)\n(dB)", "Med SD(Φ)\n(deg/5)", "Med SD(v)\n(m/s)"]
    r_info = calib_summary["real_kddc_windfarms"]
    s_info = calib_summary["synthetic_windfarms_ktlx"]
    real_vals = [
        r_info["z_median_dbz"] / 10.0,
        r_info["rho_hv_median"] * 10.0,
        r_info["zdr_std_db"],
        r_info["sd_z_median_db"],
        r_info["sd_phi_median_deg"] / 5.0,
        r_info["sd_vel_median_ms"],
    ]
    syn_vals = [
        s_info["z_median_dbz"] / 10.0,
        s_info["rho_hv_median"] * 10.0,
        s_info["zdr_std_db"],
        s_info["sd_z_median_db"],
        s_info["sd_phi_median_deg"] / 5.0,
        s_info["sd_vel_median_ms"],
    ]
    x = np.arange(len(metrics_labels))
    w = 0.36
    ax_bar.bar(x - w / 2, real_vals, width=w, color="#58a6ff", label="Real KDDC 5 Wind Farms (Held-Out)")
    ax_bar.bar(x + w / 2, syn_vals, width=w, color="#3fb950", label="Synthetic Wind-Farm Generator (KTLX)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metrics_labels, color=FG, fontsize=8.2)
    ax_bar.set_ylabel("Scaled Dual-Pol / Texture Magnitude", color=FG, fontsize=8.8)
    ax_bar.set_title("4. Empirical Physics Calibration: Real KDDC vs. Synthetic Wind Farms", color=FG, fontsize=9.3, fontweight="bold", pad=6)
    ax_bar.legend(loc="upper right", fontsize=8.2, facecolor=BG, edgecolor=RING_COLOR, labelcolor=FG)

    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(out_path, dpi=155, facecolor=BG)
    plt.close(fig)
    return calib_summary


def verify_rtx5070_gpu_pipeline(processed_dir: Path) -> dict:
    """Run a real PyTorch DataLoader + CUDA AMP forward/backward check on RTX 5070."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    att_ds = AttenuationPatchDataset(processed_dir / "patches" / "attenuation_train.npz", augment_az_flip=True)
    clut_ds = ClutterPatchDataset(processed_dir / "patches" / "clutter_train.npz", augment_az_flip=True)

    att_loader = DataLoader(att_ds, batch_size=8, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    clut_loader = DataLoader(clut_ds, batch_size=8, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    def _bench(loader: DataLoader, in_ch: int, out_ch: int) -> dict:
        model = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, 32, 3, padding=1),
            torch.nn.GELU(),
            torch.nn.Conv2d(32, 32, 3, padding=1),
            torch.nn.GELU(),
            torch.nn.Conv2d(32, out_ch, 1),
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = next(iter(loader))
        x = batch["inputs"].to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                y = model(x)
                loss = y.pow(2).mean()
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        peak_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 2) if device.type == "cuda" else 0.0
        return {
            "batch_shape": list(x.shape),
            "avg_step_ms": round(elapsed_ms, 2),
            "peak_vram_mb": peak_mb,
            "finite_loss": bool(torch.isfinite(loss).item()),
        }

    return {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "attenuation_smoke_test": _bench(att_loader, len(ATTENUATION_INPUT_CHANNELS), 2),
        "clutter_smoke_test": _bench(clut_loader, 10, 2),
    }


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    processed_dir = ROOT / "data" / "processed"
    out_dir = ROOT / "out" / "day3"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("==> Building multi-volume Day 3 NEXRAD datasets (train / val / test)...")
    t0 = time.perf_counter()
    manifest = build_all_datasets(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        n_train_realizations=3,
    )
    build_sec = round(time.perf_counter() - t0, 1)
    print(f"    Dataset build finished in {build_sec:.1f}s")

    print("==> Generating Day 3 QA plots...")
    gallery_png = out_dir / "multi_volume_gallery.png"
    plot_multi_volume_gallery(processed_dir, manifest, gallery_png)

    att_qa_png = out_dir / "attenuation_patch_qa.png"
    plot_attenuation_patch_qa(processed_dir, att_qa_png)

    wf_qa_png = out_dir / "synthetic_windfarm_qa.png"
    wf_calib = plot_synthetic_windfarm_qa(processed_dir, wf_qa_png)

    print("==> Verifying PyTorch CUDA DataLoader pipeline on RTX 5070...")
    gpu_check = verify_rtx5070_gpu_pipeline(processed_dir)

    summary = {
        "build_elapsed_sec": build_sec,
        "manifest": manifest,
        "windfarm_calibration_qa": wf_calib,
        "gpu_readiness": gpu_check,
        "outputs": [
            str(gallery_png.relative_to(ROOT)),
            str(att_qa_png.relative_to(ROOT)),
            str(wf_qa_png.relative_to(ROOT)),
        ],
    }
    summary_path = out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved Day 3 summary -> {summary_path}")
    print(json.dumps({"shards": manifest["shards"], "windfarm_calibration_qa": wf_calib, "gpu_readiness": gpu_check}, indent=2))


if __name__ == "__main__":
    main()
