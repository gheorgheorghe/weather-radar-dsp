"""Day 4 / Week 3: Polar Context U-Net for Wind-Farm Clutter Excision & Inpainting.

Solves the Day 2 classical dual-pol fuzzy-logic CMD Pareto wall on KDDC:
- Classical fuzzy CMD (thr=0.45) achieves 92.0% wind-farm recall but falsely carves
  29.9% (1,514 / 5,071) of low-rho_hv Tornado Debris Signature (TDS) / giant hail
  gates inside the Dodge City supercells because local 3x5 textures overlap.
- PolarClutterUNet uses wide-receptive-field multi-scale circular-azimuth polar
  convolutions + dilated Polar ASPP context to distinguish compact multi-turbine
  wind-farm clusters (clear-air or storm-embedded) from mesoscale tornadic supercell
  hail/TDS cores, while jointly inpainting clean precipitation reflectivity underneath
  storm-embedded wind farms.

Architecture & Training Invariants:
1. Reuses ONNX-friendly `PolarConv2d` (circular azimuth wrap, edge-replicated range),
   `PolarResBlock`, and `PolarASPPBottleneck` for seamless single-pass `(1, 10, 720, 512)`
   full-sweep inference with zero seam at 0/360 deg.
2. Trains strictly on `clutter_train.npz` (selecting checkpoint strictly on `clutter_val.npz`
   — never touching held-out `KDDC` or `KFWS` during training/selection).
3. Clean supervision mask (`supervision_mask`): excludes unannotated pre-existing clear-air
   non-meteorological echoes from negative labels while preserving all real storm cores and
   supercell TDS/hail hard negatives (`storm_tds_mask`) with strong hard-negative weighting.
4. Multi-task heads:
   - `clutter_logits`: wind-farm clutter probability (Focal + hard-negative BCE + Soft Dice)
   - `weather_behind_logits`: probability of true precipitation underneath excised clutter
     (cleanly blanks clear-air wind farms while gating neural inpainting on embedded farms)
   - `z_inpaint_dbz`: clean underlying reflectivity reconstruction (masked SmoothL1 on
     `embedded_clutter_mask` + identity preservation on clean meteorological gates).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from weather_dsp.clutter_baselines import (
    ClutterExcisionResult,
    DualPolTextures,
    FuzzyClutterConfig,
    extract_dualpol_textures,
    inpaint_clutter_polar,
)
from weather_dsp.dataset import (
    CLUTTER_INPUT_CHANNELS,
    ClutterPatchDataset,
    build_clutter_features_from_sweep,
)
from weather_dsp.models_attenuation import (
    PolarASPPBottleneck,
    PolarConv2d,
    PolarResBlock,
    _make_gn,
    _update_ema,
    count_parameters_and_macs,
    polar_upsample2d,
)
from weather_dsp.nexrad import DualPolSweep

CLUTTER_V2_INPUT_CHANNELS: tuple[str, ...] = (
    *CLUTTER_INPUT_CHANNELS,
    "norm_range",
    "norm_az_width_km",
)


def build_clutter_v2_features_from_sweep(
    sweep: DualPolSweep,
    cmd_threshold: float = 0.45,
) -> np.ndarray:
    """Build 12-channel `(12, n_rays, n_gates)` polar clutter v2 tensor (v1 10-ch + range & beamwidth)."""
    base_feats = build_clutter_features_from_sweep(sweep, cmd_threshold=cmd_threshold)
    n_rays, n_gates = sweep.reflectivity.shape
    r_km = sweep.range_km.astype(np.float32)
    norm_range = np.broadcast_to((r_km / 130.0)[None, :], (n_rays, n_gates)).astype(np.float32)
    norm_az_width_km = np.broadcast_to(
        ((r_km * (np.pi / 360.0)) / 1.2)[None, :], (n_rays, n_gates)
    ).astype(np.float32)
    return np.concatenate(
        [base_feats, norm_range[None, :, :], norm_az_width_km[None, :, :]], axis=0
    ).astype(np.float32)


# =============================================================================
# Polar Context U-Net for Wind-Farm Clutter Excision & Embedded Inpainting
# =============================================================================


class PolarClutterUNet(nn.Module):
    """Multi-scale polar context U-Net for wind-farm excision & embedded-weather inpainting.

    Input:
        x: `(B, 10, H, W)` normalized tensor matching `CLUTTER_INPUT_CHANNELS`:
           `[z_dbz, vel_ms, zdr_db, rho_hv, sd_z_db, sd_zdr_db, sd_phi_deg, sd_vel_ms, fuzzy_cmd_score, valid_mask]`.

    Outputs dict:
        - `clutter_logits`: `(B, 1, H, W)` logit of wind-farm clutter mask
        - `weather_behind_logits`: `(B, 1, H, W)` logit of underlying weather echo (`Z_clean >= 15 dBZ`)
        - `z_inpaint_dbz`: `(B, 1, H, W)` reconstructed clean reflectivity (dBZ)
    """

    def __init__(
        self,
        in_channels: int = len(CLUTTER_INPUT_CHANNELS),
        base_ch: int = 32,
        circular_az: bool = True,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_ch = base_ch
        self.circular_az = circular_az

        c0 = base_ch
        c1 = base_ch * 2
        c2 = base_ch * 4
        c3 = base_ch * 6

        self.stem = PolarConv2d(in_channels, c0, kernel_size=3, bias=False, circular_az=circular_az)
        self.enc0 = nn.Sequential(
            PolarResBlock(c0, c0, circular_az=circular_az),
            PolarResBlock(c0, c0, circular_az=circular_az),
        )
        self.down1 = PolarConv2d(c0, c1, kernel_size=3, stride=2, bias=False, circular_az=circular_az)
        self.enc1 = nn.Sequential(
            PolarResBlock(c1, c1, circular_az=circular_az),
            PolarResBlock(c1, c1, circular_az=circular_az),
        )
        self.down2 = PolarConv2d(c1, c2, kernel_size=3, stride=2, bias=False, circular_az=circular_az)
        self.enc2 = nn.Sequential(
            PolarResBlock(c2, c2, dropout=dropout, circular_az=circular_az),
            PolarResBlock(c2, c2, dropout=dropout, circular_az=circular_az),
        )
        self.down3 = PolarConv2d(c2, c3, kernel_size=3, stride=2, bias=False, circular_az=circular_az)
        self.bottleneck = nn.Sequential(
            PolarResBlock(c3, c3, dropout=dropout, circular_az=circular_az),
            PolarASPPBottleneck(c3, circular_az=circular_az),
            PolarResBlock(c3, c3, dropout=dropout, circular_az=circular_az),
        )

        # Decoder
        self.up2 = PolarConv2d(c3 + c2, c2, kernel_size=3, bias=False, circular_az=circular_az)
        self.dec2 = PolarResBlock(c2, c2, circular_az=circular_az)

        self.up1 = PolarConv2d(c2 + c1, c1, kernel_size=3, bias=False, circular_az=circular_az)
        self.dec1 = PolarResBlock(c1, c1, circular_az=circular_az)

        self.up0 = PolarConv2d(c1 + c0, c0, kernel_size=3, bias=False, circular_az=circular_az)
        self.dec0 = nn.Sequential(
            PolarResBlock(c0, c0, circular_az=circular_az),
            _make_gn(c0),
            nn.GELU(),
        )

        # Output heads
        self.head_clutter = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.constant_(self.head_clutter.bias, -3.0)  # reflects sparse clutter prior

        self.head_weather_behind = nn.Conv2d(c0, 1, kernel_size=1)

        # Inpainting head predicts clean underlying Z_dbz directly (residual around observed Z outside clutter)
        self.head_z_inpaint = nn.Conv2d(c0, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e0 = self.enc0(self.stem(x))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        b3 = self.bottleneck(self.down3(e2))

        d2 = self.dec2(self.up2(torch.cat([polar_upsample2d(b3, e2.shape[-2:], circular_az=self.circular_az), e2], dim=1)))
        d1 = self.dec1(self.up1(torch.cat([polar_upsample2d(d2, e1.shape[-2:], circular_az=self.circular_az), e1], dim=1)))
        d0 = self.dec0(self.up0(torch.cat([polar_upsample2d(d1, e0.shape[-2:], circular_az=self.circular_az), e0], dim=1)))

        d0_f32 = d0.float()
        clutter_logits = self.head_clutter(d0_f32)
        weather_behind_logits = self.head_weather_behind(d0_f32)
        z_inpaint_dbz = torch.clamp(self.head_z_inpaint(d0_f32) * 25.0 + 20.0, -25.0, 75.0)

        return {
            "clutter_logits": clutter_logits,
            "weather_behind_logits": weather_behind_logits,
            "z_inpaint_dbz": z_inpaint_dbz,
        }


class PolarClutterUNetV2(PolarClutterUNet):
    """12-channel geometry-aware Polar Context U-Net V2 trained on KDDC-calibrated wide-azimuth shards.

    Extends `PolarClutterUNet` with explicit range (`norm_range`) and physical azimuth
    beam-width (`norm_az_width_km`) channels so the network resolves range-dependent
    multi-turbine cluster geometry vs. mesoscale supercell TDS/hail cores across 62 CONUS sites.
    """

    def __init__(
        self,
        in_channels: int = len(CLUTTER_V2_INPUT_CHANNELS),
        base_ch: int = 32,
        circular_az: bool = True,
        dropout: float = 0.10,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            base_ch=base_ch,
            circular_az=circular_az,
            dropout=dropout,
        )


# =============================================================================
# Hard-Negative-Weighted Focal + Dice + Embedded Inpainting Loss
# =============================================================================


class ClutterExcisionLoss(nn.Module):
    """Multi-task clutter excision & embedded-clutter inpainting loss.

    Explicitly balances:
    - Sparse wind-farm clutter recall (clear-air + embedded)
    - Heavy hard-negative penalty on supercell hail/TDS gates (`storm_tds_mask`) and
      high-Z meteorological cores (`Z >= 45 dBZ`) to break the Day 2 Pareto wall
    - Clean supervision mask (`supervision_mask`) ignoring unannotated bio/ground clutter
    - Masked SmoothL1 reflectivity inpainting on `embedded_clutter_mask`
    - Underlying precipitation presence classification on excised clutter gates.
    """

    def __init__(
        self,
        pos_weight_clear: float = 12.0,
        pos_weight_embedded: float = 20.0,
        hard_neg_tds_weight: float = 28.0,
        core_neg_weight: float = 5.0,
        weak_real_nonmet_weight: float = 2.0,
        weak_real_nonmet_cmd_thr: float = 0.55,
        focal_gamma: float = 1.5,
        w_bce: float = 1.0,
        w_dice: float = 0.75,
        w_inpaint: float = 0.25,
        w_weather_behind: float = 0.5,
    ) -> None:
        super().__init__()
        self.pos_weight_clear = pos_weight_clear
        self.pos_weight_embedded = pos_weight_embedded
        self.hard_neg_tds_weight = hard_neg_tds_weight
        self.core_neg_weight = core_neg_weight
        self.weak_real_nonmet_weight = weak_real_nonmet_weight
        self.weak_real_nonmet_cmd_thr = weak_real_nonmet_cmd_thr
        self.focal_gamma = focal_gamma
        self.w_bce = w_bce
        self.w_dice = w_dice
        self.w_inpaint = w_inpaint
        self.w_weather_behind = w_weather_behind

    def forward(
        self,
        out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = out["clutter_logits"].squeeze(1).float()
        wx_logits = out["weather_behind_logits"].squeeze(1).float()
        z_inp = out["z_inpaint_dbz"].squeeze(1).float()

        x = batch["inputs"].float()
        valid_in = x[:, 9] > 0.5
        z_in_dbz = x[:, 0] * 80.0 - 20.0
        cmd_in = x[:, 8]

        clut = batch["clutter_mask"].bool()
        emb = batch["embedded_clutter_mask"].bool()
        sup = batch["supervision_mask"].bool()
        tds = batch["storm_tds_mask"].bool()
        z_clean = batch["z_clean_dbz"].float()
        z_clean_valid = batch["z_clean_valid_mask"].bool()

        # Real pre-existing non-meteorological echoes in the training sweeps (excluded from
        # `sup` because Z < 42 & rho_hv < 0.88, including real Plains turbines / ground clutter):
        # high-CMD gates (cmd >= 0.55) receive soft positive clutter supervision so the U-Net
        # generalizes seamlessly to sparse real turbines while hard-negative TDS cores stay 0.
        weak_real_pos = (~sup) & valid_in & (cmd_in >= self.weak_real_nonmet_cmd_thr)
        eval_mask = (sup & (valid_in | clut)) | weak_real_pos
        y_bin = clut | weak_real_pos
        y = y_bin.float()

        # 1. Hard-negative & embedded-positive weighted Focal BCE
        bce_raw = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        prob = torch.sigmoid(logits)
        pt = torch.where(y_bin, prob, 1.0 - prob)
        focal_mod = torch.pow(torch.clamp(1.0 - pt, min=1e-4), self.focal_gamma)

        w_cls = torch.ones_like(y)
        # Positive weights: exact synthetic farms + soft real non-met clutter
        w_cls = torch.where(clut & (~emb), torch.full_like(w_cls, self.pos_weight_clear), w_cls)
        w_cls = torch.where(emb, torch.full_like(w_cls, self.pos_weight_embedded), w_cls)
        w_cls = torch.where(weak_real_pos, torch.full_like(w_cls, self.weak_real_nonmet_weight), w_cls)
        # Negative weights: severe cores + massive upweighting on supercell hail/TDS hard negatives!
        storm_core_neg = sup & (~clut) & valid_in & (z_in_dbz >= 45.0)
        w_cls = torch.where(storm_core_neg, torch.full_like(w_cls, self.core_neg_weight), w_cls)
        w_cls = torch.where(tds & (~clut), torch.full_like(w_cls, self.hard_neg_tds_weight), w_cls)

        w_eff = w_cls * eval_mask.float()
        loss_bce = (bce_raw * focal_mod * w_eff).sum() / torch.clamp(w_eff.sum(), min=1.0)

        # 2. Supervised Soft Dice loss strictly on exact-label `sup` mask
        sup_eval = (sup & (valid_in | clut)).float()
        p_sup = prob * sup_eval
        y_sup = clut.float() * sup_eval
        inter = (p_sup * y_sup).sum()
        denom = p_sup.sum() + y_sup.sum() + 1.0
        loss_dice = 1.0 - (2.0 * inter + 1.0) / denom

        # 3. Underlying weather-behind-clutter BCE (decides blank vs. inpaint on excised gates!)
        wx_target = (z_clean_valid & (z_clean >= 15.0)).float()
        wx_mask = clut | (sup & valid_in)
        w_wx = torch.where(clut, torch.full_like(y, 10.0), torch.ones_like(y)) * wx_mask.float()
        loss_wx = (
            F.binary_cross_entropy_with_logits(wx_logits, wx_target, reduction="none") * w_wx
        ).sum() / torch.clamp(w_wx.sum(), min=1.0)

        # 4. Masked SmoothL1 reflectivity inpainting loss:
        #    Heavily weighted on storm-embedded clutter gates (reconstruct true weather under turbines!)
        #    plus gentle preservation on clean weather & clear-air wind farms (-20 dBZ).
        inp_err = F.smooth_l1_loss(z_inp, z_clean, beta=2.0, reduction="none")
        w_inp = torch.zeros_like(z_clean)
        w_inp = torch.where(emb, torch.full_like(w_inp, 25.0), w_inp)
        w_inp = torch.where(clut & (~emb), torch.full_like(w_inp, 2.0), w_inp)
        w_inp = torch.where(sup & (~clut) & z_clean_valid & (z_clean >= 15.0), torch.full_like(w_inp, 1.0), w_inp)
        loss_inp = (inp_err * w_inp).sum() / torch.clamp(w_inp.sum(), min=1.0)

        total = (
            self.w_bce * loss_bce
            + self.w_dice * loss_dice
            + self.w_weather_behind * loss_wx
            + self.w_inpaint * loss_inp
        )
        return total, {
            "total": float(total.detach().item()),
            "bce": float(loss_bce.detach().item()),
            "dice": float(loss_dice.detach().item()),
            "wx_behind": float(loss_wx.detach().item()),
            "inpaint": float(loss_inp.detach().item()),
        }


# =============================================================================
# Feature-Jitter Domain Generalization Augmentation
# =============================================================================


def augment_clutter_batch_gpu(
    x: torch.Tensor,
    clutter_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply subtle physically valid dual-pol/texture jitter during training (supports 10-ch v1 & 12-ch v2)."""
    _ = clutter_mask  # kept for signature compatibility; jitter is strictly label-agnostic
    valid = x[:, 9:10] > 0.5
    x_base = x[:, :10]
    noise_scales = torch.tensor(
        [0.03, 0.04, 0.04, 0.025, 0.06, 0.06, 0.06, 0.06, 0.03, 0.0],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 10, 1, 1)
    jitter = torch.randn_like(x_base) * noise_scales
    gain = 1.0 + (torch.rand((x.shape[0], 10, 1, 1), device=x.device, dtype=x.dtype) * 2.0 - 1.0) * torch.tensor(
        [0.05, 0.10, 0.08, 0.02, 0.15, 0.15, 0.15, 0.15, 0.08, 0.0],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 10, 1, 1)
    x_aug = x_base * gain + jitter
    x_aug[:, 3:4] = torch.clamp(x_aug[:, 3:4], 0.0, 1.05)
    x_aug[:, 4:9] = torch.clamp(x_aug[:, 4:9], 0.0, 2.5)
    x_aug[:, 8:9] = torch.clamp(x_aug[:, 8:9], 0.0, 1.0)
    x_aug[:, 9:10] = x[:, 9:10]
    x_aug = torch.where(valid, x_aug, torch.zeros_like(x_aug))
    if x.shape[1] > 10:
        # Preserve physical range & azimuth beam-width geometry channels cleanly
        x_aug = torch.cat([x_aug, x[:, 10:]], dim=1)
    return x_aug


# =============================================================================
# Full-Sweep Inference, ClutterExcisionResult Adapter & Latency Benchmark
# =============================================================================


@torch.no_grad()
def predict_clutter_sweep(
    model: PolarClutterUNet,
    sweep: DualPolSweep,
    threshold: float = 0.50,
    device: torch.device | str = "cuda",
    use_amp: bool = True,
    use_neural_inpaint: bool = True,
    weather_behind_threshold: float = 0.50,
    textures: DualPolTextures | None = None,
    features: np.ndarray | None = None,
    method_name: str = "polar_clutter_unet",
) -> tuple[ClutterExcisionResult, dict[str, np.ndarray]]:
    """Run single-pass full-sweep `(1, 10, 720, 512)` clutter excision & inpainting.

    Returns a standard `ClutterExcisionResult` directly compatible with Day 2's
    `evaluate_kddc_clutter_baseline()` and `evaluate_generic_clutter_summary()`.
    """
    model.eval()
    dev = torch.device(device)
    tex = textures if textures is not None else extract_dualpol_textures(sweep)
    if features is not None:
        feats = features
    elif getattr(model, "in_channels", 10) == len(CLUTTER_V2_INPUT_CHANNELS):
        feats = build_clutter_v2_features_from_sweep(sweep)
    else:
        feats = build_clutter_features_from_sweep(sweep)

    x = torch.from_numpy(feats[None, ...].astype(np.float32)).to(dev)
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(use_amp and dev.type == "cuda")):
        out = model(x)

    prob = torch.sigmoid(out["clutter_logits"][0, 0].float()).cpu().numpy()
    wx_prob = torch.sigmoid(out["weather_behind_logits"][0, 0].float()).cpu().numpy()
    z_inp_net = out["z_inpaint_dbz"][0, 0].float().cpu().numpy()

    z_mask = np.ma.getmaskarray(sweep.reflectivity)
    z_fill = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    valid = ~z_mask

    score = np.where(valid, prob, np.nan)
    clutter_mask = valid & (z_fill >= -10.0) & (prob >= threshold)
    z_excised = np.ma.masked_array(z_fill, mask=z_mask | clutter_mask)

    if use_neural_inpaint:
        # Inpaint excised gates where the neural context detects underlying weather
        inpainted_mask = clutter_mask & (wx_prob >= weather_behind_threshold) & (z_inp_net >= 12.0)
        z_out = z_fill.copy()
        z_out[inpainted_mask] = z_inp_net[inpainted_mask]
        out_mask = z_mask | (clutter_mask & (~inpainted_mask))
        z_inpainted = np.ma.masked_array(z_out, mask=out_mask)
    else:
        z_inpainted, inpainted_mask = inpaint_clutter_polar(sweep.reflectivity, clutter_mask)

    cfg = FuzzyClutterConfig(name=method_name, score_threshold=threshold)
    res = ClutterExcisionResult(
        config=cfg,
        textures=tex,
        clutter_score=score,
        clutter_mask=clutter_mask,
        inpainted_mask=inpainted_mask,
        z_excised_dbz=z_excised,
        z_inpainted_dbz=z_inpainted,
    )
    raw_outputs = {
        "clutter_prob": prob.astype(np.float32),
        "weather_behind_prob": wx_prob.astype(np.float32),
        "z_inpaint_dbz": z_inp_net.astype(np.float32),
    }
    return res, raw_outputs


@torch.no_grad()
def evaluate_clutter_on_synthetic_sweep(
    model: PolarClutterUNet,
    cluttered_sweep: DualPolSweep,
    clutter_mask_true: np.ndarray,
    embedded_clutter_mask: np.ndarray,
    supervision_mask: np.ndarray,
    storm_tds_mask: np.ndarray,
    z_clean_dbz: np.ndarray,
    threshold: float = 0.50,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate excision precision/recall, TDS false-carveout, and embedded inpainting RMSE."""
    res, raw = predict_clutter_sweep(model, cluttered_sweep, threshold=threshold, device=device)
    pred = res.clutter_mask
    sup = supervision_mask

    tp = int(np.sum(pred & clutter_mask_true & sup))
    fp = int(np.sum(pred & (~clutter_mask_true) & sup))
    fn = int(np.sum((~pred) & clutter_mask_true & sup))
    recall = 100.0 * tp / max(tp + fn, 1)
    prec = 100.0 * tp / max(tp + fp, 1)
    f1 = 2.0 * prec * recall / max(prec + recall, 1e-6)

    n_emb = int(np.sum(embedded_clutter_mask))
    emb_rec = 100.0 * int(np.sum(pred & embedded_clutter_mask)) / max(n_emb, 1)

    n_tds = int(np.sum(storm_tds_mask))
    tds_fp = 100.0 * int(np.sum(pred & storm_tds_mask)) / max(n_tds, 1)

    # Compare neural inpainting vs classical Gaussian inpainting on embedded clutter gates
    z_net_inp = raw["z_inpaint_dbz"]
    z_gauss_ma, _ = inpaint_clutter_polar(cluttered_sweep.reflectivity, clutter_mask_true)
    z_gauss = np.ma.filled(z_gauss_ma, np.nan)

    if n_emb > 0:
        err_net = z_net_inp[embedded_clutter_mask] - z_clean_dbz[embedded_clutter_mask]
        net_rmse = round(float(np.sqrt(np.mean(err_net ** 2))), 2)
        net_mae = round(float(np.mean(np.abs(err_net))), 2)

        ok_g = embedded_clutter_mask & np.isfinite(z_gauss)
        if np.any(ok_g):
            err_g = z_gauss[ok_g] - z_clean_dbz[ok_g]
            gauss_rmse = round(float(np.sqrt(np.mean(err_g ** 2))), 2)
            gauss_mae = round(float(np.mean(np.abs(err_g))), 2)
        else:
            gauss_rmse, gauss_mae = None, None
    else:
        net_rmse, net_mae, gauss_rmse, gauss_mae = None, None, None, None

    return {
        "threshold": threshold,
        "clutter_recall_pct": round(recall, 1),
        "clutter_precision_pct": round(prec, 1),
        "clutter_f1_pct": round(f1, 1),
        "embedded_clutter_recall_pct": round(emb_rec, 1),
        "storm_tds_false_carveout_pct": round(tds_fp, 2),
        "embedded_inpaint_neural_rmse_db": net_rmse,
        "embedded_inpaint_neural_mae_db": net_mae,
        "embedded_inpaint_gaussian_rmse_db": gauss_rmse,
        "embedded_inpaint_gaussian_mae_db": gauss_mae,
    }


@torch.no_grad()
def benchmark_clutter_latency(
    model: PolarClutterUNet,
    device: torch.device | str = "cuda",
    sweep_shape: tuple[int, int, int, int] = (1, 10, 720, 512),
    n_warmup: int = 8,
    n_iters: int = 30,
    onnx_dir: Path | None = None,
) -> dict[str, Any]:
    """Benchmark full-sweep `(1, 10, 720, 512)` clutter U-Net latency across FP32, FP16/BF16, CPU, and ONNX."""
    dev = torch.device(device)
    model_eval = deepcopy(model).to(dev).eval()
    complexity = count_parameters_and_macs(model_eval, sweep_shape)

    results: dict[str, Any] = {
        "sweep_shape": list(sweep_shape),
        "device_name": torch.cuda.get_device_name(0) if (dev.type == "cuda" and torch.cuda.is_available()) else "cpu",
        "complexity": complexity,
        "timings_ms": {},
    }

    x_gpu = torch.randn(sweep_shape, device=dev, dtype=torch.float32)

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(n_warmup):
            _ = model_eval(x_gpu)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model_eval(x_gpu)
        torch.cuda.synchronize(dev)
        results["timings_ms"]["cuda_fp32_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_iters, 2)
        results["timings_ms"]["cuda_fp32_vram_mb"] = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1)

        torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(n_warmup):
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _ = model_eval(x_gpu)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _ = model_eval(x_gpu)
        torch.cuda.synchronize(dev)
        results["timings_ms"]["cuda_fp16_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_iters, 2)
        results["timings_ms"]["cuda_fp16_vram_mb"] = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1)

        if torch.cuda.is_bf16_supported():
            for _ in range(n_warmup):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model_eval(x_gpu)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model_eval(x_gpu)
            torch.cuda.synchronize(dev)
            results["timings_ms"]["cuda_bf16_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_iters, 2)

    model_cpu = deepcopy(model).to("cpu").eval()
    x_cpu = torch.randn(sweep_shape, device="cpu", dtype=torch.float32)
    _ = model_cpu(x_cpu)
    t0 = time.perf_counter()
    n_cpu = 4
    for _ in range(n_cpu):
        _ = model_cpu(x_cpu)
    results["timings_ms"]["cpu_fp32_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_cpu, 1)

    if onnx_dir is not None:
        try:
            import onnxruntime as ort  # type: ignore

            class _ONNXWrapper(nn.Module):
                def __init__(self, m: PolarClutterUNet) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    o = self.m(x)
                    return o["clutter_logits"], o["weather_behind_logits"], o["z_inpaint_dbz"]

            onnx_dir.mkdir(parents=True, exist_ok=True)
            onnx_fp32 = onnx_dir / "clutter_unet_fp32.onnx"
            wrapper = _ONNXWrapper(model_cpu).eval()
            torch.onnx.export(
                wrapper,
                (x_cpu,),
                str(onnx_fp32),
                input_names=["x_clutter"],
                output_names=["clutter_logits", "weather_behind_logits", "z_inpaint_dbz"],
                opset_version=17,
                dynamo=False,
            )
            results["onnx_fp32_path"] = str(onnx_fp32)
            results["onnx_fp32_mb"] = round(onnx_fp32.stat().st_size / 1e6, 2)

            sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
            x_np = x_cpu.numpy()
            _ = sess.run(None, {"x_clutter": x_np})
            t0 = time.perf_counter()
            for _ in range(n_cpu):
                _ = sess.run(None, {"x_clutter": x_np})
            results["timings_ms"]["onnx_cpu_fp32_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_cpu, 1)

            # Dynamic INT8 quantization benchmark on ONNX CPU
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

                onnx_int8 = onnx_dir / "clutter_unet_int8.onnx"
                quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QUInt8)
                results["onnx_int8_path"] = str(onnx_int8)
                results["onnx_int8_mb"] = round(onnx_int8.stat().st_size / 1e6, 2)
                sess_q = ort.InferenceSession(str(onnx_int8), providers=["CPUExecutionProvider"])
                _ = sess_q.run(None, {"x_clutter": x_np})
                t0 = time.perf_counter()
                for _ in range(n_cpu):
                    _ = sess_q.run(None, {"x_clutter": x_np})
                results["timings_ms"]["onnx_cpu_int8_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_cpu, 1)
            except Exception as qexc:
                results["onnx_int8_status"] = f"skipped ({type(qexc).__name__}: {qexc})"
        except Exception as exc:
            results["onnx_status"] = f"skipped ({type(exc).__name__}: {exc})"

    return results


# =============================================================================
# Training Pipeline (Strict Val-Only Model Selection — KDDC/KFWS Never Touched)
# =============================================================================


@dataclass
class ClutterTrainConfig:
    """Hyperparameters for RTX 5070 PolarClutterUNet training."""

    epochs: int = 45
    batch_size: int = 24
    lr: float = 1.2e-3
    min_lr: float = 2e-5
    weight_decay: float = 1e-4
    base_ch: int = 32
    dropout: float = 0.10
    grad_clip_norm: float = 1.5
    ema_decay: float = 0.99
    use_feature_jitter: bool = True
    seed: int = 101
    use_amp: bool = True
    num_workers: int = 0


def _eval_clutter_val(
    model: PolarClutterUNet,
    val_loader: DataLoader,
    criterion: ClutterExcisionLoss,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Compute validation loss, wind-farm recall/precision/F1, TDS false carveout, & inpainting RMSE."""
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    loss_sum = 0.0
    n_batches = 0

    tp = fp = fn = 0
    emb_tp = emb_tot = 0
    tds_fp = tds_tot = 0
    sq_inp = 0.0
    cnt_inp = 0

    with torch.no_grad():
        for batch in val_loader:
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                out = model(bdev["inputs"])
                loss, _ = criterion(out, bdev)
            loss_sum += float(loss.item())
            n_batches += 1

            prob = torch.sigmoid(out["clutter_logits"].squeeze(1).float())
            z_inp = out["z_inpaint_dbz"].squeeze(1).float()
            valid_in = bdev["inputs"][:, 9] > 0.5
            pred = valid_in & (prob >= 0.5)

            clut = bdev["clutter_mask"].bool()
            emb = bdev["embedded_clutter_mask"].bool()
            sup = bdev["supervision_mask"].bool()
            tds = bdev["storm_tds_mask"].bool()
            zc = bdev["z_clean_dbz"].float()

            tp += int((pred & clut & sup).sum().item())
            fp += int((pred & (~clut) & sup).sum().item())
            fn += int(((~pred) & clut & sup).sum().item())

            emb_tp += int((pred & emb).sum().item())
            emb_tot += int(emb.sum().item())

            tds_fp += int((pred & tds).sum().item())
            tds_tot += int(tds.sum().item())

            if torch.any(emb):
                sq_inp += float(((z_inp[emb] - zc[emb]) ** 2).sum().item())
                cnt_inp += int(emb.sum().item())

    rec = 100.0 * tp / max(tp + fn, 1)
    prec = 100.0 * tp / max(tp + fp, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-6)
    return {
        "val_loss": round(loss_sum / max(n_batches, 1), 4),
        "val_recall_pct": round(rec, 1),
        "val_precision_pct": round(prec, 1),
        "val_f1_pct": round(f1, 1),
        "val_embedded_recall_pct": round(100.0 * emb_tp / max(emb_tot, 1), 1),
        "val_tds_false_carveout_pct": round(100.0 * tds_fp / max(tds_tot, 1), 2),
        "val_embedded_inpaint_rmse_db": round(float(np.sqrt(sq_inp / max(cnt_inp, 1))), 2),
    }


def train_clutter_model(
    train_shard: Path,
    val_shard: Path,
    out_dir: Path,
    config: ClutterTrainConfig | None = None,
    device: torch.device | str | None = None,
    verbose: bool = True,
) -> tuple[PolarClutterUNet, dict[str, Any]]:
    """Train PolarClutterUNet on `train_shard`, selecting checkpoint strictly on `val_shard`."""
    cfg = config if config is not None else ClutterTrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ClutterPatchDataset(train_shard, augment_az_flip=True)
    val_ds = ClutterPatchDataset(val_shard, augment_az_flip=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(dev.type == "cuda"),
    )

    model = PolarClutterUNet(
        in_channels=len(CLUTTER_INPUT_CHANNELS),
        base_ch=cfg.base_ch,
        dropout=cfg.dropout,
        circular_az=True,
    ).to(dev)
    ema_model = deepcopy(model).to(dev)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = ClutterExcisionLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr)

    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = cfg.use_amp and dev.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    best_score = float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        comp_sums: dict[str, float] = {}
        n_steps = 0

        for batch in train_loader:
            bdev = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            if cfg.use_feature_jitter:
                bdev["inputs"] = augment_clutter_batch_gpu(bdev["inputs"], clutter_mask=bdev["clutter_mask"])

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(cfg.use_amp and dev.type == "cuda")):
                out = model(bdev["inputs"])
                loss, comps = criterion(out, bdev)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                optimizer.step()

            eff_decay = min(cfg.ema_decay, 1.0 - 1.0 / (epoch * len(train_loader) + 1.0))
            _update_ema(ema_model, model, eff_decay)

            train_loss_sum += float(loss.detach().item())
            for k, v in comps.items():
                comp_sums[k] = comp_sums.get(k, 0.0) + v
            n_steps += 1

        scheduler.step()
        train_loss = round(train_loss_sum / max(n_steps, 1), 4)
        lr_now = float(optimizer.param_groups[0]["lr"])

        eval_net = ema_model if epoch >= 4 else model
        val_m = _eval_clutter_val(eval_net, val_loader, criterion, dev, cfg.use_amp)

        # Selection strictly on val shard: composite of val_loss (which already weights F1, TDS hard-neg, & inpaint)
        sel_score = val_m["val_loss"]
        if sel_score < best_score:
            best_score = sel_score
            best_epoch = epoch
            best_val_metrics = dict(val_m)
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}

        row = {
            "epoch": epoch,
            "lr": round(lr_now, 6),
            "train_loss": train_loss,
            **{f"train_{k}": round(v / max(n_steps, 1), 4) for k, v in comp_sums.items() if k != "total"},
            **val_m,
        }
        history.append(row)

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs or epoch == best_epoch):
            print(
                f"  [Clut Ep {epoch:02d}/{cfg.epochs}] tr_loss={train_loss:.3f} | "
                f"val_loss={val_m['val_loss']:.3f} | WF rec={val_m['val_recall_pct']:.1f}% "
                f"prec={val_m['val_precision_pct']:.1f}% F1={val_m['val_f1_pct']:.1f}% | "
                f"emb_rec={val_m['val_embedded_recall_pct']:.1f}% | "
                f"TDS_FP={val_m['val_tds_false_carveout_pct']:.2f}% | "
                f"inp_RMSE={val_m['val_embedded_inpaint_rmse_db']:.2f}dB"
                + (" *" if epoch == best_epoch else ""),
                flush=True,
            )

    elapsed_sec = round(time.perf_counter() - t_start, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1) if dev.type == "cuda" else 0.0

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    ckpt_path = out_dir / "clutter_polar_unet.pt"
    torch.save(
        {
            "model_class": "PolarClutterUNet",
            "model_kwargs": {
                "in_channels": len(CLUTTER_INPUT_CHANNELS),
                "base_ch": cfg.base_ch,
                "circular_az": True,
                "dropout": cfg.dropout,
            },
            "state_dict": best_state,
            "train_config": asdict(cfg),
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
        },
        ckpt_path,
    )

    train_report = {
        "checkpoint_path": str(ckpt_path),
        "device_name": torch.cuda.get_device_name(0) if (dev.type == "cuda" and torch.cuda.is_available()) else "cpu",
        "train_elapsed_sec": elapsed_sec,
        "peak_train_vram_mb": peak_vram_mb,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "train_config": asdict(cfg),
        "history": history,
    }
    (out_dir / "clutter_train_history.json").write_text(json.dumps(train_report, indent=2) + "\n")
    return model, train_report


def load_clutter_checkpoint(ckpt_path: Path, device: torch.device | str = "cpu") -> PolarClutterUNet:
    """Reload a saved `PolarClutterUNet` or `PolarClutterUNetV2` checkpoint."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cls_name = payload.get("model_class", "PolarClutterUNet")
    model_cls = PolarClutterUNetV2 if cls_name == "PolarClutterUNetV2" else PolarClutterUNet
    model = model_cls(**payload["model_kwargs"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
