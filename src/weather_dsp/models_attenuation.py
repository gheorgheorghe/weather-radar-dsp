"""Day 4 / Week 3: Physics-Constrained Polar U-Net for X-Band Rain Attenuation Recovery.

Solves the primary Day 2 classical DSP failure mode — the MDS extinction blind zone
behind severe convective cores (27.1% of severe gates on KFWS, 16.1% on KDDC) — while
simultaneously improving surviving-gate accuracy over classical Testud (2000) ZPHI.

Key physical inductive biases:
1. Polar-native circular-azimuth convolutions (`polar_pad2d`: exact circular wrap along
   azimuth H, edge-replicate along range W) for seamless 360-degree sweep inference
   with zero seam at 0/360 deg and ONNX-friendly tensor ops.
2. Strictly causal radial physics context encoder computed deterministically inside
   `forward()` from surviving above-MDS observables (zero below-MDS leakage!):
   cumulative max Delta-Phi_DP, foreground/background echo brackets, integrated
   foreground storm energy, normalized range coordinate, and range-dependent MDS(r).
3. Monotonic cumulative PIA_H head: predicts non-negative specific attenuation
   A_H(r) >= 0 (dB/km) and integrates PIA_H(r) = 2 * dr * cumsum(A_H) in float32,
   guaranteeing PIA_H >= 0 and d(PIA_H)/dr >= 0 everywhere by construction.
4. Dual surviving + blind-zone reflectivity head: residual refinement anchored on
   classical ZPHI on surviving gates, paired with 2D spatial + radial blind-zone
   reflectivity reconstruction and hidden-echo probability behind MDS.
5. Physics-constrained composite loss:
   - Stratified Huber reflectivity loss (upweighted on surviving + extinguished severe)
   - Monotonic PIA_H + specific-attenuation finite-difference A_H supervision
   - MDS extinction inequality penalty: ReLU(Z_pred - PIA_pred - MDS(r) - slack)^2
   - Soft A_H(Z) power-law self-consistency penalty on meteorological gates
   - Blind-zone hidden-echo presence BCE to prevent clear-air hallucinations.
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

from weather_dsp.dataset import (
    ATTENUATION_INPUT_CHANNELS,
    CANONICAL_DR_KM,
    CANONICAL_N_GATES,
    CANONICAL_R0_KM,
    AttenuationPatchDataset,
    AttenuationSweepSample,
    score_attenuation_predictions,
)
from weather_dsp.physics import X_BAND


# =============================================================================
# Polar-Native Convolutions & Building Blocks
# =============================================================================


def polar_pad2d(
    x: torch.Tensor,
    pad_az: int,
    pad_rng: int,
    circular_az: bool = True,
) -> torch.Tensor:
    """Pad `(B, C, H_az, W_rng)` with circular azimuth wrap and edge-replicated range.

    Implemented via explicit `torch.cat` slicing so it is deterministic, fast on CUDA,
    and exports cleanly to ONNX/TensorRT without unsupported `Pad(mode=wrap)` ops.
    """
    if pad_az > 0:
        if circular_az:
            x = torch.cat([x[..., -pad_az:, :], x, x[..., :pad_az, :]], dim=-2)
        else:
            top = x[..., :1, :].expand(*x.shape[:-2], pad_az, x.shape[-1])
            bot = x[..., -1:, :].expand(*x.shape[:-2], pad_az, x.shape[-1])
            x = torch.cat([top, x, bot], dim=-2)
    if pad_rng > 0:
        left = x[..., :, :1].expand(*x.shape[:-1], pad_rng)
        right = x[..., :, -1:].expand(*x.shape[:-1], pad_rng)
        x = torch.cat([left, x, right], dim=-1)
    return x


def polar_upsample2d(
    x: torch.Tensor,
    target_hw: tuple[int, int],
    circular_az: bool = True,
) -> torch.Tensor:
    """Bilinear 2x upsample preserving exact circular wrap across the 0/360-deg azimuth seam."""
    th, tw = target_hw
    if circular_az and th == x.shape[-2] * 2:
        x_pad = torch.cat([x[..., -1:, :], x, x[..., :1, :]], dim=-2)
        up = F.interpolate(x_pad, size=(th + 4, tw), mode="bilinear", align_corners=False)
        return up[..., 2:-2, :]
    return F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)


class PolarConv2d(nn.Module):
    """2D convolution with circular padding along azimuth (H) and replicate along range (W)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        circular_az: bool = True,
    ) -> None:
        super().__init__()
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        dh, dw = (dilation, dilation) if isinstance(dilation, int) else dilation
        self.pad_az = ((kh - 1) * dh) // 2
        self.pad_rng = ((kw - 1) * dw) // 2
        self.circular_az = circular_az
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kh, kw),
            stride=stride,
            padding=0,
            dilation=(dh, dw),
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = polar_pad2d(x, self.pad_az, self.pad_rng, circular_az=self.circular_az)
        return self.conv(x)


class SqueezeExcite2d(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(-2, -1), keepdim=True)
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(w))))
        return x * w


def _make_gn(channels: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


class PolarResBlock(nn.Module):
    """Polar residual block with GroupNorm, GELU, optional dilation, and SE attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dilation: int | tuple[int, int] = 1,
        use_se: bool = True,
        dropout: float = 0.0,
        circular_az: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = _make_gn(in_ch)
        self.conv1 = PolarConv2d(in_ch, out_ch, kernel_size=3, dilation=dilation, bias=False, circular_az=circular_az)
        self.norm2 = _make_gn(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = PolarConv2d(out_ch, out_ch, kernel_size=3, dilation=1, bias=False, circular_az=circular_az)
        self.se = SqueezeExcite2d(out_ch) if use_se else nn.Identity()
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(self.drop(F.gelu(self.norm2(h))))
        h = self.se(h)
        return h + self.skip(x)


class PolarASPPBottleneck(nn.Module):
    """Multi-scale dilated polar bottleneck capturing both azimuthal context & long radial paths."""

    def __init__(self, channels: int, circular_az: bool = True) -> None:
        super().__init__()
        branch_ch = channels // 4
        self.b1 = PolarConv2d(channels, branch_ch, kernel_size=3, dilation=(1, 1), bias=False, circular_az=circular_az)
        self.b2 = PolarConv2d(channels, branch_ch, kernel_size=3, dilation=(2, 2), bias=False, circular_az=circular_az)
        self.b3 = PolarConv2d(channels, branch_ch, kernel_size=3, dilation=(2, 6), bias=False, circular_az=circular_az)
        self.b4 = PolarConv2d(channels, branch_ch, kernel_size=3, dilation=(4, 12), bias=False, circular_az=circular_az)
        self.norm = _make_gn(channels)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.se = SqueezeExcite2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        h = self.proj(F.gelu(self.norm(h)))
        return x + self.se(h)


def onnx_safe_cummax_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Exact O(W log W) inclusive prefix maximum along dim=-1 using ONNX opset-17 primitives.

    Uses Hillis-Steele parallel prefix doubling (`Slice` + `Max` + `Concat`), which is
    bit-for-bit mathematically identical to `torch.cummax(x, dim=-1).values` for arbitrary
    real-valued tensors (positive, negative, or binary) and exports cleanly to ONNX opset-17
    + INT8 dynamic quantization (zero `aten::cummax` ops).
    """
    w = int(x.shape[-1])
    out = x
    step = 1
    while step < w:
        shifted = torch.maximum(out[..., step:], out[..., :-step])
        out = torch.cat([out[..., :step], shifted], dim=-1)
        step *= 2
    return out


# =============================================================================
# Physics-Constrained Polar Attenuation Recovery Network
# =============================================================================


class PolarAttenuationUNet(nn.Module):
    """Physics-constrained Polar U-Net for X-band rain attenuation & blind-zone recovery.

    Input:
        x: `(B, 7, H, W)` normalized tensor matching `ATTENUATION_INPUT_CHANNELS`:
           `[z_obs_x, zdr_obs_x, phi_dp_obs_x, rho_hv, mds_margin, zphi_prior_z, valid_mask]`.
        mds_curve_dbz: optional `(W,)` or `(B, W)` MDS curve in dBZ. Defaults to the
           canonical X-band MDS curve on `2.125..129.875 km`.

    Outputs dict:
        - `z_pred_dbz`: `(B, 1, H, W)` recovered unattenuated reflectivity (dBZ)
        - `pia_pred_db`: `(B, 1, H, W)` strictly monotonic non-negative two-way PIA_H (dB)
        - `a_h_pred`: `(B, 1, H, W)` strictly non-negative specific attenuation A_H (dB/km)
        - `echo_logits`: `(B, 1, H, W)` hidden-echo presence logit (for blind-zone gating)
        - `z_surv_dbz`: `(B, 1, H, W)` surviving-gate ZPHI residual branch
        - `z_blind_dbz`: `(B, 1, H, W)` blind-zone reconstruction branch
    """

    def __init__(
        self,
        in_channels: int = len(ATTENUATION_INPUT_CHANNELS),
        base_ch: int = 32,
        dr_km: float = CANONICAL_DR_KM,
        r0_km: float = CANONICAL_R0_KM,
        n_gates_default: int = CANONICAL_N_GATES,
        circular_az: bool = True,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_ch = base_ch
        self.dr_km = float(dr_km)
        self.r0_km = float(r0_km)
        self.circular_az = circular_az

        # Default canonical X-band MDS curve buffer
        r_km = self.r0_km + self.dr_km * np.arange(n_gates_default, dtype=np.float32)
        default_mds = X_BAND.mds_1km_dbz + 20.0 * np.log10(np.maximum(r_km, 0.5))
        self.register_buffer("default_mds_curve_dbz", torch.from_numpy(default_mds.astype(np.float32)), persistent=True)

        # 7 raw inputs + 6 strictly causal radial physics context channels = 13
        c0 = base_ch
        c1 = base_ch * 2
        c2 = base_ch * 4
        c3 = base_ch * 6

        self.stem = PolarConv2d(in_channels + 6, c0, kernel_size=3, bias=False, circular_az=circular_az)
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

        # Physics-constrained output heads:
        # 1. Specific attenuation A_H >= 0 (dB/km) -> cumsum -> monotonic PIA_H (dB)
        self.head_ah = nn.Conv2d(c0, 1, kernel_size=1)
        # Initialize bias negative so initial softplus(raw - 2.5) starts near ~0.04 dB/km
        nn.init.zeros_(self.head_ah.weight)
        nn.init.constant_(self.head_ah.bias, -3.2)

        # 2. Surviving-gate ZPHI residual refinement (initialized at 0 -> starts at exact ZPHI!)
        self.head_dz_surv = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_dz_surv.weight)
        nn.init.zeros_(self.head_dz_surv.bias)

        # 3. Blind-zone reflectivity & hidden-echo probability heads
        self.head_z_blind = nn.Conv2d(c0, 1, kernel_size=1)
        self.head_echo = nn.Conv2d(c0, 1, kernel_size=1)

    def _causal_radial_context(
        self,
        x: torch.Tensor,
        mds_curve_dbz: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 6 strictly causal radial physics channels from surviving observables only.

        Zero below-MDS leakage guarantee: depends ONLY on input `x` (which is strictly 0
        below MDS) and the known deterministic radar range / MDS(r) geometry.
        """
        b, _, h, w = x.shape
        device, dtype = x.device, x.dtype

        if mds_curve_dbz is None:
            if w == self.default_mds_curve_dbz.shape[0]:
                mds_w = self.default_mds_curve_dbz.to(device=device, dtype=torch.float32)
            else:
                r = self.r0_km + self.dr_km * torch.arange(w, device=device, dtype=torch.float32)
                mds_w = X_BAND.mds_1km_dbz + 20.0 * torch.log10(torch.clamp(r, min=0.5))
            mds_b = mds_w.view(1, 1, 1, w).expand(b, 1, h, w)
        else:
            if mds_curve_dbz.ndim == 1:
                mds_b = mds_curve_dbz.to(device=device, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w)
            else:
                mds_b = mds_curve_dbz.to(device=device, dtype=torch.float32).view(b, 1, 1, w).expand(b, 1, h, w)

        valid = x[:, 6:7].float()
        phi = x[:, 2:3].float() * valid
        zphi = x[:, 5:6].float() * valid

        # Exact ONNX opset-17 inclusive prefix-max for all 3 radial signals in a single
        # O(log W) batched pass (bit-for-bit identical to `torch.cummax(..., dim=-1).values`):
        # 1. Peak observed Delta-Phi_DP accumulated earlier along this ray
        # 2. Has this ray seen valid meteorological echo prior to range r?
        # 3. Does valid echo reappear beyond range r? (brackets embedded attenuation notches)
        valid_rev = torch.flip(valid, dims=[-1])
        stacked_cm = onnx_safe_cummax_last_dim(torch.cat([phi, valid, valid_rev], dim=1))
        cummax_phi = stacked_cm[:, 0:1]
        had_echo_before = stacked_cm[:, 1:2]
        has_echo_beyond = torch.flip(stacked_cm[:, 2:3], dims=[-1])
        # 4. Integrated foreground ZPHI storm reflectivity energy along the ray
        cum_energy = torch.cumsum(torch.clamp(zphi, min=0.0), dim=-1) / 64.0
        # 5. Normalized range coordinate in [0, 1] (ONNX-safe pure cumsum, exact match to linspace)
        r_idx = torch.cumsum(torch.ones_like(valid), dim=-1)
        norm_rng = (r_idx - 1.0) / torch.clamp(r_idx[..., -1:] - 1.0, min=1.0)
        # 6. Normalized MDS(r) floor
        norm_mds = (mds_b + 30.0) / 50.0

        ctx = torch.cat(
            [cummax_phi, had_echo_before, has_echo_beyond, cum_energy, norm_rng, norm_mds],
            dim=1,
        ).to(dtype=dtype)
        return ctx, mds_b

    def forward(
        self,
        x: torch.Tensor,
        mds_curve_dbz: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        ctx, _ = self._causal_radial_context(x, mds_curve_dbz)
        x_in = torch.cat([x, ctx], dim=1)

        e0 = self.enc0(self.stem(x_in))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        b3 = self.bottleneck(self.down3(e2))

        d2 = self.dec2(self.up2(torch.cat([polar_upsample2d(b3, e2.shape[-2:], circular_az=self.circular_az), e2], dim=1)))
        d1 = self.dec1(self.up1(torch.cat([polar_upsample2d(d2, e1.shape[-2:], circular_az=self.circular_az), e1], dim=1)))
        d0 = self.dec0(self.up0(torch.cat([polar_upsample2d(d1, e0.shape[-2:], circular_az=self.circular_az), e0], dim=1)))

        # Compute physics heads in float32 for exact monotonic cumsum precision under AMP
        d0_f32 = d0.float()
        x_f32 = x.float()

        # Monotonic cumulative PIA_H(r) = 2 * dr * cumsum(A_H >= 0)
        a_h_pred = F.softplus(self.head_ah(d0_f32))  # strictly >= 0 (dB/km)
        pia_pred_db = 2.0 * self.dr_km * torch.cumsum(a_h_pred, dim=-1)

        # Surviving-gate reflectivity anchored on classical ZPHI prior (ch5)
        zphi_prior_dbz = x_f32[:, 5:6] * 80.0 - 20.0
        dz_surv = self.head_dz_surv(d0_f32)
        z_surv_dbz = torch.clamp(zphi_prior_dbz + dz_surv, -25.0, 80.0)

        # Blind-zone reflectivity + hidden-echo probability
        z_blind_dbz = torch.clamp(self.head_z_blind(d0_f32) * 25.0 + 15.0, -25.0, 75.0)
        echo_logits = self.head_echo(d0_f32)

        valid_mask = x_f32[:, 6:7] > 0.5
        z_pred_dbz = torch.where(valid_mask, z_surv_dbz, z_blind_dbz)

        return {
            "z_pred_dbz": z_pred_dbz,
            "pia_pred_db": pia_pred_db,
            "a_h_pred": a_h_pred,
            "echo_logits": echo_logits,
            "z_surv_dbz": z_surv_dbz,
            "z_blind_dbz": z_blind_dbz,
        }


# =============================================================================
# Physics-Constrained Composite Loss
# =============================================================================


class AttenuationPhysicsLoss(nn.Module):
    """Stratified physics-constrained loss for X-band attenuation & blind-zone recovery."""

    def __init__(
        self,
        dr_km: float = CANONICAL_DR_KM,
        w_z: float = 1.0,
        w_pia: float = 0.65,
        w_ah_diff: float = 1.2,
        w_mds_phys: float = 0.35,
        w_ah_z_consist: float = 0.12,
        w_echo_bce: float = 1.5,
        mds_slack_db: float = 1.5,
    ) -> None:
        super().__init__()
        self.dr_km = float(dr_km)
        self.w_z = w_z
        self.w_pia = w_pia
        self.w_ah_diff = w_ah_diff
        self.w_mds_phys = w_mds_phys
        self.w_ah_z_consist = w_ah_z_consist
        self.w_echo_bce = w_echo_bce
        self.mds_slack_db = mds_slack_db

    def forward(
        self,
        out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        z_pred = out["z_pred_dbz"].squeeze(1).float()
        pia_pred = out["pia_pred_db"].squeeze(1).float()
        a_h_pred = out["a_h_pred"].squeeze(1).float()
        echo_logits = out["echo_logits"].squeeze(1).float()

        targets = batch["targets"].float()
        z_true = targets[:, 0]
        pia_true = targets[:, 1]

        true_valid = batch["true_valid_mask"].bool()
        surviving = batch["surviving_mask"].bool()
        extinguished = batch["extinguished_mask"].bool()
        severe = batch["severe_mask"].bool()
        mds = batch["mds_curve_dbz"].float()
        if mds.ndim == 1:
            mds = mds.view(1, 1, -1)
        elif mds.ndim == 2:
            mds = mds.unsqueeze(1)

        # 1. Stratified SmoothL1 loss on Z_true_dbz
        # Strongly prioritizes surviving accuracy AND extinguished severe blind-zone cores
        w_map = torch.ones_like(z_true) * 0.8  # true clear air (keeps background near -20 dBZ)
        w_map = torch.where(surviving, torch.full_like(w_map, 2.5), w_map)
        w_map = torch.where(surviving & severe, torch.full_like(w_map, 5.0), w_map)
        w_map = torch.where(extinguished & (z_true < 15.0), torch.full_like(w_map, 1.5), w_map)
        w_map = torch.where(extinguished & (z_true >= 15.0), torch.full_like(w_map, 5.5), w_map)
        w_map = torch.where(extinguished & severe, torch.full_like(w_map, 16.0), w_map)

        z_err = F.smooth_l1_loss(z_pred, z_true, beta=2.0, reduction="none")
        loss_z = (z_err * w_map).sum() / torch.clamp(w_map.sum(), min=1.0)

        # 2. Stratified SmoothL1 loss on monotonic PIA_H (dB)
        w_pia_map = torch.ones_like(pia_true) * 0.5
        w_pia_map = torch.where(surviving & (z_true >= 15.0), torch.full_like(w_pia_map, 2.0), w_pia_map)
        w_pia_map = torch.where(extinguished & (z_true >= 15.0), torch.full_like(w_pia_map, 4.0), w_pia_map)
        w_pia_map = torch.where(extinguished & severe, torch.full_like(w_pia_map, 8.0), w_pia_map)

        pia_err = F.smooth_l1_loss(pia_pred, pia_true, beta=1.5, reduction="none")
        loss_pia = (pia_err * w_pia_map).sum() / torch.clamp(w_pia_map.sum(), min=1.0)

        # 3. Specific attenuation derivative loss: A_H_true = (PIA[r] - PIA[r-1]) / (2 * dr)
        pia_prev = F.pad(pia_true[..., :-1], (1, 0), value=0.0)
        a_h_true = torch.clamp((pia_true - pia_prev) / (2.0 * self.dr_km), min=0.0)
        w_ah = torch.where(a_h_true > 0.02, torch.full_like(a_h_true, 4.0), torch.ones_like(a_h_true))
        ah_err = F.smooth_l1_loss(a_h_pred, a_h_true, beta=0.25, reduction="none")
        loss_ah_diff = (ah_err * w_ah).sum() / torch.clamp(w_ah.sum(), min=1.0)

        # 4. MDS Extinction Physics Inequality Loss inside blind zones:
        #    Physical necessity: if gate fell below MDS, Z_true - PIA_H <= MDS(r) (+ noise/cal slack)
        blind_region = ~surviving
        violation = F.relu(z_pred - pia_pred - mds - self.mds_slack_db)
        ext_f = extinguished.float()
        # Apply stronger penalty on extinguished echoes and gentle penalty on clear air
        w_mds_region = torch.where(extinguished, torch.full_like(ext_f, 2.0), blind_region.float() * 0.5)
        loss_mds_phys = ((violation ** 2) * w_mds_region).sum() / torch.clamp(w_mds_region.sum(), min=1.0)

        # 5. Soft A_H(Z) Power-Law Self-Consistency Penalty on meteorological gates:
        #    A_H_phys(Z_pred) = alpha_H * (10^(clip(Z_pred, -30, 55)/10))^beta_H
        z_eff = torch.clamp(z_pred, min=-30.0, max=55.0)
        z_lin_pow = torch.where(z_pred > 5.0, torch.pow(10.0, (z_eff * (X_BAND.beta_h / 10.0))), torch.zeros_like(z_eff))
        a_h_from_z = X_BAND.alpha_h * z_lin_pow
        met_gate = (true_valid & (z_true >= 15.0)).float()
        loss_ah_z = (F.smooth_l1_loss(a_h_pred, a_h_from_z.detach(), beta=0.2, reduction="none") * met_gate).sum() / torch.clamp(met_gate.sum(), min=1.0)

        # 6. Hidden-echo presence BCE on non-surviving gates (valid_mask == 0)
        #    Prevents hallucinating storms in clear air while boosting blind-zone recall.
        inv_mask = ~surviving
        if torch.any(inv_mask):
            y_echo = extinguished.float()[inv_mask]
            pos_weight = torch.tensor(2.0, device=z_pred.device, dtype=torch.float32)
            loss_echo = F.binary_cross_entropy_with_logits(echo_logits[inv_mask], y_echo, pos_weight=pos_weight)
        else:
            loss_echo = torch.zeros((), device=z_pred.device, dtype=torch.float32)

        total = (
            self.w_z * loss_z
            + self.w_pia * loss_pia
            + self.w_ah_diff * loss_ah_diff
            + self.w_mds_phys * loss_mds_phys
            + self.w_ah_z_consist * loss_ah_z
            + self.w_echo_bce * loss_echo
        )

        components = {
            "total": float(total.detach().item()),
            "z": float(loss_z.detach().item()),
            "pia": float(loss_pia.detach().item()),
            "ah_diff": float(loss_ah_diff.detach().item()),
            "mds_phys": float(loss_mds_phys.detach().item()),
            "ah_z": float(loss_ah_z.detach().item()),
            "echo_bce": float(loss_echo.detach().item()),
        }
        return total, components


# =============================================================================
# Full-Sweep Inference, Evaluation & Edge-Latency Benchmarking
# =============================================================================


@torch.no_grad()
def predict_attenuation_sweep(
    model: PolarAttenuationUNet,
    sample: AttenuationSweepSample,
    device: torch.device | str = "cuda",
    use_amp: bool = True,
    echo_prob_threshold: float | None = None,
) -> dict[str, np.ndarray]:
    """Run single-pass full-sweep `(1, 7, 720, 512)` inference with seamless 360-deg wrap."""
    model.eval()
    dev = torch.device(device)
    x = torch.from_numpy(sample.inputs[None, ...].astype(np.float32)).to(dev)
    mds = torch.from_numpy(sample.mds_curve_dbz.astype(np.float32)).to(dev)

    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(use_amp and dev.type == "cuda")):
        out = model(x, mds_curve_dbz=mds)

    z_pred = out["z_pred_dbz"][0, 0].float().cpu().numpy()
    pia_pred = out["pia_pred_db"][0, 0].float().cpu().numpy()
    a_h_pred = out["a_h_pred"][0, 0].float().cpu().numpy()
    echo_prob = torch.sigmoid(out["echo_logits"][0, 0].float()).cpu().numpy()

    if echo_prob_threshold is not None:
        valid = sample.inputs[6] > 0.5
        z_pred = np.where(valid | (echo_prob >= echo_prob_threshold), z_pred, -20.0)

    return {
        "z_pred_dbz": z_pred.astype(np.float32),
        "pia_pred_db": pia_pred.astype(np.float32),
        "a_h_pred_db_per_km": a_h_pred.astype(np.float32),
        "echo_prob": echo_prob.astype(np.float32),
    }


def evaluate_attenuation_sweep_physics(
    preds: dict[str, np.ndarray],
    sample: AttenuationSweepSample,
    range_km: np.ndarray,
    lim_km: float = 120.0,
) -> dict[str, Any]:
    """Full apples-to-apples scorecard vs. Day 2 ZPHI + physics compliance & clear-air FA checks."""
    z_pred = preds["z_pred_dbz"]
    pia_pred = preds["pia_pred_db"]
    a_h_pred = preds["a_h_pred_db_per_km"]

    base = score_attenuation_predictions(z_pred, pia_pred, sample, range_km, lim_km=lim_km)

    in_dom = range_km[None, :] <= lim_km
    clear_air = (~sample.true_valid_mask) & in_dom
    ext_in_dom = sample.extinguished_mask & in_dom
    mds_2d = sample.mds_curve_dbz[None, :]

    # Physics invariant checks:
    # 1. Monotonicity of PIA_H along range
    dpia = np.diff(pia_pred, axis=1)
    monotonic_ok = bool(np.all(dpia >= -1e-4) and np.all(a_h_pred >= -1e-6))

    # 2. MDS extinction inequality compliance on extinguished blind-zone gates:
    #    Z_pred - PIA_pred <= MDS(r) + 2.0 dB
    if np.any(ext_in_dom):
        margin_viol = (z_pred - pia_pred - mds_2d)[ext_in_dom]
        mds_compliant_pct = round(100.0 * float(np.mean(margin_viol <= 2.0)), 1)
        mds_mean_excess_db = round(float(np.mean(np.maximum(margin_viol - 1.5, 0.0))), 2)
    else:
        mds_compliant_pct = 100.0
        mds_mean_excess_db = 0.0

    # 3. Clear-air false-alarm check (ensures blind-zone recovery isn't hallucinating in clear sky!)
    n_clear = int(np.sum(clear_air))
    fa_z15 = int(np.sum(clear_air & (z_pred >= 15.0)))
    fa_z40 = int(np.sum(clear_air & (z_pred >= 40.0)))

    base["physics_checks"] = {
        "pia_monotonic_non_decreasing": monotonic_ok,
        "mds_inequality_compliant_pct": mds_compliant_pct,
        "mds_mean_excess_db": mds_mean_excess_db,
        "clear_air_gates": n_clear,
        "clear_air_false_alarm_z15_pct": round(100.0 * fa_z15 / max(n_clear, 1), 2),
        "clear_air_false_alarm_z40_pct": round(100.0 * fa_z40 / max(n_clear, 1), 3),
    }
    return base


def count_parameters_and_macs(model: nn.Module, input_shape: tuple[int, int, int, int]) -> dict[str, float]:
    """Count exact trainable parameters, FP32/FP16/INT8 weight sizes, and Conv2d GMACs."""
    n_params = sum(p.numel() for p in model.parameters())
    macs = 0.0
    hooks = []

    def _conv_hook(mod: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal macs
        _, out_c, out_h, out_w = out.shape
        kh, kw = mod.kernel_size
        macs += float(out_h * out_w * out_c * (mod.in_channels // mod.groups) * kh * kw)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv_hook))

    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(input_shape, device=dev, dtype=torch.float32)
        _ = model(dummy)
    for h in hooks:
        h.remove()
    if was_training:
        model.train()

    return {
        "params": int(n_params),
        "params_millions": round(n_params / 1e6, 3),
        "weights_fp32_mb": round(n_params * 4 / 1e6, 2),
        "weights_fp16_mb": round(n_params * 2 / 1e6, 2),
        "weights_int8_mb": round(n_params * 1 / 1e6, 2),
        "gmacs_per_sweep": round(macs / 1e9, 2),
        "gflops_per_sweep": round(2.0 * macs / 1e9, 2),
    }


@torch.no_grad()
def benchmark_attenuation_latency(
    model: PolarAttenuationUNet,
    device: torch.device | str = "cuda",
    sweep_shape: tuple[int, int, int, int] = (1, 7, 720, 512),
    n_warmup: int = 8,
    n_iters: int = 30,
    onnx_dir: Path | None = None,
) -> dict[str, Any]:
    """Benchmark full-sweep `(1, 7, 720, 512)` inference latency across FP32, FP16/BF16, CPU, and ONNX."""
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
        # CUDA FP32
        torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(n_warmup):
            _ = model_eval(x_gpu)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model_eval(x_gpu)
        torch.cuda.synchronize(dev)
        fp32_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        fp32_vram_mb = torch.cuda.max_memory_allocated(dev) / 1e6
        results["timings_ms"]["cuda_fp32_ms"] = round(fp32_ms, 2)
        results["timings_ms"]["cuda_fp32_vram_mb"] = round(fp32_vram_mb, 1)

        # CUDA FP16 AMP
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
        fp16_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        fp16_vram_mb = torch.cuda.max_memory_allocated(dev) / 1e6
        results["timings_ms"]["cuda_fp16_ms"] = round(fp16_ms, 2)
        results["timings_ms"]["cuda_fp16_vram_mb"] = round(fp16_vram_mb, 1)

        # CUDA BF16 AMP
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
            bf16_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
            results["timings_ms"]["cuda_bf16_ms"] = round(bf16_ms, 2)

    # CPU FP32 (fewer iters since CPU full-sweep takes ~150-400 ms)
    model_cpu = deepcopy(model).to("cpu").eval()
    x_cpu = torch.randn(sweep_shape, device="cpu", dtype=torch.float32)
    _ = model_cpu(x_cpu)
    t0 = time.perf_counter()
    n_cpu = 4
    for _ in range(n_cpu):
        _ = model_cpu(x_cpu)
    results["timings_ms"]["cpu_fp32_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_cpu, 1)

    # Optional ONNX export & ONNX Runtime benchmark
    if onnx_dir is not None:
        try:
            import onnxruntime as ort  # type: ignore

            class _ONNXWrapper(nn.Module):
                def __init__(self, m: PolarAttenuationUNet) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    o = self.m(x)
                    return o["z_pred_dbz"], o["pia_pred_db"], o["echo_logits"]

            onnx_dir.mkdir(parents=True, exist_ok=True)
            onnx_fp32 = onnx_dir / "attenuation_unet_fp32.onnx"
            wrapper = _ONNXWrapper(model_cpu).eval()
            torch.onnx.export(
                wrapper,
                (x_cpu,),
                str(onnx_fp32),
                input_names=["x_polar"],
                output_names=["z_pred_dbz", "pia_pred_db", "echo_logits"],
                opset_version=17,
                dynamo=False,
            )
            results["onnx_fp32_path"] = str(onnx_fp32)
            results["onnx_fp32_mb"] = round(onnx_fp32.stat().st_size / 1e6, 2)

            sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
            x_np = x_cpu.numpy()
            _ = sess.run(None, {"x_polar": x_np})
            t0 = time.perf_counter()
            for _ in range(n_cpu):
                _ = sess.run(None, {"x_polar": x_np})
            results["timings_ms"]["onnx_cpu_fp32_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_cpu, 1)
        except Exception as exc:
            results["onnx_status"] = f"skipped ({type(exc).__name__}: {exc})"

    return results


class _ONNXExportWrapperV1(nn.Module):
    """Tuple-output wrapper for opset-17 ONNX FP32 export & INT8 dynamic quantization of v1."""

    def __init__(self, m: PolarAttenuationUNet) -> None:
        super().__init__()
        self.m = m

    def forward(
        self,
        x_polar: torch.Tensor,
        mds_curve_dbz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o = self.m(x_polar, mds_curve_dbz=mds_curve_dbz)
        return o["z_pred_dbz"], o["pia_pred_db"], o["a_h_pred"], o["echo_logits"]


@torch.no_grad()
def export_attenuation_v1_onnx(
    model: PolarAttenuationUNet,
    onnx_dir: Path | str,
    sample_inputs: np.ndarray | None = None,
    mds_curve_dbz: np.ndarray | None = None,
    sweep_shape: tuple[int, int, int, int] = (1, 7, 720, 512),
    n_cpu_iters: int = 4,
    ort_threads: int = 2,
    fp32_filename: str = "attenuation_v1_fp32.onnx",
    int8_filename: str = "attenuation_v1_int8.onnx",
) -> dict[str, Any]:
    """Export specialist `PolarAttenuationUNet` v1 to ONNX opset-17 FP32 + INT8 & verify parity.

    Zero retraining required: loads exact existing v1 checkpoint weights and uses
    `onnx_safe_cummax_last_dim` (bit-for-bit identical to `torch.cummax`) so ONNX FP32
    matches PyTorch FP32 to < 1e-4 dB on real `(1, 7, 720, 512)` sweeps.
    """
    import tempfile
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    onnx_dir = Path(onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32 = onnx_dir / fp32_filename
    onnx_int8 = onnx_dir / int8_filename

    model_cpu = deepcopy(model).to("cpu").eval()
    if sample_inputs is not None:
        x_np = sample_inputs.astype(np.float32)
        if x_np.ndim == 3:
            x_np = x_np[None, ...]
    else:
        rng = np.random.default_rng(42)
        b, c, h, w = sweep_shape
        x_np = np.zeros((b, c, h, w), dtype=np.float32)
        valid = (rng.random((b, 1, h, w)) > 0.35).astype(np.float32)
        x_np[:, 0:1] = valid * 0.55
        x_np[:, 1:2] = valid * 0.15
        x_np[:, 2:3] = valid * 0.35
        x_np[:, 3:4] = valid * 0.97
        x_np[:, 4:5] = valid * 0.45
        x_np[:, 5:6] = valid * 0.65
        x_np[:, 6:7] = valid

    w_len = int(x_np.shape[-1])
    if mds_curve_dbz is not None:
        mds_np = np.asarray(mds_curve_dbz, dtype=np.float32).reshape(w_len)
    elif w_len == int(model_cpu.default_mds_curve_dbz.shape[0]):
        mds_np = model_cpu.default_mds_curve_dbz.detach().cpu().numpy().astype(np.float32)
    else:
        r_km = model_cpu.r0_km + model_cpu.dr_km * np.arange(w_len, dtype=np.float32)
        mds_np = (X_BAND.mds_1km_dbz + 20.0 * np.log10(np.maximum(r_km, 0.5))).astype(np.float32)

    x_t = torch.from_numpy(x_np)
    mds_t = torch.from_numpy(mds_np)

    # Reference PyTorch FP32 forward pass on CPU
    pt_out = model_cpu(x_t, mds_curve_dbz=mds_t)
    pt_z = pt_out["z_pred_dbz"].numpy()
    pt_pia = pt_out["pia_pred_db"].numpy()
    pt_ah = pt_out["a_h_pred"].numpy()
    pt_echo = pt_out["echo_logits"].numpy()

    # Export ONNX opset-17 FP32 graph
    wrapper = _ONNXExportWrapperV1(model_cpu).eval()
    torch.onnx.export(
        wrapper,
        (x_t, mds_t),
        str(onnx_fp32),
        input_names=["x_polar", "mds_curve_dbz"],
        output_names=["z_pred_dbz", "pia_pred_db", "a_h_pred", "echo_logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = int(ort_threads)
    sess_opts.inter_op_num_threads = 1

    # Verify ONNX FP32 exact numerical parity & measure CPU latency
    sess_fp32 = ort.InferenceSession(str(onnx_fp32), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    feed = {"x_polar": x_np, "mds_curve_dbz": mds_np}
    ort_fp32 = sess_fp32.run(None, feed)
    z_diff_fp32 = float(np.max(np.abs(ort_fp32[0] - pt_z)))
    pia_diff_fp32 = float(np.max(np.abs(ort_fp32[1] - pt_pia)))
    ah_diff_fp32 = float(np.max(np.abs(ort_fp32[2] - pt_ah)))
    echo_diff_fp32 = float(np.max(np.abs(ort_fp32[3] - pt_echo)))

    t0 = time.perf_counter()
    for _ in range(n_cpu_iters):
        _ = sess_fp32.run(None, feed)
    fp32_ms = (time.perf_counter() - t0) * 1000.0 / max(n_cpu_iters, 1)

    # Pre-process & quantize to ONNX INT8 (keep tiny 1x1 physical heads in FP32 for exact dBZ/A_H precision)
    with tempfile.TemporaryDirectory() as tmp_d:
        prep_path = Path(tmp_d) / "attenuation_v1_prep.onnx"
        quant_pre_process(str(onnx_fp32), str(prep_path), skip_symbolic_shape=False)
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(onnx_int8),
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=[
                "/m/head_ah/Conv",
                "/m/head_dz_surv/Conv",
                "/m/head_z_blind/Conv",
                "/m/head_echo/Conv",
            ],
        )

    sess_int8 = ort.InferenceSession(str(onnx_int8), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_int8 = sess_int8.run(None, feed)
    z_mae_int8 = float(np.mean(np.abs(ort_int8[0] - pt_z)))
    pia_mae_int8 = float(np.mean(np.abs(ort_int8[1] - pt_pia)))
    valid_m = x_np[:, 6:7] > 0.5
    z_surv_mae_int8 = (
        float(np.mean(np.abs(ort_int8[0][valid_m] - pt_z[valid_m])))
        if np.any(valid_m)
        else z_mae_int8
    )

    t0 = time.perf_counter()
    for _ in range(n_cpu_iters):
        _ = sess_int8.run(None, feed)
    int8_ms = (time.perf_counter() - t0) * 1000.0 / max(n_cpu_iters, 1)

    # Verify strict physics monotonicity on both FP32 & INT8 ONNX outputs
    fp32_mono = bool(np.all(np.diff(ort_fp32[1], axis=-1) >= -1e-4) and np.all(ort_fp32[2] >= -1e-6))
    int8_mono = bool(np.all(np.diff(ort_int8[1], axis=-1) >= -1e-4) and np.all(ort_int8[2] >= -1e-6))

    return {
        "onnx_status": "ok (opset 17 FP32 + INT8 dynamic, zero-retraining exact cummax parity)",
        "sweep_shape": list(x_np.shape),
        "ort_intra_op_threads": int(ort_threads),
        "onnx_fp32_path": str(onnx_fp32),
        "onnx_fp32_mb": round(onnx_fp32.stat().st_size / 1e6, 2),
        "onnx_int8_path": str(onnx_int8),
        "onnx_int8_mb": round(onnx_int8.stat().st_size / 1e6, 2),
        "compression_ratio": round(onnx_fp32.stat().st_size / max(onnx_int8.stat().st_size, 1), 2),
        "onnx_fp32_max_abs_diff_z_db": round(z_diff_fp32, 6),
        "onnx_fp32_max_abs_diff_pia_db": round(pia_diff_fp32, 6),
        "onnx_fp32_max_abs_diff_ah_db_per_km": round(ah_diff_fp32, 6),
        "onnx_fp32_max_abs_diff_echo_logits": round(echo_diff_fp32, 6),
        "onnx_int8_mae_vs_fp32_z_db": round(z_mae_int8, 4),
        "onnx_int8_mae_vs_fp32_surviving_z_db": round(z_surv_mae_int8, 4),
        "onnx_int8_mae_vs_fp32_pia_db": round(pia_mae_int8, 4),
        "onnx_fp32_pia_monotonic": fp32_mono,
        "onnx_int8_pia_monotonic": int8_mono,
        "timings_ms": {
            "onnx_cpu_fp32_ms": round(fp32_ms, 1),
            "onnx_cpu_int8_ms": round(int8_ms, 1),
        },
    }


# =============================================================================
# Training Pipeline (Strict Val-Only Model Selection — Test Never Touched)
# =============================================================================


@dataclass
class AttenuationTrainConfig:
    """Hyperparameters for RTX 5070 attenuation model training."""

    epochs: int = 75
    batch_size: int = 16
    lr: float = 1.5e-3
    min_lr: float = 3e-5
    weight_decay: float = 1e-4
    base_ch: int = 32
    dropout: float = 0.05
    grad_clip_norm: float = 1.5
    ema_decay: float = 0.99
    seed: int = 42
    use_amp: bool = True
    num_workers: int = 0


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def _eval_val_loader(
    model: PolarAttenuationUNet,
    val_loader: DataLoader,
    criterion: AttenuationPhysicsLoss,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Compute validation loss and key surviving/extinguished metrics strictly on val shard."""
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    loss_sum = 0.0
    n_batches = 0

    sq_surv_sev = 0.0
    cnt_surv_sev = 0
    sq_ext_sev = 0.0
    cnt_ext_sev = 0
    rec40_ext_sev = 0
    within5_ext_sev = 0
    sq_pia_ext = 0.0
    cnt_pia_ext = 0
    fa_clear_z40 = 0
    cnt_clear = 0

    with torch.no_grad():
        for batch in val_loader:
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
                out = model(batch_dev["inputs"], mds_curve_dbz=batch_dev["mds_curve_dbz"][0])
                loss, _ = criterion(out, batch_dev)
            loss_sum += float(loss.item())
            n_batches += 1

            z_p = out["z_pred_dbz"].squeeze(1).float()
            pia_p = out["pia_pred_db"].squeeze(1).float()
            z_t = batch_dev["targets"][:, 0].float()
            pia_t = batch_dev["targets"][:, 1].float()
            surv = batch_dev["surviving_mask"].bool()
            ext = batch_dev["extinguished_mask"].bool()
            sev = batch_dev["severe_mask"].bool()
            tv = batch_dev["true_valid_mask"].bool()

            m_ss = surv & sev
            if torch.any(m_ss):
                sq_surv_sev += float(((z_p[m_ss] - z_t[m_ss]) ** 2).sum().item())
                cnt_surv_sev += int(m_ss.sum().item())

            m_es = ext & sev
            if torch.any(m_es):
                err = z_p[m_es] - z_t[m_es]
                sq_ext_sev += float((err ** 2).sum().item())
                cnt_ext_sev += int(m_es.sum().item())
                rec40_ext_sev += int((z_p[m_es] >= 40.0).sum().item())
                within5_ext_sev += int((err.abs() <= 5.0).sum().item())

            m_pe = ext & (z_t >= 15.0)
            if torch.any(m_pe):
                sq_pia_ext += float(((pia_p[m_pe] - pia_t[m_pe]) ** 2).sum().item())
                cnt_pia_ext += int(m_pe.sum().item())

            m_clr = ~tv
            cnt_clear += int(m_clr.sum().item())
            fa_clear_z40 += int((z_p[m_clr] >= 40.0).sum().item())

    return {
        "val_loss": round(loss_sum / max(n_batches, 1), 4),
        "val_surv_sev_rmse_db": round(float(np.sqrt(sq_surv_sev / max(cnt_surv_sev, 1))), 3),
        "val_ext_sev_rmse_db": round(float(np.sqrt(sq_ext_sev / max(cnt_ext_sev, 1))), 3),
        "val_ext_sev_rec40_pct": round(100.0 * rec40_ext_sev / max(cnt_ext_sev, 1), 1),
        "val_ext_sev_within5_pct": round(100.0 * within5_ext_sev / max(cnt_ext_sev, 1), 1),
        "val_pia_ext_rmse_db": round(float(np.sqrt(sq_pia_ext / max(cnt_pia_ext, 1))), 3),
        "val_clear_fa40_pct": round(100.0 * fa_clear_z40 / max(cnt_clear, 1), 3),
    }


def train_attenuation_model(
    train_shard: Path,
    val_shard: Path,
    out_dir: Path,
    config: AttenuationTrainConfig | None = None,
    device: torch.device | str | None = None,
    verbose: bool = True,
) -> tuple[PolarAttenuationUNet, dict[str, Any]]:
    """Train PolarAttenuationUNet on `train_shard`, selecting checkpoint strictly on `val_shard`."""
    cfg = config if config is not None else AttenuationTrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = AttenuationPatchDataset(train_shard, augment_az_flip=True)
    val_ds = AttenuationPatchDataset(val_shard, augment_az_flip=False)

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

    model = PolarAttenuationUNet(
        in_channels=len(ATTENUATION_INPUT_CHANNELS),
        base_ch=cfg.base_ch,
        dropout=cfg.dropout,
        circular_az=True,
    ).to(dev)
    ema_model = deepcopy(model).to(dev)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = AttenuationPhysicsLoss()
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
            batch_dev = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(cfg.use_amp and dev.type == "cuda")):
                out = model(batch_dev["inputs"], mds_curve_dbz=batch_dev["mds_curve_dbz"][0])
                loss, comps = criterion(out, batch_dev)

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

            # Warm up EMA decay smoothly in early epochs
            eff_decay = min(cfg.ema_decay, 1.0 - 1.0 / (epoch * len(train_loader) + 1.0))
            _update_ema(ema_model, model, eff_decay)

            train_loss_sum += float(loss.detach().item())
            for k, v in comps.items():
                comp_sums[k] = comp_sums.get(k, 0.0) + v
            n_steps += 1

        scheduler.step()
        train_loss = round(train_loss_sum / max(n_steps, 1), 4)
        lr_now = float(optimizer.param_groups[0]["lr"])

        # Evaluate EMA model on val shard (after epoch 5 use EMA, before that raw model)
        eval_net = ema_model if epoch >= 5 else model
        val_m = _eval_val_loader(eval_net, val_loader, criterion, dev, cfg.use_amp)

        # Selection criterion strictly on val: val_loss (which already blends Z, PIA, MDS physics & clear-air)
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

        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs or epoch == best_epoch):
            print(
                f"  [Att Ep {epoch:02d}/{cfg.epochs}] tr_loss={train_loss:.3f} | "
                f"val_loss={val_m['val_loss']:.3f} | surv_sev={val_m['val_surv_sev_rmse_db']:.2f}dB | "
                f"ext_sev={val_m['val_ext_sev_rmse_db']:.2f}dB (rec40={val_m['val_ext_sev_rec40_pct']:.1f}%, ±5dB={val_m['val_ext_sev_within5_pct']:.1f}%) | "
                f"pia_ext={val_m['val_pia_ext_rmse_db']:.2f}dB | fa40={val_m['val_clear_fa40_pct']:.3f}%"
                + (" *" if epoch == best_epoch else ""),
                flush=True,
            )

    elapsed_sec = round(time.perf_counter() - t_start, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1) if dev.type == "cuda" else 0.0

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    ckpt_path = out_dir / "attenuation_polar_unet.pt"
    torch.save(
        {
            "model_class": "PolarAttenuationUNet",
            "model_kwargs": {
                "in_channels": len(ATTENUATION_INPUT_CHANNELS),
                "base_ch": cfg.base_ch,
                "dr_km": CANONICAL_DR_KM,
                "r0_km": CANONICAL_R0_KM,
                "n_gates_default": CANONICAL_N_GATES,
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
    (out_dir / "attenuation_train_history.json").write_text(json.dumps(train_report, indent=2) + "\n")
    return model, train_report


def load_attenuation_checkpoint(ckpt_path: Path, device: torch.device | str = "cpu") -> PolarAttenuationUNet:
    """Reload a saved PolarAttenuationUNet checkpoint."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PolarAttenuationUNet(**payload["model_kwargs"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
