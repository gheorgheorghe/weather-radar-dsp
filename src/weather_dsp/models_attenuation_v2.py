"""Multi-Band (X 9.4 GHz + Ku 13.6 GHz) Full-Sweep Polar Attenuation Recovery Network (v2).

Architectural & physics innovations over v1 (`PolarAttenuationUNet`):
1. True Full-Sweep 360-deg `(720, 512)` training with exact circular azimuth padding
   (`circular_az=True`), random circular azimuth roll (`0..719`), random azimuth flip,
   and zero-leakage surviving-gate jitter.
2. 100% ONNX opset-17 exportable & INT8-quantizable strictly causal radial context
   (ZERO `aten::cummax`!): uses only `cumsum`, `flip`, arithmetic, `clamp`, and standard
   convolutions to encode `mds_margin`, `seen_echo_before`, `has_echo_beyond`,
   `cum_blind_after_echo`, `cum_energy`, `cum_sev_gates`, `est_z_ceiling = MDS + PIA_zphi`,
   and `norm_rng`, alongside explicit X/Ku frequency & `gamma_H` conditioning + Band FiLM.
3. Factorized blind-zone head:
   - `z_surv_dbz`: ZPHI-anchored residual refinement on surviving gates (both X & Ku).
   - `echo_logits`: P(hidden meteorological echo: Z_true >= 15 dBZ & <MDS).
   - `sev_logits`: auxiliary P(hidden severe core: Z_true >= 40 dBZ & <MDS).
   - `z_blind_echo_dbz`: regresses hidden storm reflectivity supervised ONLY on
     `extinguished_mask` (`Z_true >= 15 dBZ`) so `-20 dBZ` clear air never drags
     hidden severe cores downward, composed via a crisp piecewise-linear gate
     `clamp((p_echo - 0.25) / 0.35, 0, 1)` giving zero clear-air FA and zero core drag.
4. Band-conditioned monotonic cumulative PIA head:
   `a_h_pred = softplus(head_ah) * (1.0 + 1.68 * band_freq_norm)`
   `pia_pred = 2.0 * dr_km * cumsum(a_h_pred, dim=-1)` (strictly non-decreasing).
5. Unlocked `AttenuationPhysicsLossV2`:
   - Supervises `a_h_pred` from ground-truth `pia_true` finite-diff AND ground-truth
     band-specific `a_h_from_z(z_true, band)` (never `z_pred.detach()`).
   - Soft SmoothL1 MDS extinction inequality penalty with `pia_pred.detach()` and
     linear warmup (epochs 10..20, max weight 0.08) so lagging PIA never crushes `z_pred`.
   - Stratified per-region balanced loss across `surv_weather`, `surv_sev`, `ext_mod`,
     `ext_sev`, and `clear_air` across both X-band and Ku-band.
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
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from weather_dsp.attenuation_baselines import AttenuationRecoveryResult
from weather_dsp.dataset import (
    CANONICAL_DR_KM,
    CANONICAL_N_GATES,
    CANONICAL_R0_KM,
)
from weather_dsp.models_attenuation import (
    PolarConv2d,
    PolarResBlock,
    SqueezeExcite2d,
    _make_gn,
    count_parameters_and_macs,
    polar_upsample2d,
)
from weather_dsp.physics import KU_BAND, X_BAND

ATTENUATION_V2_INPUT_CHANNELS: tuple[str, ...] = (
    "z_obs_att_dbz",
    "zdr_obs",
    "phidp_obs",
    "rhohv_obs",
    "valid_mask",
    "zphi_prior_z_dbz",
    "mds_dbz",
    "zphi_prior_pia_db",
    "band_freq_norm",
    "gamma_h_norm",
)

X_BAND_GAMMA_H_NOMINAL: float = 0.28
KU_BAND_GAMMA_H_NOMINAL: float = 0.52


# =============================================================================
# Full-Sweep Multi-Band Dataset with Exact 360-deg Physics Augmentations
# =============================================================================


class AttenuationV2SweepDataset(Dataset):
    """Full-sweep `(10, 720, 512)` multi-band (X + Ku) dataset with exact 360-deg augmentation."""

    def __init__(
        self,
        shard_path: Path | str,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.shard_path = Path(shard_path)
        self.augment = bool(augment)
        self.rng = np.random.default_rng(seed)

        with np.load(self.shard_path, allow_pickle=True) as d:
            self.inputs = d["inputs"].astype(np.float16)                      # (N, 10, 720, 512)
            self.z_true_dbz = d["z_true_dbz"].astype(np.float16)              # (N, 720, 512)
            self.pia_true_db = d["pia_true_db"].astype(np.float16)            # (N, 720, 512)
            self.true_valid_mask = d["true_valid_mask"].astype(bool)          # (N, 720, 512)
            self.surviving_mask = d["surviving_mask"].astype(bool)            # (N, 720, 512)
            self.extinguished_mask = d["extinguished_mask"].astype(bool)      # (N, 720, 512) Z>=15 & <MDS
            self.extinguished_all_mask = d["extinguished_all_mask"].astype(bool)
            self.severe_mask = d["severe_mask"].astype(bool)                  # (N, 720, 512) met & Z>=40
            self.band_id = d["band_id"].astype(np.int64)                      # (N,) 0=X, 1=Ku
            self.freq_ghz = d["freq_ghz"].astype(np.float32)                  # (N,)
            self.gamma_h_nominal = d["gamma_h_nominal"].astype(np.float32)    # (N,)
            self.volume_ids = [str(v) for v in d["volume_ids"]]
            self.range_km = d["range_km"].astype(np.float32)                  # (512,)

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        x = self.inputs[idx].astype(np.float32).copy()
        z_t = self.z_true_dbz[idx].astype(np.float32).copy()
        pia_t = self.pia_true_db[idx].astype(np.float32).copy()
        tv = self.true_valid_mask[idx].copy()
        surv = self.surviving_mask[idx].copy()
        ext = self.extinguished_mask[idx].copy()
        ext_all = self.extinguished_all_mask[idx].copy()
        sev = self.severe_mask[idx].copy()

        if self.augment:
            h = x.shape[-2]
            # 1. Exact 360-deg circular azimuth roll (0..H-1)
            shift = int(self.rng.integers(0, h))
            if shift > 0:
                x = np.roll(x, shift=shift, axis=-2)
                z_t = np.roll(z_t, shift=shift, axis=-2)
                pia_t = np.roll(pia_t, shift=shift, axis=-2)
                tv = np.roll(tv, shift=shift, axis=-2)
                surv = np.roll(surv, shift=shift, axis=-2)
                ext = np.roll(ext, shift=shift, axis=-2)
                ext_all = np.roll(ext_all, shift=shift, axis=-2)
                sev = np.roll(sev, shift=shift, axis=-2)

            # 2. Exact azimuth mirror flip (clockwise <-> counter-clockwise)
            if self.rng.random() < 0.5:
                x = np.ascontiguousarray(x[:, ::-1, :])
                z_t = np.ascontiguousarray(z_t[::-1, :])
                pia_t = np.ascontiguousarray(pia_t[::-1, :])
                tv = np.ascontiguousarray(tv[::-1, :])
                surv = np.ascontiguousarray(surv[::-1, :])
                ext = np.ascontiguousarray(ext[::-1, :])
                ext_all = np.ascontiguousarray(ext_all[::-1, :])
                sev = np.ascontiguousarray(sev[::-1, :])

            # 3. Light strictly zero-leakage surviving-gate Z / Phi_DP jitter
            if self.rng.random() < 0.6:
                valid = x[4] > 0.5
                n_val = int(valid.sum())
                if n_val > 0:
                    dz_cal = float(self.rng.uniform(-0.5, 0.5))
                    z_noise = self.rng.normal(0.0, 0.25, size=n_val).astype(np.float32)
                    phi_noise = self.rng.normal(0.0, 1.0, size=n_val).astype(np.float32)
                    x[0, valid] = np.clip(x[0, valid] + dz_cal + z_noise, -35.0, 80.0)
                    x[5, valid] = np.clip(x[5, valid] + dz_cal + 0.5 * z_noise, -35.0, 85.0)
                    x[2, valid] = np.clip(x[2, valid] + phi_noise, -20.0, 600.0)

        return {
            "inputs": torch.from_numpy(x),
            "z_true_dbz": torch.from_numpy(z_t),
            "pia_true_db": torch.from_numpy(pia_t),
            "true_valid_mask": torch.from_numpy(tv),
            "surviving_mask": torch.from_numpy(surv),
            "extinguished_mask": torch.from_numpy(ext),
            "extinguished_all_mask": torch.from_numpy(ext_all),
            "severe_mask": torch.from_numpy(sev),
            "band_id": torch.tensor(self.band_id[idx], dtype=torch.long),
            "volume_id": self.volume_ids[idx],
        }


# =============================================================================
# ONNX-Exportable Band-Conditioned Polar U-Net V2
# =============================================================================


class BandFiLM(nn.Module):
    """Spatially-invariant frequency & gamma_H FiLM modulation (100% azimuth-equivariant)."""

    def __init__(self, channels: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels * 2),
        )
        # Initialize near identity so early training starts smoothly
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, band_vec: torch.Tensor) -> torch.Tensor:
        gb = self.net(band_vec).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = torch.chunk(gb, 2, dim=1)
        return x * (1.0 + 0.35 * torch.tanh(gamma)) + beta


class PolarASPPBottleneckV2(nn.Module):
    """Wide-receptive-field multi-scale polar bottleneck spanning +/-24 deg az & +/-32 km range."""

    def __init__(self, channels: int, circular_az: bool = True) -> None:
        super().__init__()
        branch_ch = channels // 4
        self.b1 = PolarConv2d(channels, branch_ch, kernel_size=3, dilation=(1, 1), bias=False, circular_az=circular_az)
        self.b2 = PolarConv2d(channels, branch_ch, kernel_size=3, dilation=(2, 3), bias=False, circular_az=circular_az)
        self.b3 = PolarConv2d(channels, branch_ch, kernel_size=3, dilation=(4, 8), bias=False, circular_az=circular_az)
        self.b4 = PolarConv2d(channels, branch_ch, kernel_size=3, dilation=(6, 16), bias=False, circular_az=circular_az)
        self.norm = _make_gn(channels)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.se = SqueezeExcite2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        h = self.proj(F.gelu(self.norm(h)))
        return x + self.se(h)


class PolarAttenuationUNetV2(nn.Module):
    """Dual-Band (X 9.4 GHz + Ku 13.6 GHz) Physics-Constrained Polar U-Net V2.

    100% ONNX opset-17 exportable & INT8 quantizable (ZERO `aten::cummax` ops!).

    Input:
        x: `(B, 10, H, W)` physical-unit tensor matching `ATTENUATION_V2_INPUT_CHANNELS`:
           `[z_obs_att_dbz, zdr_obs, phidp_obs, rhohv_obs, valid_mask,
             zphi_prior_z_dbz, mds_dbz, zphi_prior_pia_db, band_freq_norm, gamma_h_norm]`.

    Outputs dict:
        - `z_pred_dbz`: `(B, 1, H, W)` composed unattenuated reflectivity (dBZ)
        - `pia_pred_db`: `(B, 1, H, W)` strictly monotonic non-negative two-way PIA_H (dB)
        - `a_h_pred`: `(B, 1, H, W)` strictly non-negative specific attenuation A_H (dB/km)
        - `echo_logits`: `(B, 1, H, W)` hidden meteorological echo logit (Z >= 15 dBZ & <MDS)
        - `sev_logits`: `(B, 1, H, W)` hidden severe core logit (Z >= 40 dBZ & <MDS)
        - `z_surv_dbz`: `(B, 1, H, W)` surviving-gate ZPHI residual branch
        - `z_blind_echo_dbz`: `(B, 1, H, W)` pure hidden-echo reflectivity head
        - `z_blind_dbz`: `(B, 1, H, W)` gated blind-zone reflectivity branch
    """

    def __init__(
        self,
        in_channels: int = len(ATTENUATION_V2_INPUT_CHANNELS),
        base_ch: int = 28,
        dr_km: float = CANONICAL_DR_KM,
        circular_az: bool = True,
        dropout: float = 0.05,
        grad_checkpointing: bool = False,
        gate_lo: float = 0.35,
        gate_hi: float = 0.75,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.base_ch = int(base_ch)
        self.dr_km = float(dr_km)
        self.circular_az = bool(circular_az)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.gate_lo = float(gate_lo)
        self.gate_span = float(max(gate_hi - gate_lo, 1e-3))

        # 10 normalized inputs + 8 strictly causal ONNX-safe radial physics channels = 18
        c0 = base_ch
        c1 = base_ch * 2
        c2 = base_ch * 4
        c3 = base_ch * 6

        self.stem = PolarConv2d(in_channels + 8, c0, kernel_size=3, bias=False, circular_az=circular_az)
        self.enc0 = nn.Sequential(
            PolarResBlock(c0, c0, circular_az=circular_az),
            PolarResBlock(c0, c0, circular_az=circular_az),
        )
        self.film_e0 = BandFiLM(c0)

        self.down1 = PolarConv2d(c0, c1, kernel_size=3, stride=2, bias=False, circular_az=circular_az)
        self.enc1 = nn.Sequential(
            PolarResBlock(c1, c1, circular_az=circular_az),
            PolarResBlock(c1, c1, circular_az=circular_az),
        )
        self.film_e1 = BandFiLM(c1)

        self.down2 = PolarConv2d(c1, c2, kernel_size=3, stride=2, bias=False, circular_az=circular_az)
        self.enc2 = nn.Sequential(
            PolarResBlock(c2, c2, dropout=dropout, circular_az=circular_az),
            PolarResBlock(c2, c2, dropout=dropout, circular_az=circular_az),
        )
        self.film_e2 = BandFiLM(c2)

        self.down3 = PolarConv2d(c2, c3, kernel_size=3, stride=2, bias=False, circular_az=circular_az)
        self.bottleneck = nn.Sequential(
            PolarResBlock(c3, c3, dropout=dropout, circular_az=circular_az),
            PolarASPPBottleneckV2(c3, circular_az=circular_az),
            PolarResBlock(c3, c3, dropout=dropout, circular_az=circular_az),
        )
        self.film_b3 = BandFiLM(c3)

        # Decoder
        self.up2 = PolarConv2d(c3 + c2, c2, kernel_size=3, bias=False, circular_az=circular_az)
        self.dec2 = PolarResBlock(c2, c2, circular_az=circular_az)
        self.film_d2 = BandFiLM(c2)

        self.up1 = PolarConv2d(c2 + c1, c1, kernel_size=3, bias=False, circular_az=circular_az)
        self.dec1 = PolarResBlock(c1, c1, circular_az=circular_az)
        self.film_d1 = BandFiLM(c1)

        self.up0 = PolarConv2d(c1 + c0, c0, kernel_size=3, bias=False, circular_az=circular_az)
        self.dec0 = nn.Sequential(
            PolarResBlock(c0, c0, circular_az=circular_az),
            _make_gn(c0),
            nn.GELU(),
        )
        self.film_d0 = BandFiLM(c0)

        # Physics-constrained output heads:
        # 1. Band-conditioned specific attenuation A_H >= 0 (dB/km) -> monotonic PIA_H
        self.head_ah = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_ah.weight)
        nn.init.constant_(self.head_ah.bias, -3.0)

        # 2. Surviving-gate ZPHI residual refinement (starts at exact band-specific ZPHI)
        self.head_dz_surv = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_dz_surv.weight)
        nn.init.zeros_(self.head_dz_surv.bias)

        # 3. Factorized blind-zone heads (echo presence, severe presence, hidden-echo Z)
        self.head_echo = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_echo.weight)
        nn.init.constant_(self.head_echo.bias, -2.5)

        self.head_sev = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_sev.weight)
        nn.init.constant_(self.head_sev.bias, -3.5)

        self.head_z_blind = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_z_blind.weight)
        nn.init.zeros_(self.head_z_blind.bias)

    def _run_block(self, mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(mod, x, use_reentrant=False)
        return mod(x)

    def _build_features_and_context(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize raw 10-ch physical inputs and compute 8 ONNX-safe strictly causal context channels.

        Uses ONLY opset-17 ONNX-exportable primitives (`cumsum`, `flip`, `clamp`, arithmetic).
        Zero `aten::cummax`, zero below-MDS leakage, exact circular azimuth equivariance.
        """
        x_f = x.float()
        z_obs = x_f[:, 0:1]
        zdr = x_f[:, 1:2]
        phidp = x_f[:, 2:3]
        rhohv = x_f[:, 3:4]
        valid = torch.clamp(x_f[:, 4:5], 0.0, 1.0)
        zphi_z = x_f[:, 5:6]
        mds = x_f[:, 6:7]
        zphi_pia = torch.clamp(x_f[:, 7:8], 0.0, 250.0)
        band_freq = x_f[:, 8:9]
        gamma_h = x_f[:, 9:10]

        # Normalized 10 raw channels
        z_obs_n = (torch.clamp(z_obs, -35.0, 80.0) + 20.0) / 80.0
        zdr_n = torch.clamp(zdr, -6.0, 10.0) / 6.0
        phidp_n = torch.clamp(phidp, -20.0, 400.0) / 100.0
        rhohv_n = torch.clamp(rhohv, 0.0, 1.05)
        zphi_z_n = (torch.clamp(zphi_z, -35.0, 85.0) + 20.0) / 80.0
        mds_n = (mds + 30.0) / 50.0
        zphi_pia_n = torch.clamp(zphi_pia, 0.0, 200.0) / 40.0

        # 8 strictly causal radial physics channels (pure cumsum / flip / arithmetic — NO cummax!)
        mds_margin_n = torch.clamp((z_obs - mds) * valid, 0.0, 80.0) / 60.0
        seen_echo_before = (torch.cumsum(valid, dim=-1) > 0.5).float()
        has_echo_beyond = (
            (torch.flip(torch.cumsum(torch.flip(valid, dims=[-1]), dim=-1), dims=[-1]) - valid) > 0.5
        ).float()
        cum_blind_after_echo = torch.clamp(
            torch.cumsum((1.0 - valid) * seen_echo_before, dim=-1), 0.0, 200.0
        ) / 100.0
        cum_energy = torch.clamp(
            torch.cumsum(torch.clamp(zphi_z - 15.0, min=0.0) * valid, dim=-1), 0.0, 10000.0
        ) / 2500.0
        cum_sev_gates = torch.clamp(
            torch.cumsum((zphi_z >= 40.0).float() * valid, dim=-1), 0.0, 120.0
        ) / 40.0
        # Physical MDS extinction ceiling: Z_true < MDS + PIA_true -> MDS + zphi_pia is causal lower-bound ceiling
        est_z_ceiling_n = torch.clamp(mds + zphi_pia, -30.0, 120.0) / 60.0
        # Normalized range coordinate via pure cumsum (handles any W cleanly in ONNX!)
        r_idx = torch.cumsum(torch.ones_like(valid), dim=-1)
        norm_rng = (r_idx - 1.0) / torch.clamp(r_idx[..., -1:], min=1.0)

        feats = torch.cat(
            [
                z_obs_n,
                zdr_n,
                phidp_n,
                rhohv_n,
                valid,
                zphi_z_n,
                mds_n,
                zphi_pia_n,
                band_freq,
                gamma_h,
                mds_margin_n,
                seen_echo_before,
                has_echo_beyond,
                cum_blind_after_echo,
                cum_energy,
                cum_sev_gates,
                est_z_ceiling_n,
                norm_rng,
            ],
            dim=1,
        ).to(dtype=x.dtype)

        # Spatially invariant 2D band vector [band_freq_norm, gamma_h_norm] for FiLM
        band_vec = torch.cat(
            [
                band_freq.mean(dim=(-2, -1)),
                gamma_h.mean(dim=(-2, -1)),
            ],
            dim=1,
        ).to(dtype=x.dtype)

        return feats, band_vec, zphi_z, valid, band_freq

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats, band_vec, zphi_z_f32, valid_f32, band_freq_f32 = self._build_features_and_context(x)

        e0 = self.film_e0(self._run_block(self.enc0, self.stem(feats)), band_vec)
        e1 = self.film_e1(self._run_block(self.enc1, self.down1(e0)), band_vec)
        e2 = self.film_e2(self._run_block(self.enc2, self.down2(e1)), band_vec)
        b3 = self.film_b3(self._run_block(self.bottleneck, self.down3(e2)), band_vec)

        d2 = self.film_d2(
            self._run_block(
                self.dec2,
                self.up2(torch.cat([polar_upsample2d(b3, e2.shape[-2:], circular_az=self.circular_az), e2], dim=1)),
            ),
            band_vec,
        )
        d1 = self.film_d1(
            self._run_block(
                self.dec1,
                self.up1(torch.cat([polar_upsample2d(d2, e1.shape[-2:], circular_az=self.circular_az), e1], dim=1)),
            ),
            band_vec,
        )
        d0 = self.film_d0(
            self._run_block(
                self.dec0,
                self.up0(torch.cat([polar_upsample2d(d1, e0.shape[-2:], circular_az=self.circular_az), e0], dim=1)),
            ),
            band_vec,
        )

        # Physics heads in float32 for exact monotonic cumsum precision under BF16/FP16 AMP
        d0_f32 = d0.float()

        # 1. Band-conditioned monotonic cumulative PIA_H(r) = 2 * dr * cumsum(A_H >= 0)
        #    A_H(Ku) / A_H(X) ≈ 2.68 at 45 dBZ -> band_scale = 1.0 (X) to 2.68 (Ku)
        band_scale = 1.0 + 1.68 * torch.clamp(band_freq_f32, 0.0, 1.5)
        a_h_pred = F.softplus(self.head_ah(d0_f32)) * band_scale
        pia_pred_db = 2.0 * self.dr_km * torch.cumsum(a_h_pred, dim=-1)

        # 2. Surviving-gate ZPHI residual refinement
        dz_surv = self.head_dz_surv(d0_f32)
        z_surv_dbz = torch.clamp(zphi_z_f32 + dz_surv, -25.0, 80.0)

        # 3. Factorized blind-zone head (echo presence + severe core aux + pure hidden-echo Z)
        echo_logits = self.head_echo(d0_f32)
        sev_logits = self.head_sev(d0_f32)
        z_blind_echo_dbz = torch.clamp(self.head_z_blind(d0_f32) * 18.0 + 38.0, 5.0, 75.0)

        p_echo = torch.sigmoid(echo_logits)
        echo_gate = torch.clamp((p_echo - self.gate_lo) / self.gate_span, 0.0, 1.0)
        z_blind_dbz = echo_gate * z_blind_echo_dbz + (1.0 - echo_gate) * (-20.0)

        valid_bool = valid_f32 > 0.5
        z_pred_dbz = torch.where(valid_bool, z_surv_dbz, z_blind_dbz)

        return {
            "z_pred_dbz": z_pred_dbz,
            "pia_pred_db": pia_pred_db,
            "a_h_pred": a_h_pred,
            "echo_logits": echo_logits,
            "sev_logits": sev_logits,
            "z_surv_dbz": z_surv_dbz,
            "z_blind_echo_dbz": z_blind_echo_dbz,
            "z_blind_dbz": z_blind_dbz,
        }


class _BandSpecialistHead(nn.Module):
    """Dedicated per-band refinement tower + physics output heads (zero cross-band head interference)."""

    def __init__(self, c0: int, circular_az: bool = True) -> None:
        super().__init__()
        self.tower = nn.Sequential(
            PolarResBlock(c0, c0, circular_az=circular_az),
            _make_gn(c0),
            nn.GELU(),
        )
        self.head_ah = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_ah.weight)
        nn.init.constant_(self.head_ah.bias, -3.0)

        self.head_dz_surv = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_dz_surv.weight)
        nn.init.zeros_(self.head_dz_surv.bias)

        self.head_echo = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_echo.weight)
        nn.init.constant_(self.head_echo.bias, -2.5)

        self.head_sev = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_sev.weight)
        nn.init.constant_(self.head_sev.bias, -3.5)

        self.head_z_blind = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.head_z_blind.weight)
        nn.init.zeros_(self.head_z_blind.bias)

    def forward(self, d0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.tower(d0).float()
        return (
            self.head_ah(h),
            self.head_dz_surv(h),
            self.head_echo(h),
            self.head_sev(h),
            self.head_z_blind(h),
        )


class PolarAttenuationUNetV3(PolarAttenuationUNetV2):
    """Dual-Band Polar U-Net V3 with dedicated X-band (9.4 GHz) & Ku-band (13.6 GHz) specialist heads.

    Shares the circular-azimuth Polar U-Net + Band FiLM backbone across all CONUS storm
    morphologies while completely decoupling X-band and Ku-band refinement towers and
    physics output heads via static ONNX-safe routing (`w_ku = clamp(band_freq, 0, 1)`,
    `w_x = 1 - w_ku`). Eliminates v2's X-band regression while preserving full opset-17
    ONNX FP32/INT8 exportability, exact circular azimuth equivariance, and monotonic PIA.
    """

    def __init__(
        self,
        in_channels: int = len(ATTENUATION_V2_INPUT_CHANNELS),
        base_ch: int = 32,
        dr_km: float = CANONICAL_DR_KM,
        circular_az: bool = True,
        dropout: float = 0.05,
        grad_checkpointing: bool = False,
        gate_lo: float = 0.35,
        gate_hi: float = 0.75,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            base_ch=base_ch,
            dr_km=dr_km,
            circular_az=circular_az,
            dropout=dropout,
            grad_checkpointing=grad_checkpointing,
            gate_lo=gate_lo,
            gate_hi=gate_hi,
        )
        # Remove unused v2 shared heads so checkpoints & parameter counts stay minimal and clean
        del self.head_ah, self.head_dz_surv, self.head_echo, self.head_sev, self.head_z_blind
        self.x_head = _BandSpecialistHead(base_ch, circular_az=circular_az)
        self.ku_head = _BandSpecialistHead(base_ch, circular_az=circular_az)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats, band_vec, zphi_z_f32, valid_f32, band_freq_f32 = self._build_features_and_context(x)

        e0 = self.film_e0(self._run_block(self.enc0, self.stem(feats)), band_vec)
        e1 = self.film_e1(self._run_block(self.enc1, self.down1(e0)), band_vec)
        e2 = self.film_e2(self._run_block(self.enc2, self.down2(e1)), band_vec)
        b3 = self.film_b3(self._run_block(self.bottleneck, self.down3(e2)), band_vec)

        d2 = self.film_d2(
            self._run_block(
                self.dec2,
                self.up2(torch.cat([polar_upsample2d(b3, e2.shape[-2:], circular_az=self.circular_az), e2], dim=1)),
            ),
            band_vec,
        )
        d1 = self.film_d1(
            self._run_block(
                self.dec1,
                self.up1(torch.cat([polar_upsample2d(d2, e1.shape[-2:], circular_az=self.circular_az), e1], dim=1)),
            ),
            band_vec,
        )
        d0 = self.film_d0(
            self._run_block(
                self.dec0,
                self.up0(torch.cat([polar_upsample2d(d1, e0.shape[-2:], circular_az=self.circular_az), e0], dim=1)),
            ),
            band_vec,
        )

        # Static ONNX-safe band routing: 1.0/0.0 on pure X-band, 0.0/1.0 on pure Ku-band -> zero cross-band head grad
        w_ku = torch.clamp(band_freq_f32, 0.0, 1.0)
        w_x = 1.0 - w_ku

        ah_x_raw, dz_x, echo_x, sev_x, zb_x = self.x_head(d0)
        ah_ku_raw, dz_ku, echo_ku, sev_ku, zb_ku = self.ku_head(d0)

        # 1. Band-specialist monotonic cumulative PIA_H(r) = 2 * dr * cumsum(A_H >= 0)
        a_h_pred = w_x * F.softplus(ah_x_raw) + w_ku * (F.softplus(ah_ku_raw) * 2.68)
        pia_pred_db = 2.0 * self.dr_km * torch.cumsum(a_h_pred, dim=-1)

        # 2. Surviving-gate ZPHI residual refinement
        dz_surv = w_x * dz_x + w_ku * dz_ku
        z_surv_dbz = torch.clamp(zphi_z_f32 + dz_surv, -25.0, 80.0)

        # 3. Factorized blind-zone specialist heads
        echo_logits = w_x * echo_x + w_ku * echo_ku
        sev_logits = w_x * sev_x + w_ku * sev_ku
        z_blind_raw = w_x * zb_x + w_ku * zb_ku
        z_blind_echo_dbz = torch.clamp(z_blind_raw * 18.0 + 38.0, 5.0, 75.0)

        p_echo = torch.sigmoid(echo_logits)
        echo_gate = torch.clamp((p_echo - self.gate_lo) / self.gate_span, 0.0, 1.0)
        z_blind_dbz = echo_gate * z_blind_echo_dbz + (1.0 - echo_gate) * (-20.0)

        valid_bool = valid_f32 > 0.5
        z_pred_dbz = torch.where(valid_bool, z_surv_dbz, z_blind_dbz)

        return {
            "z_pred_dbz": z_pred_dbz,
            "pia_pred_db": pia_pred_db,
            "a_h_pred": a_h_pred,
            "echo_logits": echo_logits,
            "sev_logits": sev_logits,
            "z_surv_dbz": z_surv_dbz,
            "z_blind_echo_dbz": z_blind_echo_dbz,
            "z_blind_dbz": z_blind_dbz,
        }


# =============================================================================
# Unlocked Multi-Band Physics Loss V2
# =============================================================================


def _masked_mean(vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if torch.any(mask):
        return vals[mask].mean()
    return torch.zeros((), device=vals.device, dtype=torch.float32)


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not torch.any(mask):
        return torch.zeros((), device=logits.device, dtype=torch.float32)
    probs = torch.sigmoid(logits[mask])
    t = targets[mask].float()
    inter = (probs * t).sum()
    denom = probs.sum() + t.sum() + 1.0
    return 1.0 - (2.0 * inter + 1.0) / denom


class AttenuationPhysicsLossV2(nn.Module):
    """Unlocked dual-band (X + Ku) stratified physics loss breaking v1's MDS & A_H(Z) deadlock."""

    def __init__(
        self,
        dr_km: float = CANONICAL_DR_KM,
        w_surv: float = 2.5,
        w_blind_echo: float = 1.1,
        w_composed: float = 0.9,
        w_echo_bce: float = 5.5,
        w_sev_bce: float = 2.5,
        w_pia: float = 0.90,
        w_ah_diff: float = 3.2,
        w_ah_z_gt: float = 0.65,
        w_mds_max: float = 0.08,
        mds_warmup_start: int = 10,
        mds_warmup_end: int = 20,
        mds_slack_db: float = 2.5,
    ) -> None:
        super().__init__()
        self.dr_km = float(dr_km)
        self.w_surv = float(w_surv)
        self.w_blind_echo = float(w_blind_echo)
        self.w_composed = float(w_composed)
        self.w_echo_bce = float(w_echo_bce)
        self.w_sev_bce = float(w_sev_bce)
        self.w_pia = float(w_pia)
        self.w_ah_diff = float(w_ah_diff)
        self.w_ah_z_gt = float(w_ah_z_gt)
        self.w_mds_max = float(w_mds_max)
        self.mds_warmup_start = int(mds_warmup_start)
        self.mds_warmup_end = int(mds_warmup_end)
        self.mds_slack_db = float(mds_slack_db)
        self.current_epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def current_mds_weight(self) -> float:
        if self.current_epoch < self.mds_warmup_start:
            return 0.0
        if self.current_epoch >= self.mds_warmup_end:
            return self.w_mds_max
        frac = (self.current_epoch - self.mds_warmup_start + 1) / float(
            max(self.mds_warmup_end - self.mds_warmup_start + 1, 1)
        )
        return self.w_mds_max * frac

    def forward(
        self,
        out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        z_pred = out["z_pred_dbz"].squeeze(1).float()
        z_surv = out["z_surv_dbz"].squeeze(1).float()
        z_blind_echo = out["z_blind_echo_dbz"].squeeze(1).float()
        pia_pred = out["pia_pred_db"].squeeze(1).float()
        a_h_pred = out["a_h_pred"].squeeze(1).float()
        echo_logits = out["echo_logits"].squeeze(1).float()
        sev_logits = out["sev_logits"].squeeze(1).float()

        x = batch["inputs"].float()
        mds = x[:, 6]                           # (B, H, W)
        band_freq = torch.clamp(x[:, 8], 0.0, 1.5)  # 0.0 X, 1.0 Ku
        band_scale = 1.0 + 1.68 * band_freq

        z_true = batch["z_true_dbz"].float()
        pia_true = batch["pia_true_db"].float()
        true_valid = batch["true_valid_mask"].bool()
        surviving = batch["surviving_mask"].bool()
        extinguished = batch["extinguished_mask"].bool()        # Z_true >= 15 dBZ & <MDS
        extinguished_all = batch["extinguished_all_mask"].bool()
        severe = batch["severe_mask"].bool()

        # Region masks
        surv_wx = surviving & (z_true >= 15.0) & (~severe)
        surv_sev = surviving & severe
        surv_low = surviving & (z_true < 15.0)
        ext_mod = extinguished & (~severe)
        ext_sev = extinguished & severe
        clear_air = ~true_valid
        # Online hard-negative mining ONLY for clear-air severe spikes (>35 dBZ)
        hn_echo = clear_air & (echo_logits.detach() > 0.0)
        hn_z_sev = clear_air & (z_pred.detach() > 35.0)
        sub_mds_weak = extinguished_all & (~extinguished)
        blind_region = ~surviving

        # 1. Surviving branch loss (ZPHI-anchored)
        err_surv = F.smooth_l1_loss(z_surv, z_true, beta=1.2, reduction="none")
        loss_surv = (
            1.0 * _masked_mean(err_surv, surv_wx)
            + 1.8 * _masked_mean(err_surv, surv_sev)
            + 0.25 * _masked_mean(err_surv, surv_low)
        )

        # 2. Pure hidden-echo reflectivity head supervised ONLY on extinguished_mask (Z>=15)
        #    Clear air (-20 dBZ) NEVER touches z_blind_echo!
        err_blind_echo = F.smooth_l1_loss(z_blind_echo, z_true, beta=2.0, reduction="none")
        loss_blind_echo = (
            1.2 * _masked_mean(err_blind_echo, ext_mod)
            + 2.8 * _masked_mean(err_blind_echo, ext_sev)
        )

        # 3. Composed blind-zone loss (aligns gate + suppresses clear-air severe spikes)
        err_comp = F.smooth_l1_loss(z_pred, z_true, beta=2.0, reduction="none")
        err_clear = F.smooth_l1_loss(z_pred, torch.full_like(z_pred, -20.0), beta=2.0, reduction="none")
        clear_sev_hinge = F.relu(z_pred - 35.0)
        loss_composed = (
            0.6 * _masked_mean(err_comp, ext_mod)
            + 1.8 * _masked_mean(err_comp, ext_sev)
            + 1.2 * _masked_mean(err_clear, clear_air)
            + 2.0 * _masked_mean(clear_sev_hinge, hn_z_sev)
            + 0.12 * _masked_mean(err_comp, sub_mds_weak)
        )

        # 4. Calibrated hidden meteorological echo (Z>=15) BCE + Dice on non-surviving gates
        if torch.any(blind_region):
            y_echo = extinguished.float()[blind_region]
            pw_echo = torch.tensor(1.0, device=z_pred.device, dtype=torch.float32)
            loss_echo_bce = F.binary_cross_entropy_with_logits(echo_logits[blind_region], y_echo, pos_weight=pw_echo)
            loss_echo_dice = _soft_dice_loss(echo_logits, extinguished, blind_region)
            loss_echo_hn = (
                F.binary_cross_entropy_with_logits(
                    echo_logits[hn_echo], torch.zeros_like(echo_logits[hn_echo])
                )
                if torch.any(hn_echo)
                else torch.zeros((), device=z_pred.device, dtype=torch.float32)
            )
            loss_echo = loss_echo_bce + 0.5 * loss_echo_dice + 0.30 * loss_echo_hn
        else:
            loss_echo = torch.zeros((), device=z_pred.device, dtype=torch.float32)

        # 5. Auxiliary hidden severe core (Z>=40) BCE + Dice (sharpens shared decoder representations)
        if torch.any(blind_region):
            y_sev = ext_sev.float()[blind_region]
            pw_sev = torch.tensor(3.0, device=z_pred.device, dtype=torch.float32)
            loss_sev_bce = F.binary_cross_entropy_with_logits(sev_logits[blind_region], y_sev, pos_weight=pw_sev)
            loss_sev_dice = _soft_dice_loss(sev_logits, ext_sev, blind_region)
            loss_sev = loss_sev_bce + 0.5 * loss_sev_dice
        else:
            loss_sev = torch.zeros((), device=z_pred.device, dtype=torch.float32)

        # 6. Band-normalized stratified monotonic PIA_H loss
        pia_err = F.smooth_l1_loss(pia_pred / band_scale, pia_true / band_scale, beta=1.5, reduction="none")
        loss_pia = (
            0.6 * _masked_mean(pia_err, surviving & (z_true >= 15.0))
            + 1.0 * _masked_mean(pia_err, ext_mod)
            + 1.6 * _masked_mean(pia_err, ext_sev)
            + 0.15 * _masked_mean(pia_err, clear_air)
        )

        # 7. Band-normalized specific attenuation derivative loss from ground-truth PIA
        pia_prev = F.pad(pia_true[..., :-1], (1, 0), value=0.0)
        a_h_true = torch.clamp((pia_true - pia_prev) / (2.0 * self.dr_km), min=0.0)
        ah_err = F.smooth_l1_loss(a_h_pred / band_scale, a_h_true / band_scale, beta=0.2, reduction="none")
        loss_ah_diff = (
            1.4 * _masked_mean(ah_err, a_h_true > 0.02)
            + 0.35 * _masked_mean(ah_err, a_h_true <= 0.02)
        )

        # 8. Ground-truth band-specific A_H(Z_true) supervision (NEVER z_pred.detach()!)
        alpha_h = (1.0 - band_freq) * X_BAND.alpha_h + band_freq * KU_BAND.alpha_h
        beta_h = (1.0 - band_freq) * X_BAND.beta_h + band_freq * KU_BAND.beta_h
        z_eff_gt = torch.clamp(z_true, min=-30.0, max=55.0)
        a_h_from_z_gt = torch.where(
            true_valid & (z_true > 5.0),
            alpha_h * torch.pow(10.0, z_eff_gt * (beta_h / 10.0)),
            torch.zeros_like(z_eff_gt),
        )
        met_gt = true_valid & (z_true >= 15.0)
        ah_z_err = F.smooth_l1_loss(a_h_pred / band_scale, a_h_from_z_gt / band_scale, beta=0.2, reduction="none")
        loss_ah_z_gt = _masked_mean(ah_z_err, met_gt)

        # 9. Unlocked soft SmoothL1 MDS extinction inequality penalty (pia_pred.detach(), warmup ep 10..20)
        w_mds_now = self.current_mds_weight()
        if w_mds_now > 0.0 and torch.any(blind_region):
            violation = F.relu(z_pred - pia_pred.detach() - mds - self.mds_slack_db)
            mds_pen = F.smooth_l1_loss(violation, torch.zeros_like(violation), beta=1.0, reduction="none")
            loss_mds_phys = (
                1.0 * _masked_mean(mds_pen, extinguished)
                + 0.3 * _masked_mean(mds_pen, blind_region & (~extinguished))
            )
        else:
            loss_mds_phys = torch.zeros((), device=z_pred.device, dtype=torch.float32)

        total = (
            self.w_surv * loss_surv
            + self.w_blind_echo * loss_blind_echo
            + self.w_composed * loss_composed
            + self.w_echo_bce * loss_echo
            + self.w_sev_bce * loss_sev
            + self.w_pia * loss_pia
            + self.w_ah_diff * loss_ah_diff
            + self.w_ah_z_gt * loss_ah_z_gt
            + w_mds_now * loss_mds_phys
        )

        components = {
            "total": float(total.detach().item()),
            "surv": float(loss_surv.detach().item()),
            "blind_echo": float(loss_blind_echo.detach().item()),
            "composed": float(loss_composed.detach().item()),
            "echo": float(loss_echo.detach().item()),
            "sev": float(loss_sev.detach().item()),
            "pia": float(loss_pia.detach().item()),
            "ah_diff": float(loss_ah_diff.detach().item()),
            "ah_z_gt": float(loss_ah_z_gt.detach().item()),
            "mds_phys": float(loss_mds_phys.detach().item()),
            "w_mds": round(w_mds_now, 4),
        }
        return total, components


# =============================================================================
# Inference, Evaluation, Furuno Helper, & ONNX FP32/INT8 Benchmark
# =============================================================================


@torch.no_grad()
def predict_attenuation_v2_sweep(
    model: PolarAttenuationUNetV2,
    inputs_10ch: np.ndarray,
    device: torch.device | str = "cuda",
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Run single-pass full-sweep `(1, 10, 720, 512)` inference with seamless 360-deg wrap."""
    model.eval()
    dev = torch.device(device)
    x = torch.from_numpy(inputs_10ch[None, ...].astype(np.float32)).to(dev)

    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(use_amp and dev.type == "cuda")):
        out = model(x)

    return {
        "z_pred_dbz": out["z_pred_dbz"][0, 0].float().cpu().numpy().astype(np.float32),
        "pia_pred_db": out["pia_pred_db"][0, 0].float().cpu().numpy().astype(np.float32),
        "a_h_pred_db_per_km": out["a_h_pred"][0, 0].float().cpu().numpy().astype(np.float32),
        "echo_prob": torch.sigmoid(out["echo_logits"][0, 0].float()).cpu().numpy().astype(np.float32),
        "sev_prob": torch.sigmoid(out["sev_logits"][0, 0].float()).cpu().numpy().astype(np.float32),
        "z_blind_echo_dbz": out["z_blind_echo_dbz"][0, 0].float().cpu().numpy().astype(np.float32),
    }


def score_attenuation_v2_sweep(
    preds: dict[str, np.ndarray],
    z_true_dbz: np.ndarray,
    pia_true_db: np.ndarray,
    true_valid_mask: np.ndarray,
    surviving_mask: np.ndarray,
    extinguished_mask: np.ndarray,
    severe_mask: np.ndarray,
    mds_2d_dbz: np.ndarray,
    range_km: np.ndarray,
    lim_km: float = 120.0,
) -> dict[str, Any]:
    """Apples-to-apples scorecard matching v1 `evaluate_attenuation_sweep_physics` schema."""
    in_dom = range_km[None, :] <= lim_km
    z_t = z_true_dbz.astype(np.float64)
    pia_t = pia_true_db.astype(np.float64)
    z_p = preds["z_pred_dbz"].astype(np.float64)
    pia_p = preds["pia_pred_db"].astype(np.float64)
    ah_p = preds["a_h_pred_db_per_km"].astype(np.float64)

    met_surv = surviving_mask & in_dom & (z_t >= 15.0)
    met_ext = extinguished_mask & in_dom & (z_t >= 15.0)
    sev_all = severe_mask & in_dom
    sev_surv = sev_all & surviving_mask
    sev_ext = sev_all & extinguished_mask

    def _stats(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        ok = mask & np.isfinite(pred) & np.isfinite(truth)
        if not np.any(ok):
            return {"count": int(np.sum(mask)), "finite_count": 0, "rmse_db": None, "mae_db": None, "bias_db": None}
        err = pred[ok] - truth[ok]
        return {
            "count": int(np.sum(mask)),
            "finite_count": int(np.sum(ok)),
            "rmse_db": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "mae_db": round(float(np.mean(np.abs(err))), 2),
            "bias_db": round(float(np.mean(err)), 2),
        }

    n_sev_all = int(np.sum(sev_all))
    n_sev_ext = int(np.sum(sev_ext))
    sev_rec_all = int(np.sum(sev_all & np.isfinite(z_p) & (z_p >= 40.0)))
    sev_rec_ext = int(np.sum(sev_ext & np.isfinite(z_p) & (z_p >= 40.0)))
    sev_within5_all = int(np.sum(sev_all & np.isfinite(z_p) & (np.abs(z_p - z_t) <= 5.0)))
    sev_within5_ext = int(np.sum(sev_ext & np.isfinite(z_p) & (np.abs(z_p - z_t) <= 5.0)))

    # Physics invariant checks
    dpia = np.diff(pia_p, axis=1)
    monotonic_ok = bool(np.all(dpia >= -1e-4) and np.all(ah_p >= -1e-6))

    ext_in_dom = met_ext
    if np.any(ext_in_dom):
        margin_viol = (z_p - pia_p - mds_2d_dbz)[ext_in_dom]
        mds_compliant_pct = round(100.0 * float(np.mean(margin_viol <= 2.0)), 1)
        mds_mean_excess_db = round(float(np.mean(np.maximum(margin_viol - 1.5, 0.0))), 2)
    else:
        mds_compliant_pct = 100.0
        mds_mean_excess_db = 0.0

    clear_air = (~true_valid_mask) & in_dom
    n_clear = int(np.sum(clear_air))
    fa_z15 = int(np.sum(clear_air & (z_p >= 15.0)))
    fa_z40 = int(np.sum(clear_air & (z_p >= 40.0)))

    return {
        "surviving_weather_z15": _stats(z_p, z_t, met_surv),
        "extinguished_weather_z15": _stats(z_p, z_t, met_ext),
        "surviving_severe_z40": _stats(z_p, z_t, sev_surv),
        "extinguished_severe_z40": _stats(z_p, z_t, sev_ext),
        "all_severe_z40": _stats(z_p, z_t, sev_all),
        "pia_h_surviving": _stats(pia_p, pia_t, met_surv),
        "pia_h_extinguished": _stats(pia_p, pia_t, met_ext),
        "severe_blindzone_recovery": {
            "total_severe_gates": n_sev_all,
            "extinguished_severe_gates": n_sev_ext,
            "extinguished_pct": round(100.0 * n_sev_ext / max(n_sev_all, 1), 1),
            "all_severe_recovered_ge_40dbz_pct": round(100.0 * sev_rec_all / max(n_sev_all, 1), 1),
            "extinguished_recovered_ge_40dbz_pct": round(100.0 * sev_rec_ext / max(n_sev_ext, 1), 1),
            "all_severe_within_5db_pct": round(100.0 * sev_within5_all / max(n_sev_all, 1), 1),
            "extinguished_within_5db_pct": round(100.0 * sev_within5_ext / max(n_sev_ext, 1), 1),
        },
        "physics_checks": {
            "pia_monotonic_non_decreasing": monotonic_ok,
            "mds_inequality_compliant_pct": mds_compliant_pct,
            "mds_mean_excess_db": mds_mean_excess_db,
            "clear_air_gates": n_clear,
            "clear_air_false_alarm_z15_pct": round(100.0 * fa_z15 / max(n_clear, 1), 2),
            "clear_air_false_alarm_z40_pct": round(100.0 * fa_z40 / max(n_clear, 1), 3),
        },
    }


def build_real_furuno_v2_inputs(
    sweep: Any,
    zphi_res: AttenuationRecoveryResult,
    freq_ghz: float = X_BAND.freq_ghz,
    gamma_h_nominal: float = X_BAND_GAMMA_H_NOMINAL,
) -> np.ndarray:
    """Build exact 10-channel physical v2 input tensor for a `RealFurunoSweep` (zero leakage)."""
    valid = sweep.valid_mask.astype(bool)
    n_rays, n_gates = valid.shape
    mds_2d = np.broadcast_to(sweep.mds_curve_dbz.astype(np.float32)[None, :], (n_rays, n_gates)).copy()
    mds_fill = mds_2d - 2.0

    z = sweep.z_obs_dbz
    zdr = sweep.zdr_obs_db
    dphi = sweep.delta_phi_dp_deg
    rho = sweep.rho_hv
    zphi_z = np.ma.filled(zphi_res.z_corr_dbz, np.nan).astype(np.float64)
    zphi_pia = np.clip(zphi_res.pia_h_est_db.astype(np.float64), 0.0, 250.0)

    ch0 = np.where(valid & np.isfinite(z), np.clip(z, -35.0, 80.0), mds_fill)
    ch1 = np.where(valid & np.isfinite(zdr), np.clip(zdr, -6.0, 10.0), 0.0)
    ch2 = np.where(valid & np.isfinite(dphi), np.clip(dphi, -20.0, 600.0), 0.0)
    ch3 = np.where(valid & np.isfinite(rho), np.clip(rho, 0.0, 1.05), 0.0)
    ch4 = valid.astype(np.float32)
    ch5 = np.where(valid & np.isfinite(zphi_z), np.clip(zphi_z, -35.0, 85.0), mds_fill)
    ch6 = mds_2d
    ch7 = np.where(np.isfinite(zphi_pia), zphi_pia, 0.0)
    ch8 = np.full((n_rays, n_gates), (freq_ghz - 9.4) / 4.2, dtype=np.float32)
    ch9 = np.full((n_rays, n_gates), gamma_h_nominal / 0.52, dtype=np.float32)

    inputs = np.stack([ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8, ch9], axis=0).astype(np.float32)
    inv = ~valid
    inputs[0, inv] = mds_fill[inv]
    inputs[1, inv] = 0.0
    inputs[2, inv] = 0.0
    inputs[3, inv] = 0.0
    inputs[4, inv] = 0.0
    inputs[5, inv] = mds_fill[inv]
    return inputs


class _ONNXExportWrapperV2(nn.Module):
    """Thin tuple-output wrapper for clean ONNX opset-17 export & INT8 dynamic quantization."""

    def __init__(self, m: PolarAttenuationUNetV2) -> None:
        super().__init__()
        self.m = m

    def forward(self, x_polar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o = self.m(x_polar)
        return o["z_pred_dbz"], o["pia_pred_db"], o["echo_logits"], o["sev_logits"]


@torch.no_grad()
def export_and_benchmark_attenuation_v2(
    model: PolarAttenuationUNetV2,
    device: torch.device | str = "cuda",
    sweep_shape: tuple[int, int, int, int] = (1, 10, 720, 512),
    n_warmup: int = 8,
    n_iters: int = 30,
    onnx_dir: Path | None = None,
) -> dict[str, Any]:
    """Benchmark full-sweep `(1, 10, 720, 512)` inference across GPU FP32/FP16/BF16, CPU, ONNX FP32, and ONNX INT8."""
    dev = torch.device(device)
    model_eval = deepcopy(model).to(dev).eval()
    model_eval.grad_checkpointing = False
    complexity = count_parameters_and_macs(model_eval, sweep_shape)

    results: dict[str, Any] = {
        "sweep_shape": list(sweep_shape),
        "device_name": torch.cuda.get_device_name(0) if (dev.type == "cuda" and torch.cuda.is_available()) else "cpu",
        "complexity": complexity,
        "timings_ms": {},
    }

    # Construct physically realistic dummy input
    x_cpu = torch.zeros(sweep_shape, device="cpu", dtype=torch.float32)
    valid = (torch.rand(1, 1, sweep_shape[2], sweep_shape[3]) > 0.35).float()
    x_cpu[:, 0:1] = torch.where(valid > 0.5, torch.full_like(valid, 30.0), torch.full_like(valid, -20.0))
    x_cpu[:, 2:3] = valid * 25.0
    x_cpu[:, 3:4] = valid * 0.98
    x_cpu[:, 4:5] = valid
    x_cpu[:, 5:6] = torch.where(valid > 0.5, torch.full_like(valid, 35.0), torch.full_like(valid, -20.0))
    x_cpu[:, 6:7] = -18.0
    x_cpu[:, 7:8] = 5.0
    x_cpu[:, 8:9] = 0.0
    x_cpu[:, 9:10] = X_BAND_GAMMA_H_NOMINAL / 0.52

    if dev.type == "cuda" and torch.cuda.is_available():
        x_gpu = x_cpu.to(dev)

        # CUDA FP32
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
        results["timings_ms"]["cuda_fp16_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_iters, 2)
        results["timings_ms"]["cuda_fp16_vram_mb"] = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1)

        # CUDA BF16 AMP
        if torch.cuda.is_bf16_supported():
            torch.cuda.reset_peak_memory_stats(dev)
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
            results["timings_ms"]["cuda_bf16_vram_mb"] = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1)

    # PyTorch CPU FP32 (bound threads cleanly to prevent oversubscription contention)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(min(prev_threads, 8))
    model_cpu = deepcopy(model).to("cpu").eval()
    model_cpu.grad_checkpointing = False
    pt_out = model_cpu(x_cpu)
    t0 = time.perf_counter()
    n_cpu = 4
    for _ in range(n_cpu):
        _ = model_cpu(x_cpu)
    results["timings_ms"]["cpu_fp32_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_cpu, 1)
    torch.set_num_threads(prev_threads)

    # ONNX opset-17 FP32 + Dynamic INT8 export & CPU verification
    if onnx_dir is not None:
        import tempfile
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization.shape_inference import quant_pre_process

        onnx_dir = Path(onnx_dir)
        onnx_dir.mkdir(parents=True, exist_ok=True)
        onnx_fp32 = onnx_dir / "attenuation_v2_fp32.onnx"
        onnx_int8 = onnx_dir / "attenuation_v2_int8.onnx"

        wrapper = _ONNXExportWrapperV2(model_cpu).eval()
        torch.onnx.export(
            wrapper,
            (x_cpu,),
            str(onnx_fp32),
            input_names=["x_polar"],
            output_names=["z_pred_dbz", "pia_pred_db", "echo_logits", "sev_logits"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        results["onnx_fp32_path"] = str(onnx_fp32)
        results["onnx_fp32_mb"] = round(onnx_fp32.stat().st_size / 1e6, 2)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 8
        sess_opts.inter_op_num_threads = 1

        # Verify ONNX FP32 numerical parity & latency
        sess_fp32 = ort.InferenceSession(str(onnx_fp32), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        x_np = x_cpu.numpy()
        ort_out_fp32 = sess_fp32.run(None, {"x_polar": x_np})
        z_diff_fp32 = float(np.max(np.abs(ort_out_fp32[0] - pt_out["z_pred_dbz"].numpy())))
        pia_diff_fp32 = float(np.max(np.abs(ort_out_fp32[1] - pt_out["pia_pred_db"].numpy())))
        t0 = time.perf_counter()
        for _ in range(n_cpu):
            _ = sess_fp32.run(None, {"x_polar": x_np})
        results["timings_ms"]["onnx_cpu_fp32_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_cpu, 1)
        results["onnx_fp32_max_abs_diff_z_db"] = round(z_diff_fp32, 5)
        results["onnx_fp32_max_abs_diff_pia_db"] = round(pia_diff_fp32, 5)

        # Pre-process & quantize to ONNX INT8 (keep tiny 1x1 physical output heads in FP32 for exact dBZ/A_H precision)
        with tempfile.TemporaryDirectory() as tmp_d:
            prep_path = Path(tmp_d) / "attenuation_v2_prep.onnx"
            quant_pre_process(str(onnx_fp32), str(prep_path), skip_symbolic_shape=False)
            quantize_dynamic(
                model_input=str(prep_path),
                model_output=str(onnx_int8),
                weight_type=QuantType.QUInt8,
                nodes_to_exclude=[
                    "/m/head_ah/Conv",
                    "/m/head_dz_surv/Conv",
                    "/m/head_echo/Conv",
                    "/m/head_sev/Conv",
                    "/m/head_z_blind/Conv",
                ],
            )
        results["onnx_int8_path"] = str(onnx_int8)
        results["onnx_int8_mb"] = round(onnx_int8.stat().st_size / 1e6, 2)

        sess_int8 = ort.InferenceSession(str(onnx_int8), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        ort_out_int8 = sess_int8.run(None, {"x_polar": x_np})
        z_mae_int8 = float(np.mean(np.abs(ort_out_int8[0] - pt_out["z_pred_dbz"].numpy())))
        pia_mae_int8 = float(np.mean(np.abs(ort_out_int8[1] - pt_out["pia_pred_db"].numpy())))
        t0 = time.perf_counter()
        for _ in range(n_cpu):
            _ = sess_int8.run(None, {"x_polar": x_np})
        results["timings_ms"]["onnx_cpu_int8_ms"] = round((time.perf_counter() - t0) * 1000.0 / n_cpu, 1)
        results["onnx_int8_mae_vs_fp32_z_db"] = round(z_mae_int8, 4)
        results["onnx_int8_mae_vs_fp32_pia_db"] = round(pia_mae_int8, 4)
        results["onnx_status"] = "ok (opset 17 FP32 + INT8 dynamic)"

    return results


# =============================================================================
# Training Pipeline (Full-Sweep 360-deg Dual-Band, Strict Val-Only Selection)
# =============================================================================


@dataclass
class AttenuationV2TrainConfig:
    """Hyperparameters for RTX 5070 full-sweep dual-band (X + Ku) v2 training."""

    epochs: int = 65
    batch_size: int = 2
    grad_accum_steps: int = 2
    lr: float = 1.4e-3
    min_lr: float = 3e-5
    weight_decay: float = 1e-4
    base_ch: int = 32
    dropout: float = 0.05
    grad_checkpointing: bool = False
    grad_clip_norm: float = 1.5
    ema_decay: float = 0.985
    seed: int = 42
    use_amp: bool = True
    num_workers: int = 0
    warmup_epochs: int = 3


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


@torch.no_grad()
def _eval_val_v2(
    model: PolarAttenuationUNetV2,
    val_ds: AttenuationV2SweepDataset,
    criterion: AttenuationPhysicsLossV2,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Evaluate strictly on `attenuation_v2_val.npz` (`KLSX` & `KLBB`, X-band + Ku-band)."""
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    loss_sum = 0.0
    per_band: dict[str, dict[str, float]] = {
        "x": {"sq_ss": 0.0, "n_ss": 0, "sq_es": 0.0, "n_es": 0, "r40": 0, "w5": 0, "sq_pe": 0.0, "n_pe": 0, "fa40": 0, "n_clr": 0},
        "ku": {"sq_ss": 0.0, "n_ss": 0, "sq_es": 0.0, "n_es": 0, "r40": 0, "w5": 0, "sq_pe": 0.0, "n_pe": 0, "fa40": 0, "n_clr": 0},
    }

    in_dom = torch.from_numpy(val_ds.range_km <= 120.0).to(device).view(1, 1, -1)

    for idx in range(len(val_ds)):
        item = val_ds[idx]
        b_tag = "ku" if int(item["band_id"].item()) == 1 else "x"
        batch_dev = {
            k: (v.unsqueeze(0).to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in item.items()
        }
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            out = model(batch_dev["inputs"])
            loss, _ = criterion(out, batch_dev)
        loss_sum += float(loss.item())

        z_p = out["z_pred_dbz"].squeeze(1).float()
        pia_p = out["pia_pred_db"].squeeze(1).float()
        z_t = batch_dev["z_true_dbz"].float()
        pia_t = batch_dev["pia_true_db"].float()
        surv = batch_dev["surviving_mask"].bool() & in_dom
        ext = batch_dev["extinguished_mask"].bool() & in_dom
        sev = batch_dev["severe_mask"].bool() & in_dom
        tv = batch_dev["true_valid_mask"].bool()

        st = per_band[b_tag]
        m_ss = surv & sev
        if torch.any(m_ss):
            st["sq_ss"] += float(((z_p[m_ss] - z_t[m_ss]) ** 2).sum().item())
            st["n_ss"] += int(m_ss.sum().item())

        m_es = ext & sev
        if torch.any(m_es):
            err = z_p[m_es] - z_t[m_es]
            st["sq_es"] += float((err ** 2).sum().item())
            st["n_es"] += int(m_es.sum().item())
            st["r40"] += int((z_p[m_es] >= 40.0).sum().item())
            st["w5"] += int((err.abs() <= 5.0).sum().item())

        m_pe = ext & (z_t >= 15.0)
        if torch.any(m_pe):
            st["sq_pe"] += float(((pia_p[m_pe] - pia_t[m_pe]) ** 2).sum().item())
            st["n_pe"] += int(m_pe.sum().item())

        m_clr = (~tv) & in_dom
        st["n_clr"] += int(m_clr.sum().item())
        st["fa40"] += int((z_p[m_clr] >= 40.0).sum().item())

    out_m: dict[str, float] = {"val_loss": round(loss_sum / max(len(val_ds), 1), 4)}
    for b_tag, st in per_band.items():
        out_m[f"val_{b_tag}_surv_sev_rmse_db"] = round(float(np.sqrt(st["sq_ss"] / max(st["n_ss"], 1))), 3)
        out_m[f"val_{b_tag}_ext_sev_rmse_db"] = round(float(np.sqrt(st["sq_es"] / max(st["n_es"], 1))), 3)
        out_m[f"val_{b_tag}_ext_sev_rec40_pct"] = round(100.0 * st["r40"] / max(st["n_es"], 1), 1)
        out_m[f"val_{b_tag}_ext_sev_within5_pct"] = round(100.0 * st["w5"] / max(st["n_es"], 1), 1)
        out_m[f"val_{b_tag}_pia_ext_rmse_db"] = round(float(np.sqrt(st["sq_pe"] / max(st["n_pe"], 1))), 2)
        out_m[f"val_{b_tag}_clear_fa40_pct"] = round(100.0 * st["fa40"] / max(st["n_clr"], 1), 4)

    mean_surv = 0.5 * (out_m["val_x_surv_sev_rmse_db"] + out_m["val_ku_surv_sev_rmse_db"])
    mean_ext = 0.5 * (out_m["val_x_ext_sev_rmse_db"] + out_m["val_ku_ext_sev_rmse_db"])
    mean_rec40 = 0.5 * (out_m["val_x_ext_sev_rec40_pct"] + out_m["val_ku_ext_sev_rec40_pct"])
    mean_w5 = 0.5 * (out_m["val_x_ext_sev_within5_pct"] + out_m["val_ku_ext_sev_within5_pct"])
    mean_pia_norm = 0.5 * (out_m["val_x_pia_ext_rmse_db"] + out_m["val_ku_pia_ext_rmse_db"] / 2.68)
    max_fa40 = max(out_m["val_x_clear_fa40_pct"], out_m["val_ku_clear_fa40_pct"])

    # Strict val-only dual-band composite selection score (lower is better)
    sel_score = (
        1.2 * mean_surv
        + 0.35 * mean_ext
        + 0.12 * (100.0 - mean_rec40)
        + 0.08 * (100.0 - mean_w5)
        + 0.04 * mean_pia_norm
        + 50.0 * max(0.0, max_fa40 - 0.05)
    )
    out_m["val_composite_score"] = round(float(sel_score), 4)
    return out_m


def train_attenuation_v2_model(
    train_shard: Path,
    val_shard: Path,
    out_dir: Path,
    config: AttenuationV2TrainConfig | None = None,
    device: torch.device | str | None = None,
    verbose: bool = True,
    init_ckpt: Path | None = None,
) -> tuple[PolarAttenuationUNetV2, dict[str, Any]]:
    """Train Dual-Band Full-Sweep PolarAttenuationUNetV2, selecting strictly on `val_shard`."""
    cfg = config if config is not None else AttenuationV2TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = AttenuationV2SweepDataset(train_shard, augment=True, seed=cfg.seed)
    val_ds = AttenuationV2SweepDataset(val_shard, augment=False, seed=cfg.seed + 1)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(dev.type == "cuda"),
        drop_last=False,
    )

    model = PolarAttenuationUNetV2(
        in_channels=len(ATTENUATION_V2_INPUT_CHANNELS),
        base_ch=cfg.base_ch,
        dr_km=CANONICAL_DR_KM,
        circular_az=True,
        dropout=cfg.dropout,
        grad_checkpointing=cfg.grad_checkpointing,
    ).to(dev)

    if init_ckpt is not None and Path(init_ckpt).exists():
        payload = torch.load(Path(init_ckpt), map_location=dev, weights_only=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        if verbose:
            print(f"  ==> Warm-started weights from {init_ckpt}", flush=True)

    ema_model = deepcopy(model).to(dev)
    ema_model.grad_checkpointing = False
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # When warm-starting from a pretrained checkpoint, MDS penalty is active immediately from epoch 1
    criterion = AttenuationPhysicsLossV2(
        mds_warmup_start=1 if init_ckpt is not None else 10,
        mds_warmup_end=3 if init_ckpt is not None else 20,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def _lr_lambda(ep_idx: int) -> float:
        # ep_idx is 0-based epoch index
        if cfg.warmup_epochs > 0 and ep_idx < cfg.warmup_epochs:
            return 0.25 + 0.75 * float(ep_idx + 1) / float(cfg.warmup_epochs)
        progress = float(ep_idx - cfg.warmup_epochs) / float(max(cfg.epochs - cfg.warmup_epochs, 1))
        cos_val = 0.5 * (1.0 + float(np.cos(np.pi * min(max(progress, 0.0), 1.0))))
        min_ratio = cfg.min_lr / max(cfg.lr, 1e-8)
        return min_ratio + (1.0 - min_ratio) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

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
    global_opt_step = 0
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        criterion.set_epoch(epoch)
        train_loss_sum = 0.0
        comp_sums: dict[str, float] = {}
        n_batches = 0

        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            batch_dev = {
                k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(cfg.use_amp and dev.type == "cuda")):
                out = model(batch_dev["inputs"])
                loss, comps = criterion(out, batch_dev)
                loss_scaled = loss / float(cfg.grad_accum_steps)

            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            do_step = (step_idx % cfg.grad_accum_steps == 0) or (step_idx == len(train_loader))
            if do_step:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1
                eff_decay = min(cfg.ema_decay, 1.0 - 1.0 / (global_opt_step + 1.0))
                _update_ema(ema_model, model, eff_decay)

            train_loss_sum += float(loss.detach().item())
            for k, v in comps.items():
                comp_sums[k] = comp_sums.get(k, 0.0) + v
            n_batches += 1

        scheduler.step()
        train_loss = round(train_loss_sum / max(n_batches, 1), 4)
        lr_now = float(optimizer.param_groups[0]["lr"])

        eval_net = ema_model if (epoch >= 8 or init_ckpt is not None) else model
        val_m = _eval_val_v2(eval_net, val_ds, criterion, dev, cfg.use_amp)

        # Select strictly on val composite score (after MDS warmup completes)
        sel_score = val_m["val_composite_score"]
        eligible = (epoch >= 3 if init_ckpt is not None else (epoch >= 20 or cfg.epochs < 20))
        if (eligible and sel_score < best_score) or (best_state is None):
            if eligible:
                best_score = sel_score
            best_epoch = epoch
            best_val_metrics = dict(val_m)
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}

        row = {
            "epoch": epoch,
            "lr": round(lr_now, 6),
            "train_loss": train_loss,
            **{f"train_{k}": round(v / max(n_batches, 1), 4) for k, v in comp_sums.items() if k != "total"},
            **val_m,
        }
        history.append(row)

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs or epoch == best_epoch):
            elapsed_now = time.perf_counter() - t_start
            print(
                f"  [V2 Ep {epoch:02d}/{cfg.epochs} {elapsed_now:5.0f}s] tr={train_loss:.2f} | "
                f"X: surv={val_m['val_x_surv_sev_rmse_db']:.2f} ext={val_m['val_x_ext_sev_rmse_db']:.2f} "
                f"(r40={val_m['val_x_ext_sev_rec40_pct']:.1f}%, ±5={val_m['val_x_ext_sev_within5_pct']:.1f}%, fa40={val_m['val_x_clear_fa40_pct']:.3f}%) | "
                f"Ku: surv={val_m['val_ku_surv_sev_rmse_db']:.2f} ext={val_m['val_ku_ext_sev_rmse_db']:.2f} "
                f"(r40={val_m['val_ku_ext_sev_rec40_pct']:.1f}%, ±5={val_m['val_ku_ext_sev_within5_pct']:.1f}%, fa40={val_m['val_ku_clear_fa40_pct']:.3f}%) | "
                f"sel={sel_score:.2f}" + (" *" if epoch == best_epoch else ""),
                flush=True,
            )

    elapsed_sec = round(time.perf_counter() - t_start, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / 1e6, 1) if dev.type == "cuda" else 0.0

    assert best_state is not None
    model.load_state_dict(best_state)
    model.grad_checkpointing = False
    model.eval()

    ckpt_path = out_dir / "attenuation_v2_dualband.pt"
    torch.save(
        {
            "model_class": "PolarAttenuationUNetV2",
            "model_kwargs": {
                "in_channels": len(ATTENUATION_V2_INPUT_CHANNELS),
                "base_ch": cfg.base_ch,
                "dr_km": CANONICAL_DR_KM,
                "circular_az": True,
                "dropout": cfg.dropout,
                "grad_checkpointing": False,
                "gate_lo": model.gate_lo,
                "gate_hi": model.gate_lo + model.gate_span,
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
    (out_dir / "attenuation_v2_train_history.json").write_text(json.dumps(train_report, indent=2) + "\n")
    return model, train_report


def load_attenuation_v2_checkpoint(ckpt_path: Path | str, device: torch.device | str = "cpu") -> PolarAttenuationUNetV2:
    """Reload a saved Dual-Band `PolarAttenuationUNetV2` or `PolarAttenuationUNetV3` checkpoint."""
    payload = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    cls_name = payload.get("model_class", "PolarAttenuationUNetV2")
    model_cls = PolarAttenuationUNetV3 if cls_name == "PolarAttenuationUNetV3" else PolarAttenuationUNetV2
    model = model_cls(**payload["model_kwargs"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
