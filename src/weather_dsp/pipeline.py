"""Production 2-Stage End-to-End Weather Radar DSP Pipeline.

Unifies Stage 1 (Wind-Farm Clutter Excision & Embedded-Storm Inpainting via
`PolarClutterUNet`) and Stage 2 (Band-Aware Physics-Constrained Rain Attenuation
Recovery via specialist `PolarAttenuationUNet` v1 for X-band or Dual-Band
`PolarAttenuationUNetV2` for Ku-band / multi-band) behind a single inference
interface supporting:
  - PyTorch CUDA (`torch_cuda_bf16`, `torch_cuda_fp16`, `torch_cuda_fp32`)
  - PyTorch CPU (`torch_cpu`)
  - ONNX Runtime CPU (`onnx_fp32`, `onnx_int8`)

Design invariants:
  1. Stage 1 -> Stage 2 physical coupling:
     - Cleanly blanked clear-air wind-farm gates are masked out across all dual-pol
       moments `(Z, Z_DR, Phi_DP, rho_hv)` before Stage 2 so turbine spikes cannot
       inject false `A_H` / `PIA_H` streaks downrange.
     - Storm-embedded wind-farm gates use neural-inpainted clean reflectivity `Z`
       while masking corrupted turbine `Phi_DP` / `Z_DR` so ZPHI phase filtering
       interpolates smoothly across the turbine footprint.
  2. Automatic band-aware routing (`model_choice="auto"`):
     - `band="x"`  -> specialist `PolarAttenuationUNet` v1 (peak X-band fidelity)
     - `band="ku"` -> Dual-Band `PolarAttenuationUNetV2` (13.6 GHz blind-zone recovery)
     - Explicit override via `model_choice="v1"` or `model_choice="v2"`.
  3. Physics guardrails on Stage 2 outputs:
     - Finite checks on `Z`, `PIA_H`, `A_H`, `echo_prob`
     - Non-negative `A_H >= 0` and strictly non-decreasing monotonic `PIA_H`
     - MDS extinction inequality compliance telemetry (`Z - PIA <= MDS + 2 dB`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from weather_dsp.attenuation_baselines import AttenuationRecoveryResult, zphi_recovery
from weather_dsp.clutter_baselines import (
    ClutterExcisionResult,
    DualPolTextures,
    FuzzyClutterConfig,
    _pad_polar,
    extract_dualpol_textures,
    inpaint_clutter_polar,
)
from weather_dsp.dataset import (
    CANONICAL_DR_KM,
    CANONICAL_N_GATES,
    CANONICAL_N_RAYS,
    build_clutter_features_from_sweep,
    load_standardized_sweep,
    standardize_sweep_polar,
)
from weather_dsp.models_attenuation import (
    PolarAttenuationUNet,
    export_attenuation_v1_onnx,
    load_attenuation_checkpoint,
)
from weather_dsp.models_attenuation_v2 import (
    KU_BAND_GAMMA_H_NOMINAL,
    X_BAND_GAMMA_H_NOMINAL,
    PolarAttenuationUNetV2,
    build_real_furuno_v2_inputs,
    load_attenuation_v2_checkpoint,
)
from weather_dsp.models_clutter import PolarClutterUNet, load_clutter_checkpoint
from weather_dsp.nexrad import DualPolSweep, load_nexrad_sweep
from weather_dsp.physics import BandAttenuationParams, KU_BAND, X_BAND
from weather_dsp.real_xband import (
    RealFurunoSweep,
    build_real_xband_model_inputs,
    load_furuno_xband_sweep,
)

BackendName = Literal[
    "torch_cuda_bf16",
    "torch_cuda_fp16",
    "torch_cuda_fp32",
    "torch_cpu",
    "onnx_fp32",
    "onnx_int8",
]
BandName = Literal["x", "ku"]
ModelChoice = Literal["auto", "v1", "v2"]

WSR88D_SWEEP_BUDGET_MS: float = 4000.0
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float64), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-x_clip))).astype(np.float32)


def _resolve_band(band: BandName) -> tuple[BandAttenuationParams, float]:
    b = band.lower().strip()
    if b == "x":
        return X_BAND, X_BAND_GAMMA_H_NOMINAL
    if b == "ku":
        return KU_BAND, KU_BAND_GAMMA_H_NOMINAL
    raise ValueError(f"Unsupported radar band {band!r}; expected 'x' or 'ku'.")


def build_v1_attenuation_inputs_from_obs(
    z_obs_dbz: np.ma.MaskedArray,
    zdr_obs_db: np.ma.MaskedArray,
    phi_dp_obs_deg: np.ma.MaskedArray,
    rho_hv_obs: np.ma.MaskedArray,
    range_km: np.ndarray,
    band: BandAttenuationParams = X_BAND,
    gamma_h_db_per_deg: float = X_BAND_GAMMA_H_NOMINAL,
    mds_curve_dbz: np.ndarray | None = None,
    is_delta_phi: bool = False,
) -> tuple[np.ndarray, np.ndarray, AttenuationRecoveryResult]:
    """Build strictly causal 7-channel normalized v1 input tensor from observed moments only."""
    z_mask = np.ma.getmaskarray(z_obs_dbz)
    valid = (~z_mask) & np.isfinite(np.ma.filled(z_obs_dbz, np.nan))
    z_raw = np.ma.filled(z_obs_dbz, np.nan).astype(np.float64)

    zdr_mask = (~valid) | np.ma.getmaskarray(zdr_obs_db) | (~np.isfinite(np.ma.filled(zdr_obs_db, np.nan)))
    zdr_raw = np.ma.filled(zdr_obs_db, np.nan).astype(np.float64)

    phi_mask = (~valid) | np.ma.getmaskarray(phi_dp_obs_deg) | (~np.isfinite(np.ma.filled(phi_dp_obs_deg, np.nan)))
    phi_raw = np.ma.filled(phi_dp_obs_deg, np.nan).astype(np.float64)

    rho_mask = (~valid) | np.ma.getmaskarray(rho_hv_obs) | (~np.isfinite(np.ma.filled(rho_hv_obs, np.nan)))
    rho_raw = np.ma.filled(rho_hv_obs, np.nan).astype(np.float64)

    if mds_curve_dbz is None:
        r_safe = np.maximum(range_km.astype(np.float64), 0.5)
        mds_curve = (band.mds_1km_dbz + 20.0 * np.log10(r_safe)).astype(np.float32)
    else:
        mds_curve = np.asarray(mds_curve_dbz, dtype=np.float32)

    z_ma = np.ma.masked_array(z_raw, mask=~valid)
    zdr_ma = np.ma.masked_array(zdr_raw, mask=zdr_mask)
    phi_ma = np.ma.masked_array(phi_raw, mask=phi_mask)
    rho_ma = np.ma.masked_array(rho_raw, mask=rho_mask)

    zphi_res = zphi_recovery(
        z_obs_dbz=z_ma,
        zdr_obs_db=zdr_ma,
        phi_dp_obs_deg=phi_ma,
        range_km=range_km,
        band=band,
        rho_hv=rho_ma,
        gamma_h_db_per_deg=gamma_h_db_per_deg,
    )
    zphi_z_raw = np.ma.filled(zphi_res.z_corr_dbz, np.nan).astype(np.float64)

    if is_delta_phi:
        dphi = np.where(valid & (~phi_mask), phi_raw, 0.0)
    else:
        finite_phi = phi_raw[valid & (~phi_mask)]
        phi0_est = float(np.percentile(finite_phi, 5)) if finite_phi.size > 20 else 40.0
        dphi = np.where(valid & (~phi_mask), phi_raw - phi0_est, 0.0)

    mds_margin = np.where(valid, np.maximum(z_raw - mds_curve[None, :], 0.0), 0.0)

    ch_z_obs = np.where(valid, (np.clip(z_raw, -25.0, 75.0) + 20.0) / 80.0, 0.0)
    ch_zdr = np.where(valid & (~zdr_mask), np.clip(zdr_raw, -4.0, 8.0) / 6.0, 0.0)
    ch_phi = np.where(valid & (~phi_mask), np.clip(dphi, -10.0, 200.0) / 100.0, 0.0)
    ch_rho = np.where(valid & (~rho_mask), np.clip(rho_raw, 0.0, 1.05), 0.0)
    ch_mds = np.where(valid, np.clip(mds_margin, 0.0, 80.0) / 60.0, 0.0)
    ch_zphi = np.where(valid & np.isfinite(zphi_z_raw), (np.clip(zphi_z_raw, -25.0, 80.0) + 20.0) / 80.0, 0.0)
    ch_valid = valid.astype(np.float32)

    inputs = np.stack([ch_z_obs, ch_zdr, ch_phi, ch_rho, ch_mds, ch_zphi, ch_valid], axis=0).astype(np.float32)
    inputs[:, ~valid] = 0.0
    return inputs, mds_curve, zphi_res


def build_v2_attenuation_inputs_from_obs(
    z_obs_dbz: np.ma.MaskedArray,
    zdr_obs_db: np.ma.MaskedArray,
    phi_dp_obs_deg: np.ma.MaskedArray,
    rho_hv_obs: np.ma.MaskedArray,
    range_km: np.ndarray,
    band: BandAttenuationParams,
    gamma_h_nominal: float,
    mds_curve_dbz: np.ndarray | None = None,
    is_delta_phi: bool = False,
) -> tuple[np.ndarray, np.ndarray, AttenuationRecoveryResult]:
    """Build strictly causal 10-channel physical v2 input tensor from observed moments only."""
    z_mask = np.ma.getmaskarray(z_obs_dbz)
    valid = (~z_mask) & np.isfinite(np.ma.filled(z_obs_dbz, np.nan))
    n_rays, n_gates = valid.shape

    if mds_curve_dbz is None:
        r_safe = np.maximum(range_km.astype(np.float64), 0.5)
        mds_curve = (band.mds_1km_dbz + 20.0 * np.log10(r_safe)).astype(np.float32)
    else:
        mds_curve = np.asarray(mds_curve_dbz, dtype=np.float32)
    mds_2d = np.broadcast_to(mds_curve[None, :], (n_rays, n_gates)).copy()
    mds_fill = mds_2d - 2.0

    z_raw = np.ma.filled(z_obs_dbz, np.nan).astype(np.float64)
    zdr_mask = (~valid) | np.ma.getmaskarray(zdr_obs_db) | (~np.isfinite(np.ma.filled(zdr_obs_db, np.nan)))
    zdr_raw = np.ma.filled(zdr_obs_db, np.nan).astype(np.float64)
    phi_mask = (~valid) | np.ma.getmaskarray(phi_dp_obs_deg) | (~np.isfinite(np.ma.filled(phi_dp_obs_deg, np.nan)))
    phi_raw = np.ma.filled(phi_dp_obs_deg, np.nan).astype(np.float64)
    rho_mask = (~valid) | np.ma.getmaskarray(rho_hv_obs) | (~np.isfinite(np.ma.filled(rho_hv_obs, np.nan)))
    rho_raw = np.ma.filled(rho_hv_obs, np.nan).astype(np.float64)

    zphi_res = zphi_recovery(
        z_obs_dbz=np.ma.masked_array(z_raw, mask=~valid),
        zdr_obs_db=np.ma.masked_array(zdr_raw, mask=zdr_mask),
        phi_dp_obs_deg=np.ma.masked_array(phi_raw, mask=phi_mask),
        range_km=range_km,
        band=band,
        rho_hv=np.ma.masked_array(rho_raw, mask=rho_mask),
        gamma_h_db_per_deg=gamma_h_nominal,
    )
    zphi_z_raw = np.ma.filled(zphi_res.z_corr_dbz, np.nan).astype(np.float64)
    zphi_pia_raw = np.clip(zphi_res.pia_h_est_db.astype(np.float64), 0.0, 250.0)

    if is_delta_phi:
        dphi = np.where(valid & (~phi_mask), phi_raw, 0.0)
    else:
        finite_phi = phi_raw[valid & (~phi_mask)]
        phi0_est = float(np.percentile(finite_phi, 5)) if finite_phi.size > 20 else 40.0
        dphi = np.where(valid & (~phi_mask), phi_raw - phi0_est, 0.0)

    ch0 = np.where(valid, np.clip(z_raw, -35.0, 80.0), mds_fill)
    ch1 = np.where(valid & (~zdr_mask), np.clip(zdr_raw, -6.0, 10.0), 0.0)
    ch2 = np.where(valid & (~phi_mask), np.clip(dphi, -20.0, 600.0), 0.0)
    ch3 = np.where(valid & (~rho_mask), np.clip(rho_raw, 0.0, 1.05), 0.0)
    ch4 = valid.astype(np.float32)
    ch5 = np.where(valid & np.isfinite(zphi_z_raw), np.clip(zphi_z_raw, -35.0, 85.0), mds_fill)
    ch6 = mds_2d
    ch7 = np.where(np.isfinite(zphi_pia_raw), zphi_pia_raw, 0.0)
    ch8 = np.full((n_rays, n_gates), (band.freq_ghz - 9.4) / 4.2, dtype=np.float32)
    ch9 = np.full((n_rays, n_gates), gamma_h_nominal / 0.52, dtype=np.float32)

    inputs = np.stack([ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8, ch9], axis=0).astype(np.float32)
    inv = ~valid
    inputs[0, inv] = mds_fill[inv]
    inputs[1, inv] = 0.0
    inputs[2, inv] = 0.0
    inputs[3, inv] = 0.0
    inputs[4, inv] = 0.0
    inputs[5, inv] = mds_fill[inv]
    return inputs, mds_curve, zphi_res


def compute_nonclutter_weather_support(
    z_dbz: np.ma.MaskedArray,
    clutter_mask: np.ndarray,
    rho_hv: np.ma.MaskedArray | None = None,
    sigma_az: float = 6.0,
    sigma_range: float = 10.0,
    min_neighbor_z_dbz: float = 15.0,
    min_neighbor_rho_hv: float = 0.88,
    min_nonclutter_weight: float = 0.05,
) -> np.ndarray:
    """Compute local non-clutter meteorological weather support in `[0, 1]` on a polar grid.

    Measures the Gaussian-weighted fraction of surrounding *non-clutter* gates containing
    verifiable meteorological precipitation (`Z >= min_neighbor_z_dbz`, and
    `rho_hv >= min_neighbor_rho_hv` wherever `rho_hv` is valid). Normalizing by the local
    non-clutter density (`w_nc`) preserves support across wide storm-embedded wind farms
    (e.g., `KDDC WF5 Bucklin SE`) while driving support near zero inside isolated clear-air
    mega-clusters (e.g., `KDYX` Sweetwater/Roscoe, TX) regardless of cluster size.
    """
    z_orig_mask = np.ma.getmaskarray(z_dbz)
    z_fill = np.ma.filled(z_dbz, np.nan).astype(np.float32)
    non_clut = ~np.asarray(clutter_mask, dtype=bool)

    surv_met = (~z_orig_mask) & non_clut & np.isfinite(z_fill) & (z_fill >= float(min_neighbor_z_dbz))
    if rho_hv is not None:
        rho_mask = np.ma.getmaskarray(rho_hv)
        rho_fill = np.ma.filled(rho_hv, np.nan).astype(np.float32)
        rho_ok = rho_mask | (~np.isfinite(rho_fill)) | (rho_fill >= float(min_neighbor_rho_hv))
        surv_met = surv_met & rho_ok

    pad_az = int(np.ceil(3.0 * float(sigma_az)))
    pad_rng = int(np.ceil(3.0 * float(sigma_range)))

    w_met = gaussian_filter(
        _pad_polar(surv_met.astype(np.float32), pad_az, pad_rng),
        sigma=(float(sigma_az), float(sigma_range)),
        mode="nearest",
    )
    w_nc = gaussian_filter(
        _pad_polar(non_clut.astype(np.float32), pad_az, pad_rng),
        sigma=(float(sigma_az), float(sigma_range)),
        mode="nearest",
    )

    sl_az = slice(pad_az, pad_az + z_fill.shape[0])
    sl_rng = slice(pad_rng, pad_rng + z_fill.shape[1])
    w_met_crop = w_met[sl_az, sl_rng]
    w_nc_crop = w_nc[sl_az, sl_rng]

    support = np.where(
        w_nc_crop >= float(min_nonclutter_weight),
        w_met_crop / np.maximum(w_nc_crop, np.float32(1e-6)),
        np.float32(0.0),
    )
    return np.clip(support, 0.0, 1.0).astype(np.float32)


def apply_clutter_excision_to_sweep(
    sweep: DualPolSweep,
    clutter_res: ClutterExcisionResult,
) -> DualPolSweep:
    """Apply Stage 1 clutter excision & embedded-storm inpainting to all dual-pol moments.

    - Clear-air excised gates (`clutter_mask & ~inpainted_mask`): masked out across
      `reflectivity`, `velocity`, `zdr`, `rho_hv`, and `phi_dp` so turbine spikes
      never trigger false downrange `A_H` / `PIA_H` artifacts.
    - Storm-embedded excised gates (`inpainted_mask`): `reflectivity` replaced with
      Stage 1 inpainted clean `Z`, while corrupted turbine `phi_dp` & `zdr` are masked
      and `rho_hv` is restored to clean rain coherence (`0.96`) so downstream ZPHI and
      attenuation recovery treat the inpainted weather cell smoothly.
    """
    clut = clutter_res.clutter_mask.astype(bool)
    inp = clutter_res.inpainted_mask.astype(bool)
    blank = clut & (~inp)

    z_clean = clutter_res.z_inpainted_dbz.copy()

    def _mask_out(ma: np.ma.MaskedArray, mask_extra: np.ndarray) -> np.ma.MaskedArray:
        return np.ma.masked_array(
            np.ma.filled(ma, np.nan).astype(np.float32),
            mask=np.ma.getmaskarray(ma) | mask_extra,
        )

    vel_clean = _mask_out(sweep.velocity, clut)
    zdr_clean = _mask_out(sweep.zdr, clut)
    phi_clean = _mask_out(sweep.phi_dp, clut)

    rho_data = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float32).copy()
    rho_mask = np.ma.getmaskarray(sweep.rho_hv).copy()
    rho_mask |= blank
    if np.any(inp):
        rho_data[inp] = 0.96
        rho_mask[inp] = False
    rho_clean = np.ma.masked_array(rho_data, mask=rho_mask)

    return DualPolSweep(
        site=sweep.site,
        timestamp=sweep.timestamp,
        elevation_deg=sweep.elevation_deg,
        azimuth_deg=sweep.azimuth_deg.copy(),
        range_km=sweep.range_km.copy(),
        x_km=sweep.x_km.copy(),
        y_km=sweep.y_km.copy(),
        reflectivity=z_clean,
        velocity=vel_clean,
        zdr=zdr_clean,
        rho_hv=rho_clean,
        phi_dp=phi_clean,
    )


def furuno_to_dualpol_sweep(furuno: RealFurunoSweep) -> DualPolSweep:
    """Wrap a standardized `RealFurunoSweep` as a `DualPolSweep` for Stage 1 clutter processing."""
    valid = furuno.valid_mask.astype(bool)

    def _ma(arr: np.ndarray, extra_mask: np.ndarray | None = None) -> np.ma.MaskedArray:
        m = (~valid) | (~np.isfinite(arr))
        if extra_mask is not None:
            m |= extra_mask
        return np.ma.masked_array(arr.astype(np.float32), mask=m)

    return DualPolSweep(
        site=f"FURUNO_{furuno.furuno_version}",
        timestamp=furuno.timestamp,
        elevation_deg=furuno.elevation_deg,
        azimuth_deg=furuno.azimuth_deg.copy(),
        range_km=furuno.range_km.copy(),
        x_km=furuno.x_km.copy(),
        y_km=furuno.y_km.copy(),
        reflectivity=_ma(furuno.z_obs_dbz),
        velocity=_ma(furuno.vel_ms),
        zdr=_ma(furuno.zdr_obs_db),
        rho_hv=_ma(furuno.rho_hv),
        phi_dp=_ma(furuno.phi_dp_raw_deg),
    )


@dataclass
class PipelineConfig:
    """Configuration for the unified 2-stage `WeatherRadarDSPPipeline`."""

    backend: BackendName = "torch_cuda_bf16"
    band: BandName = "x"
    model_choice: ModelChoice = "auto"
    clutter_threshold: float = 0.50
    weather_behind_threshold: float = 0.50
    use_neural_inpaint: bool = True
    use_neighbor_support_gate: bool = True
    neighbor_support_min_fraction: float = 0.25
    neighbor_support_sigma_az: float = 6.0
    neighbor_support_sigma_range: float = 10.0
    neighbor_support_min_z_dbz: float = 15.0
    neighbor_support_min_rho_hv: float = 0.88
    enable_clutter_stage: bool = True
    enforce_physics_guardrails: bool = True
    ort_intra_op_threads: int = 2
    root_dir: Path = field(default_factory=lambda: _REPO_ROOT)
    clutter_ckpt_path: Path | None = None
    clutter_onnx_fp32_path: Path | None = None
    clutter_onnx_int8_path: Path | None = None
    attenuation_v1_ckpt_path: Path | None = None
    attenuation_v1_onnx_fp32_path: Path | None = None
    attenuation_v1_onnx_int8_path: Path | None = None
    attenuation_v2_ckpt_path: Path | None = None
    attenuation_v2_onnx_fp32_path: Path | None = None
    attenuation_v2_onnx_int8_path: Path | None = None

    def __post_init__(self) -> None:
        r = Path(self.root_dir)
        if self.clutter_ckpt_path is None:
            self.clutter_ckpt_path = r / "out" / "day4" / "checkpoints" / "clutter_polar_unet.pt"
        if self.clutter_onnx_fp32_path is None:
            self.clutter_onnx_fp32_path = r / "out" / "day4" / "checkpoints" / "onnx" / "clutter_unet_fp32.onnx"
        if self.clutter_onnx_int8_path is None:
            self.clutter_onnx_int8_path = r / "out" / "day4" / "checkpoints" / "onnx" / "clutter_unet_int8.onnx"
        if self.attenuation_v1_ckpt_path is None:
            self.attenuation_v1_ckpt_path = r / "out" / "day4" / "checkpoints" / "attenuation_polar_unet.pt"
        if self.attenuation_v1_onnx_fp32_path is None:
            self.attenuation_v1_onnx_fp32_path = r / "out" / "day4" / "checkpoints" / "onnx" / "attenuation_v1_fp32.onnx"
        if self.attenuation_v1_onnx_int8_path is None:
            self.attenuation_v1_onnx_int8_path = r / "out" / "day4" / "checkpoints" / "onnx" / "attenuation_v1_int8.onnx"
        if self.attenuation_v2_ckpt_path is None:
            self.attenuation_v2_ckpt_path = r / "out" / "day4_v2" / "checkpoints" / "attenuation_v2_dualband.pt"
        if self.attenuation_v2_onnx_fp32_path is None:
            self.attenuation_v2_onnx_fp32_path = r / "out" / "day4_v2" / "checkpoints" / "onnx" / "attenuation_v2_fp32.onnx"
        if self.attenuation_v2_onnx_int8_path is None:
            self.attenuation_v2_onnx_int8_path = r / "out" / "day4_v2" / "checkpoints" / "onnx" / "attenuation_v2_int8.onnx"


@dataclass
class PipelineStage1Output:
    """Outputs & timings from Stage 1 (Wind-Farm Clutter Excision & Inpainting)."""

    clutter_result: ClutterExcisionResult
    clutter_prob: np.ndarray
    weather_behind_prob: np.ndarray
    z_inpaint_dbz: np.ndarray
    cleaned_sweep: DualPolSweep
    stage1_feature_ms: float
    stage1_model_ms: float
    stage1_total_ms: float


@dataclass
class PipelineStage2Output:
    """Outputs, physics guardrails & timings from Stage 2 (Band-Aware Attenuation Recovery)."""

    model_used: Literal["v1", "v2"]
    band: BandName
    z_pred_dbz: np.ndarray
    pia_pred_db: np.ndarray
    a_h_pred_db_per_km: np.ndarray
    echo_prob: np.ndarray
    sev_prob: np.ndarray | None
    zphi_res: AttenuationRecoveryResult
    mds_curve_dbz: np.ndarray
    physics_guardrails: dict[str, Any]
    stage2_zphi_ms: float
    stage2_model_ms: float
    stage2_total_ms: float


@dataclass
class PipelineResult:
    """Complete end-to-end 2-stage inference output for one weather radar sweep."""

    site: str
    timestamp: str
    backend: BackendName
    band: BandName
    model_used: Literal["v1", "v2"]
    stage1: PipelineStage1Output | None
    stage2: PipelineStage2Output
    timings_ms: dict[str, float]
    sweep_shape: tuple[int, int]
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_fused_reflectivity(self, echo_threshold: float = 0.50) -> np.ma.MaskedArray:
        """Return fused clean + attenuation-recovered reflectivity respecting Stage 1 clear-air blanking."""
        if self.stage1 is not None:
            z_clean = self.stage1.cleaned_sweep.reflectivity
            valid_after_s1 = (~np.ma.getmaskarray(z_clean)) & np.isfinite(np.ma.filled(z_clean, np.nan))
            s1_blank = self.stage1.clutter_result.clutter_mask & (~self.stage1.clutter_result.inpainted_mask)
            echo_present = (valid_after_s1 | (self.stage2.echo_prob >= float(echo_threshold))) & (~s1_blank)
        else:
            z_zp = self.stage2.zphi_res.z_corr_dbz
            valid_in = (~np.ma.getmaskarray(z_zp)) & np.isfinite(np.ma.filled(z_zp, np.nan))
            echo_present = valid_in | (self.stage2.echo_prob >= float(echo_threshold))
        return np.ma.masked_array(self.stage2.z_pred_dbz.astype(np.float32), mask=~echo_present)


class WeatherRadarDSPPipeline:
    """Unified 2-stage production inference pipeline (PyTorch CUDA/CPU + ONNX Runtime FP32/INT8)."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config if config is not None else PipelineConfig()
        self.backend: BackendName = self._validate_backend(self.config.backend)

        # Lazy-loaded PyTorch modules and ONNX Runtime sessions
        self._clutter_pt: PolarClutterUNet | None = None
        self._att_v1_pt: PolarAttenuationUNet | None = None
        self._att_v2_pt: PolarAttenuationUNetV2 | None = None
        self._ort_sessions: dict[str, Any] = {}

    @staticmethod
    def _validate_backend(backend: BackendName) -> BackendName:
        valid = ("torch_cuda_bf16", "torch_cuda_fp16", "torch_cuda_fp32", "torch_cpu", "onnx_fp32", "onnx_int8")
        if backend not in valid:
            raise ValueError(f"Unknown backend {backend!r}; expected one of {valid}.")
        if backend.startswith("torch_cuda") and not torch.cuda.is_available():
            return "torch_cpu"
        if backend == "torch_cuda_bf16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            return "torch_cuda_fp16"
        return backend

    @property
    def is_onnx(self) -> bool:
        return self.backend in ("onnx_fp32", "onnx_int8")

    @property
    def torch_device(self) -> torch.device:
        return torch.device("cuda" if self.backend.startswith("torch_cuda") else "cpu")

    @property
    def amp_dtype(self) -> torch.dtype | None:
        if self.backend == "torch_cuda_bf16":
            return torch.bfloat16
        if self.backend == "torch_cuda_fp16":
            return torch.float16
        return None

    @staticmethod
    def resolve_attenuation_model(
        band: BandName,
        model_choice: ModelChoice = "auto",
    ) -> Literal["v1", "v2"]:
        """Route frequency band to the optimal attenuation recovery checkpoint."""
        if model_choice in ("v1", "v2"):
            return model_choice
        if model_choice != "auto":
            raise ValueError(f"Unknown model_choice {model_choice!r}; expected 'auto', 'v1', or 'v2'.")
        b = band.lower().strip()
        if b == "x":
            return "v1"
        if b == "ku":
            return "v2"
        raise ValueError(f"Unsupported band {band!r}; expected 'x' or 'ku'.")

    # ------------------------------------------------------------------
    # Lazy Model / ONNX Session Loaders
    # ------------------------------------------------------------------

    def _get_ort_session(self, key: str, onnx_path: Path) -> Any:
        if key not in self._ort_sessions:
            import onnxruntime as ort

            if not onnx_path.exists():
                raise FileNotFoundError(f"ONNX model not found at {onnx_path}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(self.config.ort_intra_op_threads)
            opts.inter_op_num_threads = 1
            self._ort_sessions[key] = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        return self._ort_sessions[key]

    def _get_clutter_model(self) -> Any:
        if self.is_onnx:
            path = self.config.clutter_onnx_int8_path if self.backend == "onnx_int8" else self.config.clutter_onnx_fp32_path
            assert path is not None
            return self._get_ort_session(f"clutter_{self.backend}", path)
        if self._clutter_pt is None:
            assert self.config.clutter_ckpt_path is not None
            self._clutter_pt = load_clutter_checkpoint(self.config.clutter_ckpt_path, device=self.torch_device)
        return self._clutter_pt

    def _get_attenuation_model(self, which: Literal["v1", "v2"]) -> Any:
        if which == "v1":
            if self.is_onnx:
                path = (
                    self.config.attenuation_v1_onnx_int8_path
                    if self.backend == "onnx_int8"
                    else self.config.attenuation_v1_onnx_fp32_path
                )
                assert path is not None
                if not path.exists():
                    # Auto-export v1 ONNX on demand with zero retraining
                    assert self.config.attenuation_v1_ckpt_path is not None
                    m_cpu = load_attenuation_checkpoint(self.config.attenuation_v1_ckpt_path, device="cpu")
                    export_attenuation_v1_onnx(
                        m_cpu,
                        onnx_dir=path.parent,
                        ort_threads=self.config.ort_intra_op_threads,
                    )
                return self._get_ort_session(f"att_v1_{self.backend}", path)
            if self._att_v1_pt is None:
                assert self.config.attenuation_v1_ckpt_path is not None
                self._att_v1_pt = load_attenuation_checkpoint(self.config.attenuation_v1_ckpt_path, device=self.torch_device)
            return self._att_v1_pt

        # which == "v2"
        if self.is_onnx:
            path = (
                self.config.attenuation_v2_onnx_int8_path
                if self.backend == "onnx_int8"
                else self.config.attenuation_v2_onnx_fp32_path
            )
            assert path is not None
            return self._get_ort_session(f"att_v2_{self.backend}", path)
        if self._att_v2_pt is None:
            assert self.config.attenuation_v2_ckpt_path is not None
            self._att_v2_pt = load_attenuation_v2_checkpoint(self.config.attenuation_v2_ckpt_path, device=self.torch_device)
        return self._att_v2_pt

    # ------------------------------------------------------------------
    # Stage 1: Wind-Farm Clutter Excision & Embedded Inpainting
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _infer_clutter_raw(self, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run Stage 1 network on `(10, H, W)` normalized clutter features."""
        x_np = feats[None, ...].astype(np.float32)
        if self.is_onnx:
            sess = self._get_clutter_model()
            in_name = sess.get_inputs()[0].name
            t0 = time.perf_counter()
            clut_logits, wx_logits, z_inp = sess.run(None, {in_name: x_np})
            model_ms = (time.perf_counter() - t0) * 1000.0
            prob = _sigmoid_np(clut_logits[0, 0])
            wx_prob = _sigmoid_np(wx_logits[0, 0])
            z_inp_net = z_inp[0, 0].astype(np.float32)
            return prob, wx_prob, z_inp_net, model_ms

        model = self._get_clutter_model()
        dev = self.torch_device
        x_t = torch.from_numpy(x_np).to(dev)
        amp_dt = self.amp_dtype
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        if amp_dt is not None and dev.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dt):
                out = model(x_t)
        else:
            out = model(x_t)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        model_ms = (time.perf_counter() - t0) * 1000.0

        prob = torch.sigmoid(out["clutter_logits"][0, 0].float()).cpu().numpy().astype(np.float32)
        wx_prob = torch.sigmoid(out["weather_behind_logits"][0, 0].float()).cpu().numpy().astype(np.float32)
        z_inp_net = out["z_inpaint_dbz"][0, 0].float().cpu().numpy().astype(np.float32)
        return prob, wx_prob, z_inp_net, model_ms

    def run_stage1_clutter(
        self,
        sweep: DualPolSweep,
        clutter_threshold: float | None = None,
        weather_behind_threshold: float | None = None,
        use_neural_inpaint: bool | None = None,
        use_neighbor_support_gate: bool | None = None,
        textures: DualPolTextures | None = None,
    ) -> PipelineStage1Output:
        """Execute Stage 1 wind-farm clutter excision & embedded-storm inpainting."""
        thr = self.config.clutter_threshold if clutter_threshold is None else float(clutter_threshold)
        wx_thr = (
            self.config.weather_behind_threshold
            if weather_behind_threshold is None
            else float(weather_behind_threshold)
        )
        neural_inp = self.config.use_neural_inpaint if use_neural_inpaint is None else bool(use_neural_inpaint)
        support_gate = (
            self.config.use_neighbor_support_gate
            if use_neighbor_support_gate is None
            else bool(use_neighbor_support_gate)
        )

        t_all = time.perf_counter()
        t_feat = time.perf_counter()
        tex = textures if textures is not None else extract_dualpol_textures(sweep)
        feats = build_clutter_features_from_sweep(sweep)
        feat_ms = (time.perf_counter() - t_feat) * 1000.0

        prob, wx_prob, z_inp_net, model_ms = self._infer_clutter_raw(feats)

        z_mask = np.ma.getmaskarray(sweep.reflectivity)
        z_fill = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
        valid = (~z_mask) & np.isfinite(z_fill)

        score = np.where(valid, prob, np.nan)
        clutter_mask = valid & (z_fill >= -10.0) & (prob >= thr)
        z_excised = np.ma.masked_array(z_fill, mask=z_mask | clutter_mask)

        if neural_inp:
            inpainted_mask = clutter_mask & (wx_prob >= wx_thr) & (z_inp_net >= 12.0)
            if support_gate and np.any(inpainted_mask):
                wx_support = compute_nonclutter_weather_support(
                    z_dbz=sweep.reflectivity,
                    clutter_mask=clutter_mask,
                    rho_hv=sweep.rho_hv,
                    sigma_az=self.config.neighbor_support_sigma_az,
                    sigma_range=self.config.neighbor_support_sigma_range,
                    min_neighbor_z_dbz=self.config.neighbor_support_min_z_dbz,
                    min_neighbor_rho_hv=self.config.neighbor_support_min_rho_hv,
                )
                inpainted_mask = inpainted_mask & (
                    wx_support >= float(self.config.neighbor_support_min_fraction)
                )
            z_out = z_fill.copy()
            z_out[inpainted_mask] = z_inp_net[inpainted_mask]
            out_mask = z_mask | (clutter_mask & (~inpainted_mask))
            z_inpainted = np.ma.masked_array(z_out, mask=out_mask)
        else:
            z_inpainted, inpainted_mask = inpaint_clutter_polar(sweep.reflectivity, clutter_mask)

        res = ClutterExcisionResult(
            config=FuzzyClutterConfig(name=f"polar_clutter_unet_{self.backend}", score_threshold=thr),
            textures=tex,
            clutter_score=score,
            clutter_mask=clutter_mask,
            inpainted_mask=inpainted_mask,
            z_excised_dbz=z_excised,
            z_inpainted_dbz=z_inpainted,
        )
        cleaned_sweep = apply_clutter_excision_to_sweep(sweep, res)
        total_ms = (time.perf_counter() - t_all) * 1000.0

        return PipelineStage1Output(
            clutter_result=res,
            clutter_prob=prob,
            weather_behind_prob=wx_prob,
            z_inpaint_dbz=z_inp_net,
            cleaned_sweep=cleaned_sweep,
            stage1_feature_ms=round(feat_ms, 2),
            stage1_model_ms=round(model_ms, 2),
            stage1_total_ms=round(total_ms, 2),
        )

    # ------------------------------------------------------------------
    # Stage 2: Band-Aware Physics-Constrained Attenuation Recovery
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _infer_attenuation_v1_raw(
        self,
        inputs_7ch: np.ndarray,
        mds_curve_dbz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        x_np = inputs_7ch[None, ...].astype(np.float32)
        mds_np = np.asarray(mds_curve_dbz, dtype=np.float32).reshape(-1)
        if self.is_onnx:
            sess = self._get_attenuation_model("v1")
            in_names = [i.name for i in sess.get_inputs()]
            feed: dict[str, np.ndarray] = {in_names[0]: x_np}
            if len(in_names) >= 2:
                feed[in_names[1]] = mds_np
            t0 = time.perf_counter()
            outs = sess.run(None, feed)
            model_ms = (time.perf_counter() - t0) * 1000.0
            z_p = outs[0][0, 0].astype(np.float32)
            pia_p = outs[1][0, 0].astype(np.float32)
            if len(outs) >= 4:
                ah_p = outs[2][0, 0].astype(np.float32)
                echo_p = _sigmoid_np(outs[3][0, 0])
            else:
                pia_prev = np.pad(pia_p[:, :-1], ((0, 0), (1, 0)), constant_values=0.0)
                ah_p = np.maximum((pia_p - pia_prev) / (2.0 * CANONICAL_DR_KM), 0.0).astype(np.float32)
                echo_p = _sigmoid_np(outs[2][0, 0])
            return z_p, pia_p, ah_p, echo_p, model_ms

        model = self._get_attenuation_model("v1")
        dev = self.torch_device
        x_t = torch.from_numpy(x_np).to(dev)
        mds_t = torch.from_numpy(mds_np).to(dev)
        amp_dt = self.amp_dtype
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        if amp_dt is not None and dev.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dt):
                out = model(x_t, mds_curve_dbz=mds_t)
        else:
            out = model(x_t, mds_curve_dbz=mds_t)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        model_ms = (time.perf_counter() - t0) * 1000.0

        z_p = out["z_pred_dbz"][0, 0].float().cpu().numpy().astype(np.float32)
        pia_p = out["pia_pred_db"][0, 0].float().cpu().numpy().astype(np.float32)
        ah_p = out["a_h_pred"][0, 0].float().cpu().numpy().astype(np.float32)
        echo_p = torch.sigmoid(out["echo_logits"][0, 0].float()).cpu().numpy().astype(np.float32)
        return z_p, pia_p, ah_p, echo_p, model_ms

    @torch.no_grad()
    def _infer_attenuation_v2_raw(
        self,
        inputs_10ch: np.ndarray,
        dr_km: float = CANONICAL_DR_KM,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        x_np = inputs_10ch[None, ...].astype(np.float32)
        if self.is_onnx:
            sess = self._get_attenuation_model("v2")
            in_name = sess.get_inputs()[0].name
            t0 = time.perf_counter()
            z_out, pia_out, echo_logits, sev_logits = sess.run(None, {in_name: x_np})
            model_ms = (time.perf_counter() - t0) * 1000.0
            z_p = z_out[0, 0].astype(np.float32)
            pia_p = pia_out[0, 0].astype(np.float32)
            pia_prev = np.pad(pia_p[:, :-1], ((0, 0), (1, 0)), constant_values=0.0)
            ah_p = np.maximum((pia_p - pia_prev) / (2.0 * float(dr_km)), 0.0).astype(np.float32)
            echo_p = _sigmoid_np(echo_logits[0, 0])
            sev_p = _sigmoid_np(sev_logits[0, 0])
            return z_p, pia_p, ah_p, echo_p, sev_p, model_ms

        model = self._get_attenuation_model("v2")
        dev = self.torch_device
        x_t = torch.from_numpy(x_np).to(dev)
        amp_dt = self.amp_dtype
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        if amp_dt is not None and dev.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dt):
                out = model(x_t)
        else:
            out = model(x_t)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        model_ms = (time.perf_counter() - t0) * 1000.0

        z_p = out["z_pred_dbz"][0, 0].float().cpu().numpy().astype(np.float32)
        pia_p = out["pia_pred_db"][0, 0].float().cpu().numpy().astype(np.float32)
        ah_p = out["a_h_pred"][0, 0].float().cpu().numpy().astype(np.float32)
        echo_p = torch.sigmoid(out["echo_logits"][0, 0].float()).cpu().numpy().astype(np.float32)
        sev_p = torch.sigmoid(out["sev_logits"][0, 0].float()).cpu().numpy().astype(np.float32)
        return z_p, pia_p, ah_p, echo_p, sev_p, model_ms

    def _apply_physics_guardrails(
        self,
        z_p: np.ndarray,
        pia_p: np.ndarray,
        ah_p: np.ndarray,
        valid_mask: np.ndarray,
        mds_curve_dbz: np.ndarray,
        dr_km: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Enforce & audit monotonic PIA_H >= 0, A_H >= 0, finiteness, and MDS inequality."""
        if self.config.enforce_physics_guardrails:
            z_p = np.clip(np.nan_to_num(z_p, nan=-20.0, posinf=80.0, neginf=-25.0), -25.0, 80.0).astype(np.float32)
            ah_p = np.maximum(np.nan_to_num(ah_p, nan=0.0, posinf=25.0, neginf=0.0), 0.0).astype(np.float32)
            pia_p = np.maximum.accumulate(
                np.maximum(np.nan_to_num(pia_p, nan=0.0, posinf=250.0, neginf=0.0), 0.0),
                axis=1,
            ).astype(np.float32)

        all_finite = bool(np.all(np.isfinite(z_p)) and np.all(np.isfinite(pia_p)) and np.all(np.isfinite(ah_p)))
        dpia = np.diff(pia_p, axis=1)
        pia_monotonic = bool(np.all(dpia >= -1e-4))
        ah_nonneg = bool(np.all(ah_p >= -1e-6))

        nonvalid = ~valid_mask.astype(bool)
        if np.any(nonvalid):
            margin_viol = (z_p - pia_p - mds_curve_dbz[None, :])[nonvalid]
            mds_compliant_pct = round(100.0 * float(np.mean(margin_viol <= 2.0)), 2)
            mds_mean_excess_db = round(float(np.mean(np.maximum(margin_viol - 1.5, 0.0))), 3)
        else:
            mds_compliant_pct = 100.0
            mds_mean_excess_db = 0.0

        diag = {
            "all_outputs_finite": all_finite,
            "pia_monotonic_non_decreasing": pia_monotonic,
            "ah_non_negative": ah_nonneg,
            "mds_inequality_compliant_pct": mds_compliant_pct,
            "mds_mean_excess_db": mds_mean_excess_db,
            "dr_km": float(dr_km),
        }
        return z_p, pia_p, ah_p, diag

    def run_stage2_attenuation(
        self,
        sweep: DualPolSweep,
        band: BandName | None = None,
        model_choice: ModelChoice | None = None,
        gamma_h_db_per_deg: float | None = None,
        mds_curve_dbz: np.ndarray | None = None,
        is_delta_phi: bool = False,
    ) -> PipelineStage2Output:
        """Execute Stage 2 band-aware physics-constrained attenuation recovery."""
        band_eff: BandName = self.config.band if band is None else band
        choice_eff: ModelChoice = self.config.model_choice if model_choice is None else model_choice
        which = self.resolve_attenuation_model(band_eff, choice_eff)
        band_params, gamma_nom = _resolve_band(band_eff)
        gamma_eff = gamma_nom if gamma_h_db_per_deg is None else float(gamma_h_db_per_deg)
        dr_km = float(np.median(np.diff(sweep.range_km)))

        t_all = time.perf_counter()
        t_zphi = time.perf_counter()
        valid_mask = (~np.ma.getmaskarray(sweep.reflectivity)) & np.isfinite(
            np.ma.filled(sweep.reflectivity, np.nan)
        )

        if which == "v1":
            inputs_7, mds_c, zphi_res = build_v1_attenuation_inputs_from_obs(
                z_obs_dbz=sweep.reflectivity,
                zdr_obs_db=sweep.zdr,
                phi_dp_obs_deg=sweep.phi_dp,
                rho_hv_obs=sweep.rho_hv,
                range_km=sweep.range_km,
                band=band_params,
                gamma_h_db_per_deg=gamma_eff,
                mds_curve_dbz=mds_curve_dbz,
                is_delta_phi=is_delta_phi,
            )
            zphi_ms = (time.perf_counter() - t_zphi) * 1000.0
            z_p, pia_p, ah_p, echo_p, model_ms = self._infer_attenuation_v1_raw(inputs_7, mds_c)
            sev_p = None
        else:
            inputs_10, mds_c, zphi_res = build_v2_attenuation_inputs_from_obs(
                z_obs_dbz=sweep.reflectivity,
                zdr_obs_db=sweep.zdr,
                phi_dp_obs_deg=sweep.phi_dp,
                rho_hv_obs=sweep.rho_hv,
                range_km=sweep.range_km,
                band=band_params,
                gamma_h_nominal=gamma_eff,
                mds_curve_dbz=mds_curve_dbz,
                is_delta_phi=is_delta_phi,
            )
            zphi_ms = (time.perf_counter() - t_zphi) * 1000.0
            z_p, pia_p, ah_p, echo_p, sev_p, model_ms = self._infer_attenuation_v2_raw(inputs_10, dr_km=dr_km)

        z_p, pia_p, ah_p, guardrails = self._apply_physics_guardrails(
            z_p=z_p,
            pia_p=pia_p,
            ah_p=ah_p,
            valid_mask=valid_mask,
            mds_curve_dbz=mds_c,
            dr_km=dr_km,
        )
        total_ms = (time.perf_counter() - t_all) * 1000.0

        return PipelineStage2Output(
            model_used=which,
            band=band_eff,
            z_pred_dbz=z_p,
            pia_pred_db=pia_p,
            a_h_pred_db_per_km=ah_p,
            echo_prob=echo_p,
            sev_prob=sev_p,
            zphi_res=zphi_res,
            mds_curve_dbz=mds_c,
            physics_guardrails=guardrails,
            stage2_zphi_ms=round(zphi_ms, 2),
            stage2_model_ms=round(model_ms, 2),
            stage2_total_ms=round(total_ms, 2),
        )

    # ------------------------------------------------------------------
    # End-to-End Public Entrypoints
    # ------------------------------------------------------------------

    def process_nexrad_sweep(
        self,
        sweep_or_path: DualPolSweep | Path | str,
        band: BandName | None = None,
        model_choice: ModelChoice | None = None,
        clutter_threshold: float | None = None,
        enable_clutter_stage: bool | None = None,
        use_neighbor_support_gate: bool | None = None,
        gamma_h_db_per_deg: float | None = None,
        mds_curve_dbz: np.ndarray | None = None,
        is_delta_phi: bool = False,
    ) -> PipelineResult:
        """Run full 2-stage Clutter -> Attenuation pipeline on a NEXRAD sweep or file."""
        if isinstance(sweep_or_path, (str, Path)):
            p = Path(sweep_or_path)
            if p.suffix == ".npz":
                sweep = load_standardized_sweep(p)
            else:
                sweep = standardize_sweep_polar(load_nexrad_sweep(p))
        else:
            sweep = sweep_or_path
            if sweep.reflectivity.shape != (CANONICAL_N_RAYS, CANONICAL_N_GATES):
                sweep = standardize_sweep_polar(sweep)

        t_e2e = time.perf_counter()
        use_s1 = self.config.enable_clutter_stage if enable_clutter_stage is None else bool(enable_clutter_stage)
        support_gate = (
            self.config.use_neighbor_support_gate
            if use_neighbor_support_gate is None
            else bool(use_neighbor_support_gate)
        )

        if use_s1:
            s1 = self.run_stage1_clutter(
                sweep,
                clutter_threshold=clutter_threshold,
                use_neighbor_support_gate=support_gate,
            )
            sweep_for_s2 = s1.cleaned_sweep
        else:
            s1 = None
            sweep_for_s2 = sweep

        s2 = self.run_stage2_attenuation(
            sweep_for_s2,
            band=band,
            model_choice=model_choice,
            gamma_h_db_per_deg=gamma_h_db_per_deg,
            mds_curve_dbz=mds_curve_dbz,
            is_delta_phi=is_delta_phi,
        )
        e2e_ms = (time.perf_counter() - t_e2e) * 1000.0

        s1_model_ms = s1.stage1_model_ms if s1 is not None else 0.0
        s1_feat_ms = s1.stage1_feature_ms if s1 is not None else 0.0
        s1_tot_ms = s1.stage1_total_ms if s1 is not None else 0.0
        timings = {
            "stage1_feature_ms": round(s1_feat_ms, 2),
            "stage1_model_ms": round(s1_model_ms, 2),
            "stage1_total_ms": round(s1_tot_ms, 2),
            "stage2_zphi_ms": s2.stage2_zphi_ms,
            "stage2_model_ms": s2.stage2_model_ms,
            "stage2_total_ms": s2.stage2_total_ms,
            "total_model_only_ms": round(s1_model_ms + s2.stage2_model_ms, 2),
            "total_end_to_end_ms": round(e2e_ms, 2),
        }

        return PipelineResult(
            site=sweep.site,
            timestamp=sweep.timestamp,
            backend=self.backend,
            band=s2.band,
            model_used=s2.model_used,
            stage1=s1,
            stage2=s2,
            timings_ms=timings,
            sweep_shape=(int(sweep.reflectivity.shape[0]), int(sweep.reflectivity.shape[1])),
            metadata={
                "clutter_stage_enabled": use_s1,
                "clutter_threshold": self.config.clutter_threshold if clutter_threshold is None else clutter_threshold,
                "use_neighbor_support_gate": support_gate,
            },
        )

    def process_furuno_file(
        self,
        path: Path | str,
        band: BandName = "x",
        model_choice: ModelChoice | None = None,
        clutter_threshold: float | None = None,
        enable_clutter_stage: bool | None = None,
        use_neighbor_support_gate: bool | None = None,
        gamma_h_db_per_deg: float = X_BAND_GAMMA_H_NOMINAL,
    ) -> PipelineResult:
        """Run full 2-stage pipeline end-to-end on a real hardware Furuno X-band archive."""
        furuno = load_furuno_xband_sweep(path)
        t_e2e = time.perf_counter()

        use_s1 = self.config.enable_clutter_stage if enable_clutter_stage is None else bool(enable_clutter_stage)
        support_gate = (
            self.config.use_neighbor_support_gate
            if use_neighbor_support_gate is None
            else bool(use_neighbor_support_gate)
        )
        band_params, _ = _resolve_band(band)
        choice_eff: ModelChoice = self.config.model_choice if model_choice is None else model_choice
        which = self.resolve_attenuation_model(band, choice_eff)

        if use_s1:
            dp_sweep = furuno_to_dualpol_sweep(furuno)
            s1 = self.run_stage1_clutter(
                dp_sweep,
                clutter_threshold=clutter_threshold,
                use_neighbor_support_gate=support_gate,
            )
            clut = s1.clutter_result.clutter_mask
            inp = s1.clutter_result.inpainted_mask
            blank = clut & (~inp)

            # Update Furuno sweep copy with Stage 1 clutter excision + embedded inpainting
            valid_eff = furuno.valid_mask & (~blank)
            z_eff = furuno.z_obs_dbz.copy()
            if np.any(inp):
                z_eff[inp] = s1.clutter_result.z_inpainted_dbz.data[inp]
            z_eff[~valid_eff] = np.nan
            zdr_eff = np.where(valid_eff & (~clut), furuno.zdr_obs_db, np.nan)
            dphi_eff = np.where(valid_eff & (~clut), furuno.delta_phi_dp_deg, np.nan)
            rho_eff = furuno.rho_hv.copy()
            if np.any(inp):
                rho_eff[inp] = 0.96
            rho_eff[~valid_eff] = np.nan

            furuno_clean = RealFurunoSweep(
                filename=furuno.filename,
                furuno_version=furuno.furuno_version,
                timestamp=furuno.timestamp,
                elevation_deg=furuno.elevation_deg,
                native_shape=furuno.native_shape,
                native_dr_m=furuno.native_dr_m,
                native_range_min_km=furuno.native_range_min_km,
                native_range_max_km=furuno.native_range_max_km,
                dr_km=furuno.dr_km,
                r0_km=furuno.r0_km,
                mds_1km_dbz=furuno.mds_1km_dbz,
                azimuth_deg=furuno.azimuth_deg,
                range_km=furuno.range_km,
                x_km=furuno.x_km,
                y_km=furuno.y_km,
                in_radar_range=furuno.in_radar_range,
                valid_mask=valid_eff,
                z_obs_dbz=z_eff,
                zdr_obs_db=zdr_eff,
                phi_dp_raw_deg=np.where(valid_eff & (~clut), furuno.phi_dp_raw_deg, np.nan),
                delta_phi_dp_deg=dphi_eff,
                rho_hv=rho_eff,
                kdp_deg_per_km=furuno.kdp_deg_per_km,
                vel_ms=np.where(valid_eff & (~clut), furuno.vel_ms, np.nan),
                mds_curve_dbz=furuno.mds_curve_dbz,
            )
        else:
            s1 = None
            furuno_clean = furuno

        # Stage 2 on Furuno sweep using exact empirical receiver MDS curve & unwrapped Delta-Phi_DP
        t_s2 = time.perf_counter()
        t_zphi = time.perf_counter()
        valid = furuno_clean.valid_mask
        z_ma = np.ma.masked_array(furuno_clean.z_obs_dbz, mask=~valid)
        zdr_ma = np.ma.masked_array(furuno_clean.zdr_obs_db, mask=(~valid) | (~np.isfinite(furuno_clean.zdr_obs_db)))
        dphi_ma = np.ma.masked_array(
            furuno_clean.delta_phi_dp_deg, mask=(~valid) | (~np.isfinite(furuno_clean.delta_phi_dp_deg))
        )
        rho_ma = np.ma.masked_array(furuno_clean.rho_hv, mask=(~valid) | (~np.isfinite(furuno_clean.rho_hv)))

        zphi_res = zphi_recovery(
            z_obs_dbz=z_ma,
            zdr_obs_db=zdr_ma,
            phi_dp_obs_deg=dphi_ma,
            range_km=furuno_clean.range_km,
            band=band_params,
            rho_hv=rho_ma,
            gamma_h_db_per_deg=gamma_h_db_per_deg,
        )
        zphi_ms = (time.perf_counter() - t_zphi) * 1000.0

        if which == "v1":
            inputs_7 = build_real_xband_model_inputs(furuno_clean, zphi_res)
            z_p, pia_p, ah_p, echo_p, model_ms = self._infer_attenuation_v1_raw(inputs_7, furuno_clean.mds_curve_dbz)
            sev_p = None
        else:
            inputs_10 = build_real_furuno_v2_inputs(
                furuno_clean,
                zphi_res,
                freq_ghz=band_params.freq_ghz,
                gamma_h_nominal=gamma_h_db_per_deg,
            )
            z_p, pia_p, ah_p, echo_p, sev_p, model_ms = self._infer_attenuation_v2_raw(
                inputs_10, dr_km=furuno_clean.dr_km
            )

        z_p, pia_p, ah_p, guardrails = self._apply_physics_guardrails(
            z_p=z_p,
            pia_p=pia_p,
            ah_p=ah_p,
            valid_mask=valid,
            mds_curve_dbz=furuno_clean.mds_curve_dbz,
            dr_km=furuno_clean.dr_km,
        )
        s2_tot_ms = (time.perf_counter() - t_s2) * 1000.0
        e2e_ms = (time.perf_counter() - t_e2e) * 1000.0

        s2 = PipelineStage2Output(
            model_used=which,
            band=band,
            z_pred_dbz=z_p,
            pia_pred_db=pia_p,
            a_h_pred_db_per_km=ah_p,
            echo_prob=echo_p,
            sev_prob=sev_p,
            zphi_res=zphi_res,
            mds_curve_dbz=furuno_clean.mds_curve_dbz,
            physics_guardrails=guardrails,
            stage2_zphi_ms=round(zphi_ms, 2),
            stage2_model_ms=round(model_ms, 2),
            stage2_total_ms=round(s2_tot_ms, 2),
        )

        s1_model_ms = s1.stage1_model_ms if s1 is not None else 0.0
        s1_feat_ms = s1.stage1_feature_ms if s1 is not None else 0.0
        s1_tot_ms = s1.stage1_total_ms if s1 is not None else 0.0

        return PipelineResult(
            site=f"FURUNO_{furuno.furuno_version}",
            timestamp=furuno.timestamp,
            backend=self.backend,
            band=band,
            model_used=which,
            stage1=s1,
            stage2=s2,
            timings_ms={
                "stage1_feature_ms": round(s1_feat_ms, 2),
                "stage1_model_ms": round(s1_model_ms, 2),
                "stage1_total_ms": round(s1_tot_ms, 2),
                "stage2_zphi_ms": s2.stage2_zphi_ms,
                "stage2_model_ms": s2.stage2_model_ms,
                "stage2_total_ms": s2.stage2_total_ms,
                "total_model_only_ms": round(s1_model_ms + s2.stage2_model_ms, 2),
                "total_end_to_end_ms": round(e2e_ms, 2),
            },
            sweep_shape=(int(furuno.valid_mask.shape[0]), int(furuno.valid_mask.shape[1])),
            metadata={
                "filename": furuno.filename,
                "furuno_version": furuno.furuno_version,
                "elevation_deg": furuno.elevation_deg,
                "empirical_mds_1km_dbz": furuno.mds_1km_dbz,
                "native_shape": list(furuno.native_shape),
                "in_radar_range_gates": int(np.sum(np.broadcast_to(furuno.in_radar_range[None, :], furuno.valid_mask.shape))),
                "valid_echo_gates_before_s1": int(np.sum(furuno.valid_mask & furuno.in_radar_range[None, :])),
                "valid_echo_gates_after_s1": int(np.sum(furuno_clean.valid_mask & furuno.in_radar_range[None, :])),
                "clutter_excised_gates": int(np.sum(s1.clutter_result.clutter_mask)) if s1 is not None else 0,
                "clutter_inpainted_gates": int(np.sum(s1.clutter_result.inpainted_mask)) if s1 is not None else 0,
                "use_neighbor_support_gate": support_gate,
                "furuno_sweep": furuno,
            },
        )

    # ------------------------------------------------------------------
    # Combined 2-Stage Throughput & Footprint Benchmark
    # ------------------------------------------------------------------

    @torch.no_grad()
    def benchmark_combined_throughput(
        self,
        band: BandName = "x",
        model_choice: ModelChoice = "auto",
        sweep_hw: tuple[int, int] = (CANONICAL_N_RAYS, CANONICAL_N_GATES),
        n_warmup: int = 4,
        n_iters: int = 12,
    ) -> dict[str, Any]:
        """Benchmark combined 2-stage (Stage 1 + Stage 2) inference latency, VRAM, and disk size."""
        h, w = sweep_hw
        which = self.resolve_attenuation_model(band, model_choice)
        band_params, gamma_nom = _resolve_band(band)

        rng = np.random.default_rng(42)
        feats_clut = np.zeros((10, h, w), dtype=np.float32)
        valid = (rng.random((h, w)) > 0.35).astype(np.float32)
        feats_clut[0] = valid * 0.55
        feats_clut[3] = valid * 0.96
        feats_clut[9] = valid

        r_km = 2.125 + CANONICAL_DR_KM * np.arange(w, dtype=np.float32)
        mds_c = (band_params.mds_1km_dbz + 20.0 * np.log10(np.maximum(r_km, 0.5))).astype(np.float32)

        if which == "v1":
            feats_att = np.zeros((7, h, w), dtype=np.float32)
            feats_att[0] = valid * 0.55
            feats_att[2] = valid * 0.30
            feats_att[3] = valid * 0.96
            feats_att[4] = valid * 0.45
            feats_att[5] = valid * 0.65
            feats_att[6] = valid
        else:
            feats_att = np.zeros((10, h, w), dtype=np.float32)
            feats_att[0] = np.where(valid > 0.5, 32.0, mds_c[None, :] - 2.0)
            feats_att[2] = valid * 25.0
            feats_att[3] = valid * 0.97
            feats_att[4] = valid
            feats_att[5] = np.where(valid > 0.5, 36.0, mds_c[None, :] - 2.0)
            feats_att[6] = np.broadcast_to(mds_c[None, :], (h, w))
            feats_att[7] = valid * 6.0
            feats_att[8] = (band_params.freq_ghz - 9.4) / 4.2
            feats_att[9] = gamma_nom / 0.52

        # Warm up both stages
        _ = self._get_clutter_model()
        _ = self._get_attenuation_model(which)
        dev = self.torch_device
        if dev.type == "cuda" and not self.is_onnx:
            torch.cuda.reset_peak_memory_stats(dev)

        for _ in range(n_warmup):
            _ = self._infer_clutter_raw(feats_clut)
            if which == "v1":
                _ = self._infer_attenuation_v1_raw(feats_att, mds_c)
            else:
                _ = self._infer_attenuation_v2_raw(feats_att)

        if dev.type == "cuda" and not self.is_onnx:
            torch.cuda.reset_peak_memory_stats(dev)

        s1_times: list[float] = []
        s2_times: list[float] = []
        for _ in range(n_iters):
            _, _, _, t1 = self._infer_clutter_raw(feats_clut)
            if which == "v1":
                _, _, _, _, t2 = self._infer_attenuation_v1_raw(feats_att, mds_c)
            else:
                _, _, _, _, _, t2 = self._infer_attenuation_v2_raw(feats_att)
            s1_times.append(t1)
            s2_times.append(t2)

        s1_ms = float(np.mean(s1_times))
        s2_ms = float(np.mean(s2_times))
        comb_ms = s1_ms + s2_ms
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(dev) / 1e6, 1)
            if (dev.type == "cuda" and not self.is_onnx)
            else 0.0
        )

        # Disk footprint of the active 2-stage artifact pair
        if self.backend == "onnx_int8":
            p1 = self.config.clutter_onnx_int8_path
            p2 = self.config.attenuation_v1_onnx_int8_path if which == "v1" else self.config.attenuation_v2_onnx_int8_path
        elif self.backend == "onnx_fp32":
            p1 = self.config.clutter_onnx_fp32_path
            p2 = self.config.attenuation_v1_onnx_fp32_path if which == "v1" else self.config.attenuation_v2_onnx_fp32_path
        else:
            p1 = self.config.clutter_ckpt_path
            p2 = self.config.attenuation_v1_ckpt_path if which == "v1" else self.config.attenuation_v2_ckpt_path

        s1_mb = round(p1.stat().st_size / 1e6, 2) if (p1 is not None and p1.exists()) else 0.0
        s2_mb = round(p2.stat().st_size / 1e6, 2) if (p2 is not None and p2.exists()) else 0.0

        return {
            "backend": self.backend,
            "band": band,
            "attenuation_model": which,
            "sweep_shape": [h, w],
            "device_name": (
                torch.cuda.get_device_name(0)
                if (dev.type == "cuda" and not self.is_onnx and torch.cuda.is_available())
                else f"CPU (ort_threads={self.config.ort_intra_op_threads})"
            ),
            "stage1_clutter_ms": round(s1_ms, 2),
            "stage2_attenuation_ms": round(s2_ms, 2),
            "combined_2stage_model_ms": round(comb_ms, 2),
            "speedup_vs_4000ms_wsr88d_xrt": round(WSR88D_SWEEP_BUDGET_MS / max(comb_ms, 1e-6), 2),
            "peak_vram_mb": peak_vram_mb,
            "stage1_disk_mb": s1_mb,
            "stage2_disk_mb": s2_mb,
            "combined_disk_mb": round(s1_mb + s2_mb, 2),
        }
