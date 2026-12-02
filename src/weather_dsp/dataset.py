"""Day 3: Multi-volume NEXRAD dataset pipeline & paired synthetic ground-truth generator.

Prepares leak-free train / val / test datasets for Week 3 RTX 5070 AI+Physics models
targeting the exact two Day 2 classical failure modes:
  1. X-Band Rain Attenuation Recovery (surviving gates + extinguished <MDS blind zones)
  2. Wind-Farm Clutter Excision (exact turbine masks + embedded-clutter inpainting +
     zero-shot evaluation on the 5 real KDDC Kansas wind farms vs. supercell TDS/hail)

Design invariants:
  - Strictly site-disjoint and event-disjoint train / val / test splits (`KFWS` and
    `KDDC` are strictly held out in `test`).
  - Zero below-MDS leakage: every X-band attenuation input channel (`z_obs_x`,
    `zdr_obs_x`, `phi_dp_obs_x`, `rho_hv`, `mds_margin`, `zphi_prior_z`, `valid_mask`)
    is strictly zero wherever the X-band observation falls below MDS.
  - Polar-native geometry: standardized `(720, 512)` grid (0.5 deg azimuth x 0.25 km
    range, 2.125..129.875 km) with circular azimuth wrap for patch extraction and
    physically valid azimuth-only flip augmentation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.utils.data import Dataset

from weather_dsp.attenuation_baselines import (
    AttenuationRecoveryResult,
    XBandDualPolObservation,
    simulate_xband_with_noisy_phidp,
    zphi_recovery,
)
from weather_dsp.clutter_baselines import (
    FuzzyClutterConfig,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
)
from weather_dsp.nexrad import DualPolSweep, fetch_nexrad_key, load_nexrad_sweep
from weather_dsp.physics import BandAttenuationParams, X_BAND

SplitName = Literal["train", "val", "test"]

# Canonical standardized polar grid: 720 rays (0.5 deg) x 512 gates (0.25 km: 2.125..129.875 km)
CANONICAL_N_RAYS: int = 720
CANONICAL_N_GATES: int = 512
CANONICAL_R0_KM: float = 2.125
CANONICAL_DR_KM: float = 0.25

# Exact channel schemas matching Week 3 PyTorch training contracts
ATTENUATION_INPUT_CHANNELS: tuple[str, ...] = (
    "z_obs_x",
    "zdr_obs_x",
    "phi_dp_obs_x",
    "rho_hv",
    "mds_margin",
    "zphi_prior_z",
    "valid_mask",
)

ATTENUATION_TARGET_CHANNELS: tuple[str, ...] = (
    "z_true_dbz",
    "pia_h_true_db",
)

CLUTTER_INPUT_CHANNELS: tuple[str, ...] = (
    "z_dbz",
    "vel_ms",
    "zdr_db",
    "rho_hv",
    "sd_z_db",
    "sd_zdr_db",
    "sd_phi_deg",
    "sd_vel_ms",
    "fuzzy_cmd_score",
    "valid_mask",
)


@dataclass(frozen=True)
class VolumeSpec:
    """Metadata for a single public NOAA NEXRAD Level-II storm volume."""

    volume_id: str
    split: SplitName
    site: str
    event_date: str
    s3_key: str
    description: str
    storm_type: str
    eval_lim_km: float = 120.0


# Curated, strictly site-disjoint and event-disjoint multi-volume NEXRAD catalog.
# Held-out test cases are the exact Day 1-2 KFWS & KDDC benchmark volumes.
DATASET_CATALOG: tuple[VolumeSpec, ...] = (
    # --- TRAIN (7 distinct radar sites & convective events) ---
    VolumeSpec(
        volume_id="ktlx_moore_2013",
        split="train",
        site="KTLX",
        event_date="2013-05-20",
        s3_key="2013/05/20/KTLX/KTLX20130520_200356_V06.gz",
        description="Moore, OK EF5 tornadic supercell (TDS + giant hail + convective line)",
        storm_type="supercell_tds",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kict_andover_2022",
        split="train",
        site="KICT",
        event_date="2022-04-30",
        s3_key="2022/04/30/KICT/KICT20220430_011040_V06",
        description="Andover, KS EF3 tornado supercell (TDS + hail + Plains wind-farm region)",
        storm_type="supercell_tds",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kdmx_derecho_2020",
        split="train",
        site="KDMX",
        event_date="2020-08-10",
        s3_key="2020/08/10/KDMX/KDMX20200810_160104_V06",
        description="Des Moines, IA 2020 Midwest Derecho bow echo (extreme linear rain path)",
        storm_type="bow_echo",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="koax_elkhorn_2024",
        split="train",
        site="KOAX",
        event_date="2024-04-26",
        s3_key="2024/04/26/KOAX/KOAX20240426_203318_V06",
        description="Elkhorn, NE EF4 supercell (massive TDS + severe hail cores)",
        storm_type="supercell_tds",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="khgx_derecho_2024",
        split="train",
        site="KHGX",
        event_date="2024-05-16",
        s3_key="2024/05/16/KHGX/KHGX20240516_231312_V06",
        description="Houston, TX 2024 Derecho bow echo (intense Gulf Coast rain attenuation)",
        storm_type="bow_echo",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="klot_derecho_2020",
        split="train",
        site="KLOT",
        event_date="2020-08-10",
        s3_key="2020/08/10/KLOT/KLOT20200810_200456_V06",
        description="Chicago, IL 2020 Derecho QLCS / bow echo (heavy stratiform + convective rain)",
        storm_type="bow_echo",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kbmx_pelham_2021",
        split="train",
        site="KBMX",
        event_date="2021-03-25",
        s3_key="2021/03/25/KBMX/KBMX20210325_183345_V06",
        description="Birmingham / Pelham, AL Southeast long-track tornadic supercell",
        storm_type="supercell_tds",
        eval_lim_km=120.0,
    ),
    # --- VAL (2 distinct radar sites & convective events) ---
    VolumeSpec(
        volume_id="klsx_quadstate_2021",
        split="val",
        site="KLSX",
        event_date="2021-12-11",
        s3_key="2021/12/11/KLSX/KLSX20211211_020401_V06",
        description="Edwardsville / St. Louis, MO-IL Quad-State tornado supercell & squall line",
        storm_type="supercell_squall",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="klbb_matador_2023",
        split="val",
        site="KLBB",
        event_date="2023/06/22".replace("/", "-"),
        s3_key="2023/06/22/KLBB/KLBB20230622_005133_V06",
        description="Matador, TX tornadic supercell (intense hail core + West TX wind corridor)",
        storm_type="supercell_hail",
        eval_lim_km=120.0,
    ),
    # --- HELD-OUT TEST (exact Day 1-2 benchmark volumes; never used for train/val) ---
    VolumeSpec(
        volume_id="kfws_bowecho_2024",
        split="test",
        site="KFWS",
        event_date="2024-05-28",
        s3_key="2024/05/28/KFWS/KFWS20240528_112131_V06",
        description="Dallas-Fort Worth, TX severe bow echo (Day 1-2 benchmark: 27.1% <MDS)",
        storm_type="bow_echo",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kddc_supercell_2016",
        split="test",
        site="KDDC",
        event_date="2016-05-24",
        s3_key="2016/05/24/KDDC/KDDC20160524_232840_V06.gz",
        description="Dodge City, KS 71 dBZ tornadic supercell + 5 real KS wind farms (Day 1-2 benchmark)",
        storm_type="supercell_windfarms",
        eval_lim_km=100.0,
    ),
)


def get_catalog_by_split(split: SplitName | None = None) -> list[VolumeSpec]:
    """Return catalog entries filtered by split (or all entries if split is None)."""
    if split is None:
        return list(DATASET_CATALOG)
    return [v for v in DATASET_CATALOG if v.split == split]


def verify_catalog_disjointness(catalog: tuple[VolumeSpec, ...] = DATASET_CATALOG) -> None:
    """Assert zero radar-site, volume-ID, or filename leakage across train/val/test."""
    by_split: dict[str, list[VolumeSpec]] = {"train": [], "val": [], "test": []}
    for spec in catalog:
        by_split[spec.split].append(spec)

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        sites_a = {v.site for v in by_split[a]}
        sites_b = {v.site for v in by_split[b]}
        overlap_sites = sites_a & sites_b
        if overlap_sites:
            raise ValueError(f"Radar site leakage between {a} and {b}: {overlap_sites}")

        keys_a = {Path(v.s3_key).name for v in by_split[a]}
        keys_b = {Path(v.s3_key).name for v in by_split[b]}
        if keys_a & keys_b:
            raise ValueError(f"Archive file leakage between {a} and {b}: {keys_a & keys_b}")

        # Ensure dates do not overlap between test and train/val
        if "test" in (a, b):
            dates_a = {v.event_date for v in by_split[a]}
            dates_b = {v.event_date for v in by_split[b]}
            if dates_a & dates_b:
                raise ValueError(f"Event date leakage between {a} and {b}: {dates_a & dates_b}")


def fetch_catalog_volumes(
    raw_dir: Path,
    splits: tuple[SplitName, ...] = ("train", "val", "test"),
    catalog: tuple[VolumeSpec, ...] = DATASET_CATALOG,
) -> dict[str, Path]:
    """Ensure all requested catalog NEXRAD Level-II archives are cached locally."""
    verify_catalog_disjointness(catalog)
    paths: dict[str, Path] = {}
    for spec in catalog:
        if spec.split not in splits:
            continue
        paths[spec.volume_id] = fetch_nexrad_key(spec.s3_key, raw_dir)
    return paths


def standardize_sweep_polar(
    sweep: DualPolSweep,
    n_rays: int = CANONICAL_N_RAYS,
    n_gates: int = CANONICAL_N_GATES,
    r0_km: float = CANONICAL_R0_KM,
    dr_km: float = CANONICAL_DR_KM,
) -> DualPolSweep:
    """
    Resample a DualPolSweep onto a canonical uniform polar grid `(n_rays, n_gates)`.

    Uses circular nearest-azimuth alignment and nearest-range-gate indexing so sharp
    storm gradients, clutter spikes, and dual-pol textures are preserved without blurring.
    """
    target_az = (np.arange(n_rays, dtype=np.float64) + 0.5) * (360.0 / n_rays)
    target_r = r0_km + dr_km * np.arange(n_gates, dtype=np.float64)

    # Circular nearest azimuth index
    src_az = sweep.azimuth_deg % 360.0
    diff_az = np.abs(target_az[:, None] - src_az[None, :])
    diff_az = np.minimum(diff_az, 360.0 - diff_az)
    az_idx = np.argmin(diff_az, axis=1)

    # Nearest range gate index (mask out-of-bounds gates beyond source range)
    src_r = sweep.range_km
    rng_idx = np.argmin(np.abs(target_r[:, None] - src_r[None, :]), axis=1)
    rng_oob = np.abs(target_r - src_r[rng_idx]) > (0.75 * dr_km)

    def _remap(field: np.ma.MaskedArray) -> np.ma.MaskedArray:
        sub = field[az_idx, :][:, rng_idx].copy()
        if np.any(rng_oob):
            mask = np.ma.getmaskarray(sub).copy()
            mask[:, rng_oob] = True
            sub = np.ma.masked_array(np.ma.filled(sub, np.nan), mask=mask)
        return sub

    az_rad = np.deg2rad(target_az)[:, None]
    cos_e = np.cos(np.deg2rad(sweep.elevation_deg))
    x_km = target_r[None, :] * cos_e * np.sin(az_rad)
    y_km = target_r[None, :] * cos_e * np.cos(az_rad)

    return DualPolSweep(
        site=sweep.site,
        timestamp=sweep.timestamp,
        elevation_deg=sweep.elevation_deg,
        azimuth_deg=target_az,
        range_km=target_r,
        x_km=x_km,
        y_km=y_km,
        reflectivity=_remap(sweep.reflectivity),
        velocity=_remap(sweep.velocity),
        zdr=_remap(sweep.zdr),
        rho_hv=_remap(sweep.rho_hv),
        phi_dp=_remap(sweep.phi_dp),
    )


def save_standardized_sweep(sweep: DualPolSweep, out_path: Path) -> None:
    """Persist a standardized DualPolSweep as a compressed NPZ archive."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _pack(ma: np.ma.MaskedArray) -> tuple[np.ndarray, np.ndarray]:
        return np.ma.filled(ma, np.nan).astype(np.float32), np.ma.getmaskarray(ma).astype(bool)

    z_d, z_m = _pack(sweep.reflectivity)
    v_d, v_m = _pack(sweep.velocity)
    zdr_d, zdr_m = _pack(sweep.zdr)
    rho_d, rho_m = _pack(sweep.rho_hv)
    phi_d, phi_m = _pack(sweep.phi_dp)

    np.savez_compressed(
        out_path,
        site=np.array(sweep.site),
        timestamp=np.array(sweep.timestamp),
        elevation_deg=np.array(sweep.elevation_deg, dtype=np.float32),
        azimuth_deg=sweep.azimuth_deg.astype(np.float32),
        range_km=sweep.range_km.astype(np.float32),
        z_data=z_d,
        z_mask=z_m,
        v_data=v_d,
        v_mask=v_m,
        zdr_data=zdr_d,
        zdr_mask=zdr_m,
        rho_data=rho_d,
        rho_mask=rho_m,
        phi_data=phi_d,
        phi_mask=phi_m,
    )


def load_standardized_sweep(path: Path) -> DualPolSweep:
    """Load a standardized DualPolSweep from a compressed NPZ archive."""
    with np.load(path, allow_pickle=False) as d:
        az = d["azimuth_deg"].astype(np.float64)
        rng_km = d["range_km"].astype(np.float64)
        elev = float(d["elevation_deg"])
        az_rad = np.deg2rad(az)[:, None]
        cos_e = np.cos(np.deg2rad(elev))
        x_km = rng_km[None, :] * cos_e * np.sin(az_rad)
        y_km = rng_km[None, :] * cos_e * np.cos(az_rad)
        return DualPolSweep(
            site=str(d["site"]),
            timestamp=str(d["timestamp"]),
            elevation_deg=elev,
            azimuth_deg=az,
            range_km=rng_km,
            x_km=x_km,
            y_km=y_km,
            reflectivity=np.ma.masked_array(d["z_data"], mask=d["z_mask"]),
            velocity=np.ma.masked_array(d["v_data"], mask=d["v_mask"]),
            zdr=np.ma.masked_array(d["zdr_data"], mask=d["zdr_mask"]),
            rho_hv=np.ma.masked_array(d["rho_data"], mask=d["rho_mask"]),
            phi_dp=np.ma.masked_array(d["phi_data"], mask=d["phi_mask"]),
        )


# =============================================================================
# TASK 1: X-Band Attenuation Recovery Ground-Truth & Feature Builder
# =============================================================================


@dataclass(frozen=True)
class AttenuationSimConfig:
    """Physics forward-model parameters for an attenuation training/eval realization."""

    gamma_h_db_per_deg: float = 0.28
    phi0_deg: float = 40.0
    z_noise_std_db: float = 0.5
    zdr_noise_std_db: float = 0.2
    phi_noise_std_deg: float = 2.0
    z_cal_bias_db: float = 0.8
    dsd_gamma_rel_std: float = 0.08
    add_delta_hv: bool = True
    add_rho_hv_snr_noise: bool = True
    seed: int = 42


def sample_randomized_attenuation_config(seed: int) -> AttenuationSimConfig:
    """Domain-randomized X-band physics config for training robustness."""
    rng = np.random.default_rng(seed)
    return AttenuationSimConfig(
        gamma_h_db_per_deg=float(rng.uniform(0.22, 0.34)),
        phi0_deg=float(rng.uniform(20.0, 90.0)),
        z_noise_std_db=float(rng.uniform(0.35, 0.85)),
        zdr_noise_std_db=float(rng.uniform(0.15, 0.35)),
        phi_noise_std_deg=float(rng.uniform(1.5, 3.5)),
        z_cal_bias_db=float(rng.uniform(-1.5, 1.5)),
        dsd_gamma_rel_std=float(rng.uniform(0.05, 0.12)),
        add_delta_hv=True,
        add_rho_hv_snr_noise=True,
        seed=seed,
    )


@dataclass
class AttenuationSweepSample:
    """Full-sweep paired X-band input tensor, S-band ground truth, and diagnostic masks."""

    volume_id: str
    split: SplitName
    inputs: np.ndarray              # (7, n_rays, n_gates) float32 normalized
    targets: np.ndarray             # (2, n_rays, n_gates) float32 raw physical units [Z_true_dBZ, PIA_H_dB]
    true_valid_mask: np.ndarray     # (n_rays, n_gates) bool
    surviving_mask: np.ndarray      # (n_rays, n_gates) bool (valid & above MDS)
    extinguished_mask: np.ndarray   # (n_rays, n_gates) bool (true echo fell below MDS!)
    severe_mask: np.ndarray         # (n_rays, n_gates) bool (met Z_true >= 40 dBZ)
    mds_curve_dbz: np.ndarray       # (n_gates,) float32
    zphi_prior_z_dbz: np.ndarray    # (n_rays, n_gates) float32 (NaN where masked)
    zphi_prior_pia_db: np.ndarray   # (n_rays, n_gates) float32
    sim_config: AttenuationSimConfig
    x_obs: XBandDualPolObservation | None = None
    zphi_res: AttenuationRecoveryResult | None = None


def build_attenuation_sweep_sample(
    sweep: DualPolSweep,
    volume_id: str,
    split: SplitName,
    sim_cfg: AttenuationSimConfig | None = None,
    band: BandAttenuationParams = X_BAND,
    keep_diagnostics: bool = False,
) -> AttenuationSweepSample:
    """
    Build a strictly leak-free X-band attenuation recovery sweep sample.

    Leak-free guarantee:
    - All 7 input channels are computed strictly from surviving above-MDS X-band
      observables (`z_obs`, `zdr_obs`, `phi_dp_obs`, masked `rho_hv_obs`, `mds_curve`)
      and strictly zeroed wherever `valid_mask == 0` (including below-MDS blind zones).
    - `phi0` baseline is estimated solely from observed surviving `phi_dp_obs` gates.
    """
    cfg = sim_cfg if sim_cfg is not None else AttenuationSimConfig()
    rng = np.random.default_rng(cfg.seed + 10_000)

    x_obs = simulate_xband_with_noisy_phidp(
        z_true_dbz=sweep.reflectivity,
        zdr_true_db=sweep.zdr,
        range_km=sweep.range_km,
        rho_hv=sweep.rho_hv,
        band=band,
        gamma_h_db_per_deg=cfg.gamma_h_db_per_deg,
        phi0_deg=cfg.phi0_deg,
        z_noise_std_db=cfg.z_noise_std_db,
        zdr_noise_std_db=cfg.zdr_noise_std_db,
        phi_noise_std_deg=cfg.phi_noise_std_deg,
        z_cal_bias_db=cfg.z_cal_bias_db,
        add_delta_hv=cfg.add_delta_hv,
        dsd_gamma_rel_std=cfg.dsd_gamma_rel_std,
        seed=cfg.seed,
    )
    att = x_obs.att_obs

    z_obs_mask = np.ma.getmaskarray(att.z_obs_dbz)
    valid = (~z_obs_mask).astype(bool)
    z_obs_raw = np.ma.filled(att.z_obs_dbz, np.nan).astype(np.float64)
    zdr_obs_raw = np.ma.filled(att.zdr_obs_db, np.nan).astype(np.float64)
    phi_obs_raw = np.ma.filled(x_obs.phi_dp_obs_deg, np.nan).astype(np.float64)
    mds_curve = att.mds_curve_dbz.astype(np.float64)

    # SNR margin above MDS floor (strictly 0 where masked/extinguished)
    mds_margin = np.where(valid & np.isfinite(z_obs_raw), np.maximum(z_obs_raw - mds_curve[None, :], 0.0), 0.0)

    # Causal X-band observed rho_hv: STRICTLY masked below MDS + optional SNR degradation near MDS
    rho_raw = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)
    if cfg.add_rho_hv_snr_noise:
        snr_drop = 0.04 * np.exp(-mds_margin / 5.0)
        rho_noise = rng.normal(0.0, 0.008, size=rho_raw.shape) * (1.0 + 3.0 * np.exp(-mds_margin / 6.0))
        rho_obs_raw = np.clip(rho_raw - snr_drop + rho_noise, 0.2, 1.05)
    else:
        rho_obs_raw = rho_raw.copy()
    rho_obs_mask = z_obs_mask | np.ma.getmaskarray(sweep.rho_hv) | (~np.isfinite(rho_obs_raw))
    rho_obs_ma = np.ma.masked_array(rho_obs_raw, mask=rho_obs_mask)

    # Classical ZPHI prior computed strictly from causal X-band observables
    zphi_res = zphi_recovery(
        z_obs_dbz=att.z_obs_dbz,
        zdr_obs_db=att.zdr_obs_db,
        phi_dp_obs_deg=x_obs.phi_dp_obs_deg,
        range_km=sweep.range_km,
        band=band,
        rho_hv=rho_obs_ma,
    )
    zphi_z_raw = np.ma.filled(zphi_res.z_corr_dbz, np.nan).astype(np.float64)

    # Estimate system phase offset phi0 strictly from observed surviving gates
    finite_phi = phi_obs_raw[valid & np.isfinite(phi_obs_raw)]
    phi0_est = float(np.percentile(finite_phi, 5)) if finite_phi.size > 20 else 40.0
    dphi_obs = np.where(valid & np.isfinite(phi_obs_raw), phi_obs_raw - phi0_est, 0.0)

    # Build normalized 7-channel float32 tensor — strictly 0 wherever valid == False!
    ch_z_obs = np.where(valid & np.isfinite(z_obs_raw), (np.clip(z_obs_raw, -25.0, 75.0) + 20.0) / 80.0, 0.0)
    ch_zdr = np.where(valid & np.isfinite(zdr_obs_raw), np.clip(zdr_obs_raw, -4.0, 8.0) / 6.0, 0.0)
    ch_phi = np.where(valid & np.isfinite(phi_obs_raw), np.clip(dphi_obs, -10.0, 200.0) / 100.0, 0.0)
    ch_rho = np.where(valid & (~rho_obs_mask), np.clip(rho_obs_raw, 0.0, 1.05), 0.0)
    ch_mds = np.where(valid, np.clip(mds_margin, 0.0, 80.0) / 60.0, 0.0)
    ch_zphi = np.where(valid & np.isfinite(zphi_z_raw), (np.clip(zphi_z_raw, -25.0, 80.0) + 20.0) / 80.0, 0.0)
    ch_valid = valid.astype(np.float32)

    inputs = np.stack(
        [ch_z_obs, ch_zdr, ch_phi, ch_rho, ch_mds, ch_zphi, ch_valid], axis=0
    ).astype(np.float32)

    # Enforce strict zeroing on invalid/extinguished gates (belt-and-suspenders anti-leakage)
    inputs[:, ~valid] = 0.0

    # Ground-truth targets in physical units: [Z_true_dBZ, PIA_H_true_dB]
    true_valid = ~np.ma.getmaskarray(sweep.reflectivity)
    z_true_raw = np.ma.filled(sweep.reflectivity, -20.0).astype(np.float32)
    pia_true_raw = att.pia_h_db.astype(np.float32)
    targets = np.stack([z_true_raw, pia_true_raw], axis=0).astype(np.float32)

    # Meteorological & severe masks
    rho_true_fill = np.ma.filled(sweep.rho_hv, 0.0).astype(np.float64)
    is_met = (rho_true_fill >= 0.85) | (z_true_raw >= 50.0)
    surviving_mask = true_valid & valid
    extinguished_mask = att.extinguished_mask.astype(bool)
    severe_mask = true_valid & is_met & (z_true_raw >= 40.0)

    return AttenuationSweepSample(
        volume_id=volume_id,
        split=split,
        inputs=inputs,
        targets=targets,
        true_valid_mask=true_valid,
        surviving_mask=surviving_mask,
        extinguished_mask=extinguished_mask,
        severe_mask=severe_mask,
        mds_curve_dbz=mds_curve.astype(np.float32),
        zphi_prior_z_dbz=zphi_z_raw.astype(np.float32),
        zphi_prior_pia_db=zphi_res.pia_h_est_db.astype(np.float32),
        sim_config=cfg,
        x_obs=x_obs if keep_diagnostics else None,
        zphi_res=zphi_res if keep_diagnostics else None,
    )


def score_attenuation_predictions(
    z_pred_dbz: np.ndarray,
    pia_pred_db: np.ndarray,
    sample: AttenuationSweepSample,
    range_km: np.ndarray,
    lim_km: float = 120.0,
) -> dict:
    """
    Evaluate predicted `[Z_pred, PIA_H_pred]` across BOTH surviving AND extinguished
    below-MDS blind zones (apples-to-apples with Day 2 ZPHI baselines).
    """
    in_dom = range_km[None, :] <= lim_km
    z_true = sample.targets[0].astype(np.float64)
    pia_true = sample.targets[1].astype(np.float64)
    z_p = z_pred_dbz.astype(np.float64)
    pia_p = pia_pred_db.astype(np.float64)

    met_surv = sample.surviving_mask & in_dom & (z_true >= 15.0)
    met_ext = sample.extinguished_mask & in_dom & (z_true >= 15.0)
    sev_all = sample.severe_mask & in_dom
    sev_surv = sev_all & sample.surviving_mask
    sev_ext = sev_all & sample.extinguished_mask

    def _stats(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict:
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
    sev_within5_all = int(np.sum(sev_all & np.isfinite(z_p) & (np.abs(z_p - z_true) <= 5.0)))
    sev_within5_ext = int(np.sum(sev_ext & np.isfinite(z_p) & (np.abs(z_p - z_true) <= 5.0)))

    return {
        "surviving_weather_z15": _stats(z_p, z_true, met_surv),
        "extinguished_weather_z15": _stats(z_p, z_true, met_ext),
        "surviving_severe_z40": _stats(z_p, z_true, sev_surv),
        "extinguished_severe_z40": _stats(z_p, z_true, sev_ext),
        "all_severe_z40": _stats(z_p, z_true, sev_all),
        "pia_h_surviving": _stats(pia_p, pia_true, met_surv),
        "pia_h_extinguished": _stats(pia_p, pia_true, met_ext),
        "severe_blindzone_recovery": {
            "total_severe_gates": n_sev_all,
            "extinguished_severe_gates": n_sev_ext,
            "extinguished_pct": round(100.0 * n_sev_ext / max(n_sev_all, 1), 1),
            "all_severe_recovered_ge_40dbz_pct": round(100.0 * sev_rec_all / max(n_sev_all, 1), 1),
            "extinguished_recovered_ge_40dbz_pct": round(100.0 * sev_rec_ext / max(n_sev_ext, 1), 1),
            "all_severe_within_5db_pct": round(100.0 * sev_within5_all / max(n_sev_all, 1), 1),
            "extinguished_within_5db_pct": round(100.0 * sev_within5_ext / max(n_sev_ext, 1), 1),
        },
    }


# =============================================================================
# TASK 2: KDDC-Calibrated Synthetic Wind-Farm Clutter Injection & Builder
# =============================================================================


@dataclass(frozen=True)
class WindFarmClusterInfo:
    """Metadata describing one synthetically injected wind-farm cluster."""

    center_x_km: float
    center_y_km: float
    center_range_km: float
    n_turbines: int
    embedded_in_weather: bool
    n_clutter_gates: int
    max_z_dbz: float


@dataclass
class SyntheticClutterSweep:
    """Cluttered sweep paired with clean pre-injection weather and exact clutter mask."""

    clean_sweep: DualPolSweep
    cluttered_sweep: DualPolSweep
    clutter_mask: np.ndarray              # (n_rays, n_gates) bool exact injected turbine mask
    embedded_clutter_mask: np.ndarray     # (n_rays, n_gates) bool injected over Z_clean >= 15 dBZ
    supervision_mask: np.ndarray          # (n_rays, n_gates) bool clean training/eval mask
    storm_tds_mask: np.ndarray            # (n_rays, n_gates) bool hard-negative hail/TDS gates
    clusters: list[WindFarmClusterInfo]


def synthesize_wind_farm_clutter(
    sweep: DualPolSweep,
    n_farms: int = 5,
    embedded_fraction: float = 0.4,
    min_range_km: float = 14.0,
    max_range_km: float = 78.0,
    seed: int = 101,
) -> SyntheticClutterSweep:
    """
    Inject physically realistic, KDDC-calibrated synthetic wind-farm turbine signatures
    onto a real NEXRAD sweep for exact pixel-level ground-truth clutter supervision.

    Empirical calibration (from KDDC 5 real Kansas wind farms):
    - Multi-turbine rows (14-38 turbines over 5-12 km footprints) with beam-smeared cores
      and 1-5 gate down-range multipath clutter tails.
    - High local reflectivity texture SD(Z) ~ 8-15 dB, peaks 45-66 dBZ.
    - Depressed rho_hv ~ 0.55-0.88 (slightly higher ~0.80-0.93 when embedded in storm).
    - Negative-skewed erratic Z_DR (mean -1.8..+0.8 dB, local SD ~ 2.5-4.0 dB).
    - High circular SD(Phi_DP) ~ 25-60 deg.
    - Bimodal Doppler velocity (near-zero tower return + spinning-blade sidebands).
    - Linear power superposition when embedded in weather (`Z_lin = Z_wx + Z_wf`) with
      CSR-weighted blending and incoherent cross-term rho_hv decorrelation.
    """
    rng = np.random.default_rng(seed)
    n_rays, n_gates = sweep.reflectivity.shape
    dr_km = float(np.median(np.diff(sweep.range_km)))
    daz_deg = 360.0 / n_rays

    z_clean_mask = np.ma.getmaskarray(sweep.reflectivity).copy()
    z_clean = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    v_clean_mask = np.ma.getmaskarray(sweep.velocity).copy()
    v_clean = np.ma.filled(sweep.velocity, np.nan).astype(np.float64)
    zdr_clean_mask = np.ma.getmaskarray(sweep.zdr).copy()
    zdr_clean = np.ma.filled(sweep.zdr, np.nan).astype(np.float64)
    rho_clean_mask = np.ma.getmaskarray(sweep.rho_hv).copy()
    rho_clean = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)
    phi_clean_mask = np.ma.getmaskarray(sweep.phi_dp).copy()
    phi_clean = np.ma.filled(sweep.phi_dp, np.nan).astype(np.float64)

    # Identify clean storm regions (avoid overwriting existing core TDS gates so we keep hard negatives!)
    in_band = (sweep.range_km[None, :] >= min_range_km) & (sweep.range_km[None, :] <= max_range_km)
    storm_tds_mask = (~z_clean_mask) & (z_clean >= 45.0) & np.isfinite(rho_clean) & (rho_clean < 0.88)
    weather_embed_cand = (
        in_band
        & (~z_clean_mask)
        & (z_clean >= 20.0)
        & (z_clean <= 50.0)
        & np.isfinite(rho_clean)
        & (rho_clean >= 0.92)
    )
    clear_cand = in_band & (z_clean_mask | (z_clean < 12.0))

    n_embed_target = int(round(n_farms * embedded_fraction))
    placed_centers: list[tuple[float, float]] = []

    z_wf_lin = np.zeros((n_rays, n_gates), dtype=np.float64)
    zdr_wf_num = np.zeros((n_rays, n_gates), dtype=np.float64)
    rho_wf_num = np.zeros((n_rays, n_gates), dtype=np.float64)
    vel_wf_num = np.zeros((n_rays, n_gates), dtype=np.float64)
    phi_wf_sin = np.zeros((n_rays, n_gates), dtype=np.float64)
    phi_wf_cos = np.zeros((n_rays, n_gates), dtype=np.float64)
    wf_weight_sum = np.zeros((n_rays, n_gates), dtype=np.float64)

    clusters: list[WindFarmClusterInfo] = []

    for idx in range(n_farms):
        want_embedded = idx < n_embed_target
        cand_mask = weather_embed_cand if (want_embedded and np.sum(weather_embed_cand) > 50) else clear_cand
        cand_coords = np.argwhere(cand_mask)
        if cand_coords.size == 0:
            cand_coords = np.argwhere(in_band)

        # Pick a farm center separated by >= 14 km from previous farms
        cx, cy, cr = 0.0, 0.0, 35.0
        chosen = False
        for _ in range(40):
            ri, gi = cand_coords[int(rng.integers(0, len(cand_coords)))]
            tx, ty = float(sweep.x_km[ri, gi]), float(sweep.y_km[ri, gi])
            if all(np.hypot(tx - px, ty - py) >= 14.0 for px, py in placed_centers):
                cx, cy, cr = tx, ty, float(sweep.range_km[gi])
                chosen = True
                break
        if not chosen:
            ri, gi = cand_coords[int(rng.integers(0, len(cand_coords)))]
            cx, cy, cr = float(sweep.x_km[ri, gi]), float(sweep.y_km[ri, gi]), float(sweep.range_km[gi])
        placed_centers.append((cx, cy))

        # Generate quasi-grid turbine array rotated at random angle
        n_rows = int(rng.integers(2, 5))
        n_cols = int(rng.integers(5, 11))
        spacing_km = float(rng.uniform(0.75, 1.35))
        theta = float(rng.uniform(0.0, np.pi))
        ct, st = np.cos(theta), np.sin(theta)

        farm_lin = np.zeros((n_rays, n_gates), dtype=np.float64)
        n_turb = 0
        for r_i in range(n_rows):
            for c_i in range(n_cols):
                if rng.random() < 0.18:
                    continue  # natural wind-farm gaps / terrain cutouts
                lx = (c_i - 0.5 * (n_cols - 1)) * spacing_km + rng.normal(0.0, 0.22)
                ly = (r_i - 0.5 * (n_rows - 1)) * spacing_km * 1.15 + rng.normal(0.0, 0.22)
                tx = cx + ct * lx - st * ly
                ty = cy + st * lx + ct * ly
                tr = float(np.hypot(tx, ty))
                if tr < 5.0 or tr > sweep.range_km[-2]:
                    continue
                taz = float((np.rad2deg(np.arctan2(tx, ty)) + 360.0) % 360.0)
                ray_c = int(round(taz / daz_deg)) % n_rays
                gate_c = int(round((tr - sweep.range_km[0]) / dr_km))
                if gate_c < 2 or gate_c >= n_gates - 6:
                    continue

                # Turbine peak power (36..61 dBZ) + sharp beam-width impulse + down-range multipath tail
                peak_dbz = float(rng.uniform(36.0, 61.0))
                peak_lin = 10.0 ** (peak_dbz / 10.0)
                tail_len = int(rng.integers(1, 5))
                tail_decay = float(rng.uniform(0.14, 0.38))

                for dt in range(tail_len + 1):
                    g = gate_c + dt
                    if g >= n_gates:
                        break
                    # Azimuthal beam spread (~1 deg -> +/- 1-2 rays)
                    for da in (-2, -1, 0, 1, 2):
                        r_idx = (ray_c + da) % n_rays
                        az_att = np.exp(-0.5 * (da / 0.80) ** 2)
                        rng_att = (tail_decay ** dt) * float(rng.uniform(0.45, 1.30))
                        farm_lin[r_idx, g] += peak_lin * az_att * rng_att
                n_turb += 1

        # Add low-level multipath clutter halo & spiky per-gate Rayleigh/blade scintillation
        halo = gaussian_filter(farm_lin, sigma=(0.75, 0.85), mode="wrap") * 0.14
        farm_lin = farm_lin + halo
        active = farm_lin > 10.0 ** (12.0 / 10.0)
        if not np.any(active):
            continue

        # Strong per-gate scintillation drives realistic SD(Z) ~ 9-12 dB and median Z ~ 31-35 dBZ
        scint_db = rng.normal(-2.0, 6.2, size=int(active.sum()))
        farm_lin[active] *= 10.0 ** (scint_db / 10.0)

        # Dual-pol & Doppler signatures calibrated to KDDC real wind farms
        n_act = int(active.sum())
        zdr_farm_bias = float(rng.uniform(-1.8, 0.8))
        zdr_vals = np.clip(rng.normal(zdr_farm_bias, float(rng.uniform(2.8, 3.9)), size=n_act), -7.5, 7.5)
        rho_farm_med = float(rng.uniform(0.68, 0.85))
        rho_vals = np.clip(rng.normal(rho_farm_med, 0.11, size=n_act), 0.25, 0.94)

        # Bimodal Doppler: ~65% near-zero tower mast, ~35% spinning-blade Doppler sidebands
        is_blade = rng.random(n_act) < 0.35
        vel_vals = np.where(
            is_blade,
            rng.choice([-1.0, 1.0], size=n_act) * rng.uniform(3.5, 13.5, size=n_act),
            rng.normal(0.0, 1.5, size=n_act),
        )
        # Partially coherent tower backscatter phase + blade-induced circular jitter (~30-42 deg SD)
        phi_farm_base = float(rng.uniform(0.0, 360.0))
        phi_sigma = float(rng.uniform(26.0, 44.0))
        phi_deg = (phi_farm_base + rng.normal(0.0, phi_sigma, size=n_act)) % 360.0
        # 10% phase-flash outliers from rapid blade rotation
        outlier_mask = rng.random(n_act) < 0.10
        phi_deg[outlier_mask] = rng.uniform(0.0, 360.0, size=int(outlier_mask.sum()))
        phi_vals = np.deg2rad(phi_deg)

        w = farm_lin[active]
        z_wf_lin[active] += w
        wf_weight_sum[active] += w
        zdr_wf_num[active] += w * zdr_vals
        rho_wf_num[active] += w * rho_vals
        vel_wf_num[active] += w * vel_vals
        phi_wf_sin[active] += w * np.sin(phi_vals)
        phi_wf_cos[active] += w * np.cos(phi_vals)

        farm_dbz = 10.0 * np.log10(np.maximum(farm_lin[active], 1e-6))
        clusters.append(
            WindFarmClusterInfo(
                center_x_km=round(cx, 2),
                center_y_km=round(cy, 2),
                center_range_km=round(cr, 2),
                n_turbines=n_turb,
                embedded_in_weather=bool(want_embedded and np.sum(weather_embed_cand) > 50),
                n_clutter_gates=int(np.sum(farm_dbz >= 15.0)),
                max_z_dbz=round(float(np.max(farm_dbz)), 1),
            )
        )

    # Combine weather + wind-farm linear power and compute exact CSR weights
    z_wx_lin = np.where((~z_clean_mask) & np.isfinite(z_clean), 10.0 ** (np.clip(z_clean, -30.0, 80.0) / 10.0), 0.0)
    z_tot_lin = z_wx_lin + z_wf_lin
    wf_present = z_wf_lin > 10.0 ** (15.0 / 10.0)
    csr_w = np.where(z_tot_lin > 0.0, z_wf_lin / np.maximum(z_tot_lin, 1e-12), 0.0)

    # Exact ground-truth clutter mask: turbine contributes >= 15 dBZ AND >= 25% of gate power (+1.25 dB)
    clutter_mask = wf_present & (csr_w >= 0.25)
    embedded_clutter_mask = clutter_mask & (~z_clean_mask) & (z_clean >= 15.0)

    # Blended dual-pol + Doppler fields on cluttered gates
    z_out = z_clean.copy()
    z_out_mask = z_clean_mask.copy()
    z_out[clutter_mask] = np.clip(10.0 * np.log10(np.maximum(z_tot_lin[clutter_mask], 1e-6)), -15.0, 75.0)
    z_out_mask[clutter_mask] = False

    safe_wf_w = np.maximum(wf_weight_sum, 1e-12)
    zdr_wf = zdr_wf_num / safe_wf_w
    rho_wf = rho_wf_num / safe_wf_w
    vel_wf = vel_wf_num / safe_wf_w
    phi_wf = (np.rad2deg(np.arctan2(phi_wf_sin, phi_wf_cos)) + 360.0) % 360.0

    def _blend(clean_arr: np.ndarray, clean_mask: np.ndarray, wf_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = clean_arr.copy()
        out_m = clean_mask.copy()
        has_wx = clutter_mask & (~clean_mask) & np.isfinite(clean_arr)
        only_wf = clutter_mask & (~has_wx)
        out[has_wx] = (1.0 - csr_w[has_wx]) * clean_arr[has_wx] + csr_w[has_wx] * wf_arr[has_wx]
        out[only_wf] = wf_arr[only_wf]
        out_m[clutter_mask] = False
        return out, out_m

    zdr_out, zdr_out_mask = _blend(zdr_clean, zdr_clean_mask, zdr_wf)
    vel_out, vel_out_mask = _blend(v_clean, v_clean_mask, vel_wf)

    # Incoherent weather + clutter interference further depresses rho_hv on mixed gates
    rho_out, rho_out_mask = _blend(rho_clean, rho_clean_mask, rho_wf)
    mixed_rho = clutter_mask & (~rho_clean_mask) & np.isfinite(rho_clean)
    rho_out[mixed_rho] = np.clip(
        rho_out[mixed_rho] - 0.14 * np.sqrt(csr_w[mixed_rho] * (1.0 - csr_w[mixed_rho])),
        0.25,
        1.02,
    )

    # Circular blend for Phi_DP
    phi_out = phi_clean.copy()
    phi_out_mask = phi_clean_mask.copy()
    has_phi_wx = clutter_mask & (~phi_clean_mask) & np.isfinite(phi_clean)
    only_phi_wf = clutter_mask & (~has_phi_wx)
    rad_wx = np.deg2rad(np.where(has_phi_wx, phi_clean, 0.0))
    rad_wf = np.deg2rad(phi_wf)
    s_mix = (1.0 - csr_w[has_phi_wx]) * np.sin(rad_wx[has_phi_wx]) + csr_w[has_phi_wx] * np.sin(rad_wf[has_phi_wx])
    c_mix = (1.0 - csr_w[has_phi_wx]) * np.cos(rad_wx[has_phi_wx]) + csr_w[has_phi_wx] * np.cos(rad_wf[has_phi_wx])
    phi_out[has_phi_wx] = (np.rad2deg(np.arctan2(s_mix, c_mix)) + 360.0) % 360.0
    phi_out[only_phi_wf] = phi_wf[only_phi_wf]
    phi_out_mask[clutter_mask] = False

    cluttered_sweep = DualPolSweep(
        site=sweep.site,
        timestamp=sweep.timestamp,
        elevation_deg=sweep.elevation_deg,
        azimuth_deg=sweep.azimuth_deg.copy(),
        range_km=sweep.range_km.copy(),
        x_km=sweep.x_km.copy(),
        y_km=sweep.y_km.copy(),
        reflectivity=np.ma.masked_array(z_out, mask=z_out_mask),
        velocity=np.ma.masked_array(vel_out, mask=vel_out_mask),
        zdr=np.ma.masked_array(zdr_out, mask=zdr_out_mask),
        rho_hv=np.ma.masked_array(rho_out, mask=rho_out_mask),
        phi_dp=np.ma.masked_array(phi_out, mask=phi_out_mask),
    )

    # Clean supervision mask:
    # Include all injected wind-farm gates (label=1), all meteorological gates including
    # high-Z hail/TDS cores (label=0), and clean empty background (label=0).
    # Exclude unannotated pre-existing non-meteorological clutter (Z < 42 & rho < 0.88)
    # so real unlabelled towers/insects/farms in training sweeps do not corrupt negative labels.
    preexisting_nonmet = (
        (~clutter_mask)
        & (~z_clean_mask)
        & (z_clean < 42.0)
        & ((~np.isfinite(rho_clean)) | (rho_clean < 0.88))
    )
    supervision_mask = ~preexisting_nonmet

    return SyntheticClutterSweep(
        clean_sweep=sweep,
        cluttered_sweep=cluttered_sweep,
        clutter_mask=clutter_mask,
        embedded_clutter_mask=embedded_clutter_mask,
        supervision_mask=supervision_mask,
        storm_tds_mask=storm_tds_mask & (~clutter_mask),
        clusters=clusters,
    )


@dataclass
class ClutterSweepSample:
    """Full-sweep clutter excision input tensor, exact masks, and clean Z target."""

    volume_id: str
    split: SplitName
    inputs: np.ndarray              # (10, n_rays, n_gates) float32 normalized
    clutter_mask: np.ndarray        # (n_rays, n_gates) bool exact target
    embedded_clutter_mask: np.ndarray
    supervision_mask: np.ndarray    # (n_rays, n_gates) bool
    storm_tds_mask: np.ndarray      # (n_rays, n_gates) bool hard-negative hail/TDS mask
    z_clean_dbz: np.ndarray         # (n_rays, n_gates) float32 (-20.0 where originally clear)
    z_clean_valid_mask: np.ndarray  # (n_rays, n_gates) bool
    clusters: list[WindFarmClusterInfo]


def build_clutter_features_from_sweep(sweep: DualPolSweep, cmd_threshold: float = 0.45) -> np.ndarray:
    """Extract the 10-channel normalized clutter input tensor from any DualPolSweep."""
    tex = extract_dualpol_textures(sweep)
    fuzzy_res = run_fuzzy_clutter_excision(
        sweep, config=FuzzyClutterConfig(score_threshold=cmd_threshold), textures=tex
    )

    z_mask = np.ma.getmaskarray(sweep.reflectivity)
    valid = ~z_mask
    z = np.ma.filled(sweep.reflectivity, np.nan).astype(np.float64)
    vel = np.ma.filled(sweep.velocity, np.nan).astype(np.float64)
    zdr = np.ma.filled(sweep.zdr, np.nan).astype(np.float64)
    rho = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)
    cmd = fuzzy_res.clutter_score

    ch_z = np.where(valid & np.isfinite(z), (np.clip(z, -25.0, 75.0) + 20.0) / 80.0, 0.0)
    ch_vel = np.where(valid & np.isfinite(vel), np.clip(vel, -40.0, 40.0) / 30.0, 0.0)
    ch_zdr = np.where(valid & np.isfinite(zdr), np.clip(zdr, -6.0, 8.0) / 6.0, 0.0)
    ch_rho = np.where(valid & np.isfinite(rho), np.clip(rho, 0.0, 1.05), 0.0)
    ch_sdz = np.where(valid & np.isfinite(tex.sd_z_db), np.clip(tex.sd_z_db, 0.0, 25.0) / 15.0, 0.0)
    ch_sdzdr = np.where(valid & np.isfinite(tex.sd_zdr_db), np.clip(tex.sd_zdr_db, 0.0, 10.0) / 5.0, 0.0)
    ch_sdphi = np.where(valid & np.isfinite(tex.sd_phi_deg), np.clip(tex.sd_phi_deg, 0.0, 120.0) / 60.0, 0.0)
    ch_sdv = np.where(valid & np.isfinite(tex.sd_vel_ms), np.clip(tex.sd_vel_ms, 0.0, 25.0) / 15.0, 0.0)
    ch_cmd = np.where(valid & np.isfinite(cmd), np.clip(cmd, 0.0, 1.0), 0.0)
    ch_valid = valid.astype(np.float32)

    feats = np.stack(
        [ch_z, ch_vel, ch_zdr, ch_rho, ch_sdz, ch_sdzdr, ch_sdphi, ch_sdv, ch_cmd, ch_valid], axis=0
    ).astype(np.float32)
    feats[:, ~valid] = 0.0
    return feats


def build_clutter_sweep_sample(
    sweep: DualPolSweep,
    volume_id: str,
    split: SplitName,
    n_farms: int = 5,
    embedded_fraction: float = 0.4,
    seed: int = 101,
) -> ClutterSweepSample:
    """Inject synthetic wind farms onto `sweep` and extract 10-channel clutter tensors."""
    synth = synthesize_wind_farm_clutter(
        sweep,
        n_farms=n_farms,
        embedded_fraction=embedded_fraction,
        seed=seed,
    )
    feats = build_clutter_features_from_sweep(synth.cluttered_sweep)
    z_clean_valid = ~np.ma.getmaskarray(sweep.reflectivity)
    z_clean_fill = np.ma.filled(sweep.reflectivity, -20.0).astype(np.float32)

    return ClutterSweepSample(
        volume_id=volume_id,
        split=split,
        inputs=feats,
        clutter_mask=synth.clutter_mask,
        embedded_clutter_mask=synth.embedded_clutter_mask,
        supervision_mask=synth.supervision_mask,
        storm_tds_mask=synth.storm_tds_mask,
        z_clean_dbz=z_clean_fill,
        z_clean_valid_mask=z_clean_valid,
        clusters=synth.clusters,
    )


# =============================================================================
# Polar Patch Extraction (Circular Azimuth Wrap) & PyTorch Datasets
# =============================================================================


def _slice_circular_az(arr: np.ndarray, az_start: int, az_len: int, rng_start: int, rng_len: int) -> np.ndarray:
    """Slice `(..., n_rays, n_gates)` with exact circular wrap along azimuth."""
    n_rays = arr.shape[-2]
    idx = (np.arange(az_start, az_start + az_len) % n_rays)
    return arr[..., idx, rng_start : rng_start + rng_len]


def extract_attenuation_patches(
    sample: AttenuationSweepSample,
    az_patch: int = 64,
    az_stride: int = 32,
    min_weather_frac: float = 0.03,
) -> list[dict[str, np.ndarray]]:
    """
    Extract full-range `(7, az_patch, 512)` polar sector patches with circular azimuth wrap.

    Keeping the full radial path `0..512` (2.1..130 km) inside every patch preserves
    cumulative attenuation physics PIA_H(r) = 2 * integral_0^r A_H(s) ds end-to-end.
    """
    n_rays, n_gates = sample.true_valid_mask.shape
    patches: list[dict[str, np.ndarray]] = []
    for az0 in range(0, n_rays, az_stride):
        true_v = _slice_circular_az(sample.true_valid_mask, az0, az_patch, 0, n_gates)
        ext_m = _slice_circular_az(sample.extinguished_mask, az0, az_patch, 0, n_gates)
        sev_m = _slice_circular_az(sample.severe_mask, az0, az_patch, 0, n_gates)
        if float(np.mean(true_v)) < min_weather_frac and int(np.sum(sev_m)) < 32:
            continue
        patches.append(
            {
                "inputs": _slice_circular_az(sample.inputs, az0, az_patch, 0, n_gates).astype(np.float16),
                "targets": _slice_circular_az(sample.targets, az0, az_patch, 0, n_gates).astype(np.float16),
                "true_valid_mask": true_v.astype(bool),
                "surviving_mask": _slice_circular_az(sample.surviving_mask, az0, az_patch, 0, n_gates).astype(bool),
                "extinguished_mask": ext_m.astype(bool),
                "severe_mask": sev_m.astype(bool),
                "zphi_prior_z_dbz": _slice_circular_az(sample.zphi_prior_z_dbz, az0, az_patch, 0, n_gates).astype(np.float16),
                "az_start": np.int16(az0),
            }
        )
    return patches


def extract_clutter_patches(
    sample: ClutterSweepSample,
    az_patch: int = 64,
    rng_patch: int = 256,
    az_stride: int = 32,
    rng_stride: int = 128,
    min_signal_frac: float = 0.02,
) -> list[dict[str, np.ndarray]]:
    """
    Extract `(10, az_patch, rng_patch)` polar patches for clutter excision & inpainting.

    Keeps patches containing injected wind-farm clutter, storm hail/TDS hard negatives,
    or substantial precipitation echoes.
    """
    n_rays, n_gates = sample.clutter_mask.shape
    rng_starts = list(range(0, max(1, n_gates - rng_patch + 1), rng_stride))
    if rng_starts[-1] + rng_patch < n_gates:
        rng_starts.append(n_gates - rng_patch)

    patches: list[dict[str, np.ndarray]] = []
    for az0 in range(0, n_rays, az_stride):
        for r0 in rng_starts:
            c_mask = _slice_circular_az(sample.clutter_mask, az0, az_patch, r0, rng_patch)
            tds_m = _slice_circular_az(sample.storm_tds_mask, az0, az_patch, r0, rng_patch)
            valid_in = _slice_circular_az(sample.inputs[-1], az0, az_patch, r0, rng_patch) > 0.5
            has_clutter = int(np.sum(c_mask)) >= 12
            has_tds = int(np.sum(tds_m)) >= 8
            if not (has_clutter or has_tds or float(np.mean(valid_in)) >= min_signal_frac):
                continue
            patches.append(
                {
                    "inputs": _slice_circular_az(sample.inputs, az0, az_patch, r0, rng_patch).astype(np.float16),
                    "clutter_mask": c_mask.astype(bool),
                    "embedded_clutter_mask": _slice_circular_az(sample.embedded_clutter_mask, az0, az_patch, r0, rng_patch).astype(bool),
                    "supervision_mask": _slice_circular_az(sample.supervision_mask, az0, az_patch, r0, rng_patch).astype(bool),
                    "storm_tds_mask": tds_m.astype(bool),
                    "z_clean_dbz": _slice_circular_az(sample.z_clean_dbz, az0, az_patch, r0, rng_patch).astype(np.float16),
                    "z_clean_valid_mask": _slice_circular_az(sample.z_clean_valid_mask, az0, az_patch, r0, rng_patch).astype(bool),
                    "az_start": np.int16(az0),
                    "rng_start": np.int16(r0),
                }
            )
    return patches


def save_patch_shard(patches: list[dict[str, np.ndarray]], volume_ids: list[str], out_path: Path, extra: dict | None = None) -> None:
    """Stack a list of patch dicts and save as a single compressed NPZ shard."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not patches:
        raise ValueError(f"Cannot save empty patch shard to {out_path}")
    stacked = {k: np.stack([p[k] for p in patches], axis=0) for k in patches[0].keys()}
    stacked["volume_ids"] = np.array(volume_ids)
    if extra:
        for k, v in extra.items():
            stacked[k] = v
    np.savez_compressed(out_path, **stacked)


class AttenuationPatchDataset(Dataset):
    """PyTorch Dataset for full-range `(7, 64, 512)` X-band attenuation recovery patches."""

    def __init__(self, shard_path: Path, augment_az_flip: bool = False) -> None:
        self.shard_path = Path(shard_path)
        self.augment_az_flip = augment_az_flip
        with np.load(self.shard_path, allow_pickle=False) as d:
            self.inputs = d["inputs"]                        # (N, 7, H, W) float16
            self.targets = d["targets"]                      # (N, 2, H, W) float16
            self.true_valid_mask = d["true_valid_mask"]      # (N, H, W) bool
            self.surviving_mask = d["surviving_mask"]        # (N, H, W) bool
            self.extinguished_mask = d["extinguished_mask"]  # (N, H, W) bool
            self.severe_mask = d["severe_mask"]              # (N, H, W) bool
            self.zphi_prior_z_dbz = d["zphi_prior_z_dbz"]    # (N, H, W) float16
            self.mds_curve_dbz = d["mds_curve_dbz"]          # (W,) float32
            self.volume_ids = [str(v) for v in d["volume_ids"]]

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = torch.from_numpy(self.inputs[idx].astype(np.float32))
        y = torch.from_numpy(self.targets[idx].astype(np.float32))
        tv = torch.from_numpy(self.true_valid_mask[idx].copy())
        sv = torch.from_numpy(self.surviving_mask[idx].copy())
        ex = torch.from_numpy(self.extinguished_mask[idx].copy())
        sev = torch.from_numpy(self.severe_mask[idx].copy())
        zp = torch.from_numpy(self.zphi_prior_z_dbz[idx].astype(np.float32))
        mds = torch.from_numpy(self.mds_curve_dbz.astype(np.float32))

        if self.augment_az_flip and bool(torch.rand(1).item() < 0.5):
            # Azimuth reflection is an exact physical symmetry (range axis is never flipped!)
            x = torch.flip(x, dims=[-2])
            y = torch.flip(y, dims=[-2])
            tv = torch.flip(tv, dims=[-2])
            sv = torch.flip(sv, dims=[-2])
            ex = torch.flip(ex, dims=[-2])
            sev = torch.flip(sev, dims=[-2])
            zp = torch.flip(zp, dims=[-2])

        return {
            "inputs": x,
            "targets": y,
            "true_valid_mask": tv,
            "surviving_mask": sv,
            "extinguished_mask": ex,
            "severe_mask": sev,
            "zphi_prior_z_dbz": zp,
            "mds_curve_dbz": mds,
        }


class ClutterPatchDataset(Dataset):
    """PyTorch Dataset for `(10, 64, 256)` wind-farm clutter excision & inpainting patches."""

    def __init__(self, shard_path: Path, augment_az_flip: bool = False) -> None:
        self.shard_path = Path(shard_path)
        self.augment_az_flip = augment_az_flip
        with np.load(self.shard_path, allow_pickle=False) as d:
            self.inputs = d["inputs"]                                # (N, 10, H, W) float16
            self.clutter_mask = d["clutter_mask"]                    # (N, H, W) bool
            self.embedded_clutter_mask = d["embedded_clutter_mask"]  # (N, H, W) bool
            self.supervision_mask = d["supervision_mask"]            # (N, H, W) bool
            self.storm_tds_mask = d["storm_tds_mask"]                # (N, H, W) bool
            self.z_clean_dbz = d["z_clean_dbz"]                      # (N, H, W) float16
            self.z_clean_valid_mask = d["z_clean_valid_mask"]        # (N, H, W) bool
            self.volume_ids = [str(v) for v in d["volume_ids"]]

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = torch.from_numpy(self.inputs[idx].astype(np.float32))
        cm = torch.from_numpy(self.clutter_mask[idx].copy())
        em = torch.from_numpy(self.embedded_clutter_mask[idx].copy())
        sm = torch.from_numpy(self.supervision_mask[idx].copy())
        tds = torch.from_numpy(self.storm_tds_mask[idx].copy())
        zc = torch.from_numpy(self.z_clean_dbz[idx].astype(np.float32))
        zv = torch.from_numpy(self.z_clean_valid_mask[idx].copy())

        if self.augment_az_flip and bool(torch.rand(1).item() < 0.5):
            x = torch.flip(x, dims=[-2])
            cm = torch.flip(cm, dims=[-2])
            em = torch.flip(em, dims=[-2])
            sm = torch.flip(sm, dims=[-2])
            tds = torch.flip(tds, dims=[-2])
            zc = torch.flip(zc, dims=[-2])
            zv = torch.flip(zv, dims=[-2])

        return {
            "inputs": x,
            "clutter_mask": cm,
            "embedded_clutter_mask": em,
            "supervision_mask": sm,
            "storm_tds_mask": tds,
            "z_clean_dbz": zc,
            "z_clean_valid_mask": zv,
        }


# =============================================================================
# End-to-End Multi-Volume Dataset Builder
# =============================================================================


def build_all_datasets(
    raw_dir: Path,
    processed_dir: Path,
    catalog: tuple[VolumeSpec, ...] = DATASET_CATALOG,
    n_train_realizations: int = 3,
    att_az_patch: int = 64,
    clutter_az_patch: int = 64,
    clutter_rng_patch: int = 256,
    base_seed: int = 42,
) -> dict:
    """
    Fetch/load all catalog NEXRAD volumes, standardize onto the canonical `(720, 512)`
    polar grid, synthesize paired Attenuation + Clutter ground truth, and export
    PyTorch-ready NPZ patch shards plus a full manifest JSON.
    """
    verify_catalog_disjointness(catalog)
    sweeps_dir = processed_dir / "sweeps"
    patches_dir = processed_dir / "patches"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    patches_dir.mkdir(parents=True, exist_ok=True)

    raw_paths = fetch_catalog_volumes(raw_dir, catalog=catalog)

    manifest: dict = {
        "canonical_grid": {
            "n_rays": CANONICAL_N_RAYS,
            "n_gates": CANONICAL_N_GATES,
            "r0_km": CANONICAL_R0_KM,
            "dr_km": CANONICAL_DR_KM,
            "max_range_km": round(CANONICAL_R0_KM + CANONICAL_DR_KM * (CANONICAL_N_GATES - 1), 3),
        },
        "channels": {
            "attenuation_inputs": list(ATTENUATION_INPUT_CHANNELS),
            "attenuation_targets": list(ATTENUATION_TARGET_CHANNELS),
            "clutter_inputs": list(CLUTTER_INPUT_CHANNELS),
        },
        "splits": {"train": [], "val": [], "test": []},
        "volumes": {},
        "shards": {},
    }

    att_shards: dict[str, tuple[list[dict[str, np.ndarray]], list[str]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    clutter_shards: dict[str, tuple[list[dict[str, np.ndarray]], list[str]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    mds_ref: np.ndarray | None = None

    for vol_idx, spec in enumerate(catalog):
        sweep_npz = sweeps_dir / spec.split / f"{spec.volume_id}.npz"
        if sweep_npz.exists():
            sweep = load_standardized_sweep(sweep_npz)
        else:
            raw_sw = load_nexrad_sweep(raw_paths[spec.volume_id], target_elev_deg=0.5)
            sweep = standardize_sweep_polar(raw_sw)
            save_standardized_sweep(sweep, sweep_npz)

        manifest["splits"][spec.split].append(spec.volume_id)

        # Multiple randomized realizations for train; 1 canonical deterministic realization for val/test
        n_real = n_train_realizations if spec.split == "train" else 1
        att_stride = 32 if spec.split == "train" else 64
        clut_az_stride = 32 if spec.split == "train" else 64
        clut_rng_stride = 128 if spec.split == "train" else 256

        vol_att_patches = 0
        vol_clut_patches = 0
        vol_zphi_scores: dict | None = None
        vol_clut_gates = 0
        vol_tds_gates = 0

        for r_idx in range(n_real):
            att_seed = base_seed + vol_idx * 100 + r_idx
            if spec.split == "train" and r_idx > 0:
                sim_cfg = sample_randomized_attenuation_config(att_seed)
            else:
                # Canonical Day 2 physics parameters (exact match on KFWS=42, KDDC=43)
                canon_seed = 42 if spec.volume_id == "kfws_bowecho_2024" else (
                    43 if spec.volume_id == "kddc_supercell_2016" else att_seed
                )
                sim_cfg = AttenuationSimConfig(seed=canon_seed)

            att_sample = build_attenuation_sweep_sample(
                sweep, volume_id=spec.volume_id, split=spec.split, sim_cfg=sim_cfg
            )
            if mds_ref is None:
                mds_ref = att_sample.mds_curve_dbz

            if r_idx == 0:
                vol_zphi_scores = score_attenuation_predictions(
                    att_sample.zphi_prior_z_dbz,
                    att_sample.zphi_prior_pia_db,
                    att_sample,
                    sweep.range_km,
                    lim_km=spec.eval_lim_km,
                )

            p_att = extract_attenuation_patches(att_sample, az_patch=att_az_patch, az_stride=att_stride)
            att_shards[spec.split][0].extend(p_att)
            att_shards[spec.split][1].extend([spec.volume_id] * len(p_att))
            vol_att_patches += len(p_att)

            clut_seed = 1000 + vol_idx * 100 + r_idx
            n_farms = 6 if spec.split == "train" else 5
            clut_sample = build_clutter_sweep_sample(
                sweep,
                volume_id=spec.volume_id,
                split=spec.split,
                n_farms=n_farms,
                embedded_fraction=0.4,
                seed=clut_seed,
            )
            if r_idx == 0:
                vol_clut_gates = int(np.sum(clut_sample.clutter_mask))
                vol_tds_gates = int(np.sum(clut_sample.storm_tds_mask))

            p_clut = extract_clutter_patches(
                clut_sample,
                az_patch=clutter_az_patch,
                rng_patch=clutter_rng_patch,
                az_stride=clut_az_stride,
                rng_stride=clut_rng_stride,
            )
            clutter_shards[spec.split][0].extend(p_clut)
            clutter_shards[spec.split][1].extend([spec.volume_id] * len(p_clut))
            vol_clut_patches += len(p_clut)

        z_valid_cnt = int(np.sum(~np.ma.getmaskarray(sweep.reflectivity)))
        z_sev_cnt = int(np.sum((~np.ma.getmaskarray(sweep.reflectivity)) & (np.ma.filled(sweep.reflectivity, -999.0) >= 40.0)))
        manifest["volumes"][spec.volume_id] = {
            **asdict(spec),
            "timestamp": sweep.timestamp,
            "elevation_deg": round(sweep.elevation_deg, 2),
            "valid_echo_gates": z_valid_cnt,
            "severe_z40_gates": z_sev_cnt,
            "storm_tds_hard_negative_gates": vol_tds_gates,
            "synth_windfarm_clutter_gates_r0": vol_clut_gates,
            "n_realizations": n_real,
            "attenuation_patches": vol_att_patches,
            "clutter_patches": vol_clut_patches,
            "zphi_baseline_r0": vol_zphi_scores,
        }

    assert mds_ref is not None
    for split_name in ("train", "val", "test"):
        att_p, att_ids = att_shards[split_name]
        att_path = patches_dir / f"attenuation_{split_name}.npz"
        save_patch_shard(att_p, att_ids, att_path, extra={"mds_curve_dbz": mds_ref})

        clut_p, clut_ids = clutter_shards[split_name]
        clut_path = patches_dir / f"clutter_{split_name}.npz"
        save_patch_shard(clut_p, clut_ids, clut_path)

        manifest["shards"][split_name] = {
            "attenuation": {
                "path": str(att_path.relative_to(processed_dir.parent.parent)),
                "n_patches": len(att_p),
                "patch_shape": [len(ATTENUATION_INPUT_CHANNELS), att_az_patch, CANONICAL_N_GATES],
                "size_mb": round(att_path.stat().st_size / 1e6, 2),
            },
            "clutter": {
                "path": str(clut_path.relative_to(processed_dir.parent.parent)),
                "n_patches": len(clut_p),
                "patch_shape": [len(CLUTTER_INPUT_CHANNELS), clutter_az_patch, clutter_rng_patch],
                "size_mb": round(clut_path.stat().st_size / 1e6, 2),
            },
        }

    manifest_path = processed_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
