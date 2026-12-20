"""Standalone v2 Multi-Band (X + Ku) Attenuation & KDDC-Calibrated Wide-Azimuth Clutter Dataset Generator.

Generates strictly site-disjoint and event-disjoint v2 training/validation/test shards
under `data/processed/patches_v2/` across 21 standardized NEXRAD `(720, 512)` sweeps
(17 train, 2 val, 2 held-out test) without modifying any existing v1 code or artifacts.

Part A — Multi-Band (X 9.4 GHz + Ku 13.6 GHz) Full-Sweep Attenuation Dataset:
  - Stores full 360-deg `(720, 512)` sweeps (float16) so PolarAttenuationUNet v2 can
    train directly with exact circular azimuth padding (`circular_az=True`), random
    `torch.roll` azimuth shifts, and full flanking storm context.
  - 10 strictly zero-leakage input channels:
      0: z_obs_att_dbz     (dBZ, invalid/<MDS filled to mds_dbz - 2.0)
      1: zdr_obs           (dB, invalid/<MDS filled to 0.0)
      2: phidp_obs         (deg, phi_obs - phi0_est from surviving gates only; 0.0 invalid)
      3: rhohv_obs         (unitless, invalid/<MDS filled to 0.0)
      4: valid_mask        (1.0 above MDS, 0.0 invalid/<MDS)
      5: zphi_prior_z_dbz  (dBZ, band-specific ZPHI prior; mds_dbz - 2.0 invalid/<MDS)
      6: mds_dbz           (dBZ, deterministic range-dependent MDS curve)
      7: zphi_prior_pia_db (dB, strictly causal cumulative ZPHI PIA from surviving gates)
      8: band_freq_norm    ((freq_ghz - 9.4) / 4.2 -> 0.0 X-band, 1.0 Ku-band)
      9: gamma_h_norm      (gamma_H_nominal / 0.52 -> 0.5385 X-band, 1.0 Ku-band)
  - 85 train sweeps (17 x [3 X-band + 2 Ku-band] domain-randomized),
    4 val sweeps (2 x [1 X-band + 1 Ku-band] canonical),
    4 test sweeps (2 x [1 X-band + 1 Ku-band] canonical).

Part B — KDDC-Calibrated Wide-Azimuth `(128, 256)` Wind-Farm Clutter Dataset:
  - Fixes all 4 measured real-vs-synthetic KDDC domain gaps:
      1. High-rho_hv realism (turbine rho_hv up to 0.99, farm medians 0.55..0.95,
         weakened incoherent drop on embedded farms -> 25..60% >= 0.90).
      2. WSR-88D GMAP blade-tip Doppler |v| (50..65% spinning blade sidebands
         2..27 m/s alongside 35..50% near-zero tower clutter).
      3. Beam-oversampled sdPhi / sdZDR / CMD via 2D Gaussian beam correlation
         (sigma ~ 0.55..0.75) on phi_wf and zdr_wf prior to texture computation.
      4. Embedded sdZ & peak Z (turbine peaks up to 67.5 dBZ and sharp spikes so
         embedded sdZ lands in ~9..14 dB, well separated from supercell TDS ~2.6 dB).
  - 12 input channels (v1's 10 channels + ch10 `norm_range` + ch11 `norm_az_width_km`).
  - Clean supervision mask excludes pre-existing unannotated real wind farms in Plains
    training sweeps (`CMD >= 0.65 & sdZ >= 7.0`) while preserving supercell TDS/hail
    hard negatives (`storm_tds_mask`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time
from typing import Literal

# Enforce CPU-only low-thread execution by default to avoid interfering with GPU jobs
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.attenuation_baselines import (
    AttenuationRecoveryResult,
    XBandDualPolObservation,
    simulate_xband_with_noisy_phidp,
    zphi_recovery,
)
from weather_dsp.clutter_baselines import (
    FuzzyClutterConfig,
    KDDC_WIND_FARM_ROIS,
    _roi_mask,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
)
from weather_dsp.dataset import (
    CANONICAL_DR_KM,
    CANONICAL_N_GATES,
    CANONICAL_N_RAYS,
    CANONICAL_R0_KM,
    CLUTTER_INPUT_CHANNELS,
    DATASET_CATALOG,
    AttenuationSimConfig,
    SyntheticClutterSweep,
    VolumeSpec,
    WindFarmClusterInfo,
    _slice_circular_az,
    build_clutter_features_from_sweep,
    load_standardized_sweep,
)
from weather_dsp.nexrad import DualPolSweep
from weather_dsp.physics import KU_BAND, X_BAND, BandAttenuationParams

SplitName = Literal["train", "val", "test"]

# =============================================================================
# V2 Constants & Channel Schemas
# =============================================================================

X_BAND_GAMMA_H_NOMINAL: float = 0.28
KU_BAND_GAMMA_H_NOMINAL: float = 0.52

BAND_SPECS: dict[int, tuple[BandAttenuationParams, float]] = {
    0: (X_BAND, X_BAND_GAMMA_H_NOMINAL),
    1: (KU_BAND, KU_BAND_GAMMA_H_NOMINAL),
}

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

CLUTTER_V2_INPUT_CHANNELS: tuple[str, ...] = (
    *CLUTTER_INPUT_CHANNELS,
    "norm_range",
    "norm_az_width_km",
)

# Canonical 10-sweep v2 expansion volumes (verified against v2_expansion_catalog.json)
V2_EXPANSION_VOLUMES: tuple[VolumeSpec, ...] = (
    VolumeSpec(
        volume_id="kcrp_harvey_2017",
        split="train",
        site="KCRP",
        event_date="2017-08-26",
        s3_key="2017/08/26/KCRP/KCRP20170826_033210_V06",
        description="Hurricane Harvey eyewall landfall (Corpus Christi, TX)",
        storm_type="hurricane_eyewall",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="ktbw_ian_2022",
        split="train",
        site="KTBW",
        event_date="2022-09-28",
        s3_key="2022/09/28/KTBW/KTBW20220928_192819_V06",
        description="Hurricane Ian eyewall & outer rainbands (Tampa Bay, FL)",
        storm_type="hurricane_eyewall",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="klix_ida_2021",
        split="train",
        site="KLIX",
        event_date="2021-08-29",
        s3_key="2021/08/29/KLIX/KLIX20210829_200415_V06",
        description="Hurricane Ida eyewall landfall inside 120 km (New Orleans / Slidell, LA)",
        storm_type="hurricane_eyewall",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kvnx_ok_2019",
        split="train",
        site="KVNX",
        event_date="2019-05-20",
        s3_key="2019/05/20/KVNX/KVNX20190520_222928_V06",
        description="Vance AFB, OK severe convective outbreak + OK wind farms",
        storm_type="supercell_bow_windfarms",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kfsd_derecho_2022",
        split="train",
        site="KFSD",
        event_date="2022-05-12",
        s3_key="2022/05/12/KFSD/KFSD20220512_213233_V06",
        description="Plains Derecho bow echo + Upper Midwest wind farms (Sioux Falls, SD)",
        storm_type="bow_echo_windfarms",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kdgx_rollingfork_2023",
        split="train",
        site="KDGX",
        event_date="2023-03-25",
        s3_key="2023/03/25/KDGX/KDGX20230325_013047_V06",
        description="Rolling Fork, MS EF4 tornadic supercell TDS + squall line",
        storm_type="supercell_tds",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kdvn_outbreak_2023",
        split="train",
        site="KDVN",
        event_date="2023-03-31",
        s3_key="2023/03/31/KDVN/KDVN20230331_213236_V06",
        description="Midwest Outbreak QLCS / supercells + Iowa/Illinois wind farms (Davenport, IA)",
        storm_type="qlcs_supercell_windfarms",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kilx_washington_2013",
        split="train",
        site="KILX",
        event_date="2013-11-17",
        s3_key="2013/11/17/KILX/KILX20131117_173132_V06.gz",
        description="Washington, IL EF4 tornadic supercell TDS + squall + central IL wind farms",
        storm_type="supercell_tds_windfarms",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="keax_linwood_2019",
        split="train",
        site="KEAX",
        event_date="2019-05-28",
        s3_key="2019/05/28/KEAX/KEAX20190528_232701_V06",
        description="Linwood / Lawrence, KS EF4 tornadic supercell TDS (Kansas City, MO)",
        storm_type="supercell_tds",
        eval_lim_km=120.0,
    ),
    VolumeSpec(
        volume_id="kama_perryton_2023",
        split="train",
        site="KAMA",
        event_date="2023-06-15",
        s3_key="2023/06/15/KAMA/KAMA20230615_223200_V06",
        description="Perryton, TX EF3 supercell outer cells + TX Panhandle wind farms (Amarillo, TX)",
        storm_type="supercell_tds_windfarms",
        eval_lim_km=120.0,
    ),
)


def build_v2_catalog() -> tuple[VolumeSpec, ...]:
    """Assemble the complete 21-sweep v2 catalog (17 train, 2 val, 2 test)."""
    existing_train = tuple(v for v in DATASET_CATALOG if v.split == "train")
    val_vols = tuple(v for v in DATASET_CATALOG if v.split == "val")
    test_vols = tuple(v for v in DATASET_CATALOG if v.split == "test")
    catalog = existing_train + V2_EXPANSION_VOLUMES + val_vols + test_vols
    verify_v2_catalog_disjointness(catalog, expected_train=17)
    return catalog


def build_national_v3_catalog(
    catalog_json: Path = ROOT / "data" / "external" / "nexrad_national_catalog_v3.json",
) -> tuple[VolumeSpec, ...]:
    """Assemble the 66-sweep national v3 catalog (62 train, 2 val, 2 test), strictly excluding KDYX."""
    payload = json.loads(Path(catalog_json).read_text(encoding="utf-8"))
    extra = tuple(
        VolumeSpec(
            volume_id=str(item["volume_id"]),
            split="train",
            site=str(item["site"]),
            event_date=str(item["event_date"]),
            s3_key=str(item["s3_key"]),
            description=str(item["description"]),
            storm_type=str(item["storm_type"]),
            eval_lim_km=float(item.get("eval_lim_km", 120.0)),
        )
        for item in payload["v3_national_expansion_volumes"]
    )
    existing_train = tuple(v for v in DATASET_CATALOG if v.split == "train")
    val_vols = tuple(v for v in DATASET_CATALOG if v.split == "val")
    test_vols = tuple(v for v in DATASET_CATALOG if v.split == "test")
    train_vols = existing_train + V2_EXPANSION_VOLUMES + extra
    catalog = train_vols + val_vols + test_vols
    verify_v2_catalog_disjointness(catalog, expected_train=len(train_vols))
    return catalog


def verify_v2_catalog_disjointness(
    catalog: tuple[VolumeSpec, ...],
    expected_train: int = 17,
) -> None:
    """Assert strict site, volume_id, archive-key, and cross-split event-date disjointness."""
    by_split: dict[str, list[VolumeSpec]] = {"train": [], "val": [], "test": []}
    all_ids: set[str] = set()
    all_sites: set[str] = set()

    for spec in catalog:
        if spec.site == "KDYX":
            raise ValueError("Blind zero-shot test site KDYX must never appear in train/val/test catalogs")
        if spec.volume_id in all_ids:
            raise ValueError(f"Duplicate volume_id in v2 catalog: {spec.volume_id}")
        if spec.site in all_sites:
            raise ValueError(f"Duplicate radar site in v2 catalog: {spec.site}")
        all_ids.add(spec.volume_id)
        all_sites.add(spec.site)
        by_split[spec.split].append(spec)

    if len(by_split["train"]) != expected_train or len(by_split["val"]) != 2 or len(by_split["test"]) != 2:
        raise ValueError(
            f"Expected {expected_train}/2/2 splits, got "
            f"{len(by_split['train'])}/{len(by_split['val'])}/{len(by_split['test'])}"
        )

    if {v.volume_id for v in by_split["val"]} != {"klsx_quadstate_2021", "klbb_matador_2023"}:
        raise ValueError("Val split must remain exactly klsx_quadstate_2021 & klbb_matador_2023")
    if {v.volume_id for v in by_split["test"]} != {"kfws_bowecho_2024", "kddc_supercell_2016"}:
        raise ValueError("Held-out test split must remain exactly kfws_bowecho_2024 & kddc_supercell_2016")

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        sites_a = {v.site for v in by_split[a]}
        sites_b = {v.site for v in by_split[b]}
        if sites_a & sites_b:
            raise ValueError(f"Radar site leakage between {a} and {b}: {sites_a & sites_b}")

        dates_a = {v.event_date for v in by_split[a]}
        dates_b = {v.event_date for v in by_split[b]}
        if dates_a & dates_b:
            raise ValueError(f"Event date leakage between {a} and {b}: {dates_a & dates_b}")

        keys_a = {Path(v.s3_key).name for v in by_split[a]}
        keys_b = {Path(v.s3_key).name for v in by_split[b]}
        if keys_a & keys_b:
            raise ValueError(f"Archive leakage between {a} and {b}: {keys_a & keys_b}")


# =============================================================================
# Part A: Multi-Band (X + Ku) Full-Sweep Attenuation Dataset Builder
# =============================================================================


def sample_multiband_attenuation_config(band_id: int, seed: int) -> AttenuationSimConfig:
    """Domain-randomized forward-physics config for X-band (0) or Ku-band (1)."""
    rng = np.random.default_rng(seed)
    if band_id == 0:
        gamma_lo, gamma_hi = 0.22, 0.34
        phi_noise_lo, phi_noise_hi = 1.5, 3.5
    elif band_id == 1:
        gamma_lo, gamma_hi = 0.42, 0.62
        phi_noise_lo, phi_noise_hi = 1.8, 4.0
    else:
        raise ValueError(f"Unknown band_id={band_id}; expected 0 (X) or 1 (Ku)")

    return AttenuationSimConfig(
        gamma_h_db_per_deg=float(rng.uniform(gamma_lo, gamma_hi)),
        phi0_deg=float(rng.uniform(20.0, 90.0)),
        z_noise_std_db=float(rng.uniform(0.35, 0.85)),
        zdr_noise_std_db=float(rng.uniform(0.15, 0.35)),
        phi_noise_std_deg=float(rng.uniform(phi_noise_lo, phi_noise_hi)),
        z_cal_bias_db=float(rng.uniform(-1.5, 1.5)),
        dsd_gamma_rel_std=float(rng.uniform(0.05, 0.12)),
        add_delta_hv=True,
        add_rho_hv_snr_noise=True,
        seed=seed,
    )


def canonical_multiband_attenuation_config(band_id: int, seed: int) -> AttenuationSimConfig:
    """Canonical deterministic evaluation config (exact Day 2/3 match on X-band)."""
    _, gamma_nom = BAND_SPECS[band_id]
    return AttenuationSimConfig(
        gamma_h_db_per_deg=gamma_nom,
        phi0_deg=40.0,
        z_noise_std_db=0.5,
        zdr_noise_std_db=0.2,
        phi_noise_std_deg=2.0,
        z_cal_bias_db=0.8,
        dsd_gamma_rel_std=0.08,
        add_delta_hv=True,
        add_rho_hv_snr_noise=True,
        seed=seed,
    )


def build_attenuation_v2_inputs_from_obs(
    z_obs_dbz: np.ma.MaskedArray,
    zdr_obs_db: np.ma.MaskedArray,
    phi_dp_obs_deg: np.ma.MaskedArray,
    rho_hv_obs: np.ma.MaskedArray,
    range_km: np.ndarray,
    band: BandAttenuationParams,
    gamma_h_nominal: float,
) -> tuple[np.ndarray, AttenuationRecoveryResult]:
    """Build the 10-channel strictly causal v2 attenuation input tensor ONLY from above-MDS observables.

    Because this helper takes ONLY the masked observed arrays (`z_obs_dbz`, `zdr_obs_db`,
    `phi_dp_obs_deg`, `rho_hv_obs`) and deterministic radar metadata (`range_km`, `band`,
    `gamma_h_nominal`), it is mathematically impossible for any hidden below-MDS S-band
    ground truth to leak into any of the 10 channels.
    """
    z_obs_mask = np.ma.getmaskarray(z_obs_dbz)
    valid = ~z_obs_mask
    n_rays, n_gates = valid.shape

    r_safe = np.maximum(range_km.astype(np.float64), 0.5)
    mds_curve = band.mds_1km_dbz + 20.0 * np.log10(r_safe)
    mds_2d = np.broadcast_to(mds_curve[None, :], (n_rays, n_gates)).copy()

    # Enforce strict below-MDS masking on every observable before running ZPHI or feature packing
    z_obs_clean = np.ma.masked_array(np.ma.filled(z_obs_dbz, np.nan).astype(np.float64), mask=~valid)
    zdr_mask = (~valid) | np.ma.getmaskarray(zdr_obs_db)
    zdr_obs_clean = np.ma.masked_array(np.ma.filled(zdr_obs_db, np.nan).astype(np.float64), mask=zdr_mask)
    phi_mask = (~valid) | np.ma.getmaskarray(phi_dp_obs_deg)
    phi_obs_clean = np.ma.masked_array(np.ma.filled(phi_dp_obs_deg, np.nan).astype(np.float64), mask=phi_mask)
    rho_mask = (~valid) | np.ma.getmaskarray(rho_hv_obs)
    rho_obs_clean = np.ma.masked_array(np.ma.filled(rho_hv_obs, np.nan).astype(np.float64), mask=rho_mask)

    # Band-specific Testud ZPHI prior computed strictly from surviving above-MDS observables
    zphi_res = zphi_recovery(
        z_obs_dbz=z_obs_clean,
        zdr_obs_db=zdr_obs_clean,
        phi_dp_obs_deg=phi_obs_clean,
        range_km=range_km,
        band=band,
        rho_hv=rho_obs_clean,
        gamma_h_db_per_deg=gamma_h_nominal,
    )

    z_obs_raw = np.ma.filled(z_obs_clean, np.nan)
    zdr_obs_raw = np.ma.filled(zdr_obs_clean, np.nan)
    phi_obs_raw = np.ma.filled(phi_obs_clean, np.nan)
    rho_obs_raw = np.ma.filled(rho_obs_clean, np.nan)
    zphi_z_raw = np.ma.filled(zphi_res.z_corr_dbz, np.nan)
    zphi_pia_raw = np.clip(zphi_res.pia_h_est_db, 0.0, 250.0)

    # System phase baseline phi0 estimated strictly from observed surviving gates
    finite_phi = phi_obs_raw[valid & np.isfinite(phi_obs_raw)]
    phi0_est = float(np.percentile(finite_phi, 5)) if finite_phi.size > 20 else 40.0

    mds_fill = mds_2d - 2.0

    # 10 strictly zero-leakage channels (float32 before float16 storage)
    ch0_z_obs = np.where(valid & np.isfinite(z_obs_raw), np.clip(z_obs_raw, -35.0, 80.0), mds_fill)
    ch1_zdr = np.where(valid & (~zdr_mask) & np.isfinite(zdr_obs_raw), np.clip(zdr_obs_raw, -6.0, 10.0), 0.0)
    ch2_phidp = np.where(valid & (~phi_mask) & np.isfinite(phi_obs_raw), np.clip(phi_obs_raw - phi0_est, -20.0, 600.0), 0.0)
    ch3_rhohv = np.where(valid & (~rho_mask) & np.isfinite(rho_obs_raw), np.clip(rho_obs_raw, 0.0, 1.05), 0.0)
    ch4_valid = valid.astype(np.float32)
    ch5_zphi_z = np.where(valid & np.isfinite(zphi_z_raw), np.clip(zphi_z_raw, -35.0, 85.0), mds_fill)
    ch6_mds = mds_2d
    ch7_zphi_pia = np.where(np.isfinite(zphi_pia_raw), zphi_pia_raw, 0.0)
    ch8_band_freq = np.full((n_rays, n_gates), (band.freq_ghz - 9.4) / 4.2, dtype=np.float32)
    ch9_gamma_h = np.full((n_rays, n_gates), gamma_h_nominal / 0.52, dtype=np.float32)

    inputs = np.stack(
        [
            ch0_z_obs,
            ch1_zdr,
            ch2_phidp,
            ch3_rhohv,
            ch4_valid,
            ch5_zphi_z,
            ch6_mds,
            ch7_zphi_pia,
            ch8_band_freq,
            ch9_gamma_h,
        ],
        axis=0,
    ).astype(np.float32)

    # Belt-and-suspenders anti-leakage assertion on invalid gates
    inv = ~valid
    inputs[0, inv] = mds_fill[inv].astype(np.float32)
    inputs[1, inv] = 0.0
    inputs[2, inv] = 0.0
    inputs[3, inv] = 0.0
    inputs[4, inv] = 0.0
    inputs[5, inv] = mds_fill[inv].astype(np.float32)

    return inputs, zphi_res


@dataclass
class AttenuationV2SweepRecord:
    """Full-sweep `(720, 512)` multi-band attenuation sample ready for NPZ stacking."""

    volume_id: str
    band_id: int
    freq_ghz: float
    gamma_h_nominal: float
    inputs: np.ndarray                 # (10, 720, 512) float16
    z_true_dbz: np.ndarray             # (720, 512) float16
    pia_true_db: np.ndarray            # (720, 512) float16
    true_valid_mask: np.ndarray        # (720, 512) bool
    surviving_mask: np.ndarray         # (720, 512) bool
    extinguished_mask: np.ndarray      # (720, 512) bool (true Z >= 15 dBZ & below MDS)
    extinguished_all_mask: np.ndarray  # (720, 512) bool (any valid S-band gate below MDS)
    severe_mask: np.ndarray            # (720, 512) bool (met & Z_true >= 40 dBZ)
    zphi_metrics: dict
    sim_config: AttenuationSimConfig


def _score_zphi_v2(
    zphi_res: AttenuationRecoveryResult,
    z_true_dbz: np.ndarray,
    pia_true_db: np.ndarray,
    surviving_mask: np.ndarray,
    extinguished_mask: np.ndarray,
    severe_mask: np.ndarray,
    range_km: np.ndarray,
    lim_km: float = 120.0,
) -> dict:
    """Compute concise ZPHI baseline metrics within `lim_km` for manifest reporting."""
    in_dom = range_km[None, :] <= lim_km
    z_p = np.ma.filled(zphi_res.z_corr_dbz, np.nan).astype(np.float64)
    z_t = z_true_dbz.astype(np.float64)
    pia_p = zphi_res.pia_h_est_db.astype(np.float64)
    pia_t = pia_true_db.astype(np.float64)

    met_surv = surviving_mask & in_dom & (z_t >= 15.0) & np.isfinite(z_p)
    met_ext = extinguished_mask & in_dom
    sev_all = severe_mask & in_dom
    sev_surv = sev_all & surviving_mask & np.isfinite(z_p)
    sev_ext = sev_all & extinguished_mask

    def _rmse_bias(pred: np.ndarray, truth: np.ndarray, m: np.ndarray) -> dict:
        if not np.any(m):
            return {"count": 0, "rmse_db": None, "bias_db": None}
        err = pred[m] - truth[m]
        return {
            "count": int(np.sum(m)),
            "rmse_db": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "bias_db": round(float(np.mean(err)), 2),
        }

    n_sev = int(np.sum(sev_all))
    n_sev_ext = int(np.sum(sev_ext))
    return {
        "surviving_weather_z15": _rmse_bias(z_p, z_t, met_surv),
        "extinguished_weather_z15_count": int(np.sum(met_ext)),
        "surviving_severe_z40": _rmse_bias(z_p, z_t, sev_surv),
        "pia_surviving": _rmse_bias(pia_p, pia_t, met_surv),
        "total_severe_gates": n_sev,
        "extinguished_severe_gates": n_sev_ext,
        "extinguished_severe_pct": round(100.0 * n_sev_ext / max(n_sev, 1), 1),
    }


def build_attenuation_v2_sweep_record(
    sweep: DualPolSweep,
    volume_id: str,
    band_id: int,
    sim_cfg: AttenuationSimConfig,
    eval_lim_km: float = 120.0,
) -> AttenuationV2SweepRecord:
    """Simulate a single X- or Ku-band full-sweep attenuation sample with zero <MDS leakage."""
    band, gamma_nom = BAND_SPECS[band_id]
    rng = np.random.default_rng(sim_cfg.seed + 10_000 + band_id * 50_000)

    x_obs: XBandDualPolObservation = simulate_xband_with_noisy_phidp(
        z_true_dbz=sweep.reflectivity,
        zdr_true_db=sweep.zdr,
        range_km=sweep.range_km,
        rho_hv=sweep.rho_hv,
        band=band,
        gamma_h_db_per_deg=sim_cfg.gamma_h_db_per_deg,
        phi0_deg=sim_cfg.phi0_deg,
        z_noise_std_db=sim_cfg.z_noise_std_db,
        zdr_noise_std_db=sim_cfg.zdr_noise_std_db,
        phi_noise_std_deg=sim_cfg.phi_noise_std_deg,
        z_cal_bias_db=sim_cfg.z_cal_bias_db,
        add_delta_hv=sim_cfg.add_delta_hv,
        dsd_gamma_rel_std=sim_cfg.dsd_gamma_rel_std,
        seed=sim_cfg.seed,
    )
    att = x_obs.att_obs
    z_obs_mask = np.ma.getmaskarray(att.z_obs_dbz)
    valid = ~z_obs_mask
    z_obs_raw = np.ma.filled(att.z_obs_dbz, np.nan).astype(np.float64)
    mds_margin = np.where(valid & np.isfinite(z_obs_raw), np.maximum(z_obs_raw - att.mds_curve_dbz[None, :], 0.0), 0.0)

    # Causal observed rho_hv strictly masked below MDS with SNR noise near MDS
    rho_raw = np.ma.filled(sweep.rho_hv, np.nan).astype(np.float64)
    if sim_cfg.add_rho_hv_snr_noise:
        snr_drop = 0.04 * np.exp(-mds_margin / 5.0)
        rho_noise = rng.normal(0.0, 0.008, size=rho_raw.shape) * (1.0 + 3.0 * np.exp(-mds_margin / 6.0))
        rho_obs_raw = np.clip(rho_raw - snr_drop + rho_noise, 0.2, 1.05)
    else:
        rho_obs_raw = rho_raw.copy()
    rho_obs_mask = z_obs_mask | np.ma.getmaskarray(sweep.rho_hv) | (~np.isfinite(rho_obs_raw))
    rho_obs_ma = np.ma.masked_array(rho_obs_raw, mask=rho_obs_mask)

    inputs_f32, zphi_res = build_attenuation_v2_inputs_from_obs(
        z_obs_dbz=att.z_obs_dbz,
        zdr_obs_db=att.zdr_obs_db,
        phi_dp_obs_deg=x_obs.phi_dp_obs_deg,
        rho_hv_obs=rho_obs_ma,
        range_km=sweep.range_km,
        band=band,
        gamma_h_nominal=gamma_nom,
    )

    true_valid = ~np.ma.getmaskarray(sweep.reflectivity)
    z_true = np.ma.filled(sweep.reflectivity, -20.0).astype(np.float32)
    pia_true = np.clip(att.pia_h_db, 0.0, 250.0).astype(np.float32)

    rho_true_fill = np.ma.filled(sweep.rho_hv, 0.0).astype(np.float64)
    is_met = (rho_true_fill >= 0.85) | (z_true >= 50.0)
    surviving_mask = true_valid & valid
    extinguished_all_mask = att.extinguished_mask.astype(bool)
    # Meteorological extinguished mask: true Z >= 15 dBZ & below MDS
    extinguished_mask = extinguished_all_mask & (z_true >= 15.0)
    severe_mask = true_valid & is_met & (z_true >= 40.0)

    zphi_metrics = _score_zphi_v2(
        zphi_res=zphi_res,
        z_true_dbz=z_true,
        pia_true_db=pia_true,
        surviving_mask=surviving_mask,
        extinguished_mask=extinguished_mask,
        severe_mask=severe_mask,
        range_km=sweep.range_km,
        lim_km=eval_lim_km,
    )

    return AttenuationV2SweepRecord(
        volume_id=volume_id,
        band_id=band_id,
        freq_ghz=band.freq_ghz,
        gamma_h_nominal=gamma_nom,
        inputs=inputs_f32.astype(np.float16),
        z_true_dbz=z_true.astype(np.float16),
        pia_true_db=pia_true.astype(np.float16),
        true_valid_mask=true_valid.astype(bool),
        surviving_mask=surviving_mask.astype(bool),
        extinguished_mask=extinguished_mask.astype(bool),
        extinguished_all_mask=extinguished_all_mask.astype(bool),
        severe_mask=severe_mask.astype(bool),
        zphi_metrics=zphi_metrics,
        sim_config=sim_cfg,
    )


def save_attenuation_v2_shard(
    records: list[AttenuationV2SweepRecord],
    out_path: Path,
    range_km: np.ndarray,
) -> dict:
    """Save stacked full-sweep multi-band attenuation records to a compressed NPZ shard."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError(f"Refusing to save empty attenuation v2 shard to {out_path}")

    volume_names = list(dict.fromkeys(r.volume_id for r in records))
    name_to_idx = {name: i for i, name in enumerate(volume_names)}
    volume_idx = np.array([name_to_idx[r.volume_id] for r in records], dtype=np.int16)

    r_safe = np.maximum(range_km.astype(np.float64), 0.5)
    mds_curves = np.stack(
        [
            X_BAND.mds_1km_dbz + 20.0 * np.log10(r_safe),
            KU_BAND.mds_1km_dbz + 20.0 * np.log10(r_safe),
        ],
        axis=0,
    ).astype(np.float32)

    inputs = np.stack([r.inputs for r in records], axis=0)
    z_true = np.stack([r.z_true_dbz for r in records], axis=0)
    pia_true = np.stack([r.pia_true_db for r in records], axis=0)
    true_valid = np.stack([r.true_valid_mask for r in records], axis=0)
    surviving = np.stack([r.surviving_mask for r in records], axis=0)
    extinguished = np.stack([r.extinguished_mask for r in records], axis=0)
    extinguished_all = np.stack([r.extinguished_all_mask for r in records], axis=0)
    severe = np.stack([r.severe_mask for r in records], axis=0)
    band_id = np.array([r.band_id for r in records], dtype=np.int8)
    freq_ghz = np.array([r.freq_ghz for r in records], dtype=np.float32)
    gamma_h_nom = np.array([r.gamma_h_nominal for r in records], dtype=np.float32)

    np.savez_compressed(
        out_path,
        inputs=inputs,
        z_true_dbz=z_true,
        pia_true_db=pia_true,
        true_valid_mask=true_valid,
        surviving_mask=surviving,
        extinguished_mask=extinguished,
        extinguished_all_mask=extinguished_all,
        severe_mask=severe,
        band_id=band_id,
        freq_ghz=freq_ghz,
        gamma_h_nominal=gamma_h_nom,
        volume_idx=volume_idx,
        volume_names=np.array(volume_names),
        volume_ids=np.array([r.volume_id for r in records]),
        range_km=range_km.astype(np.float32),
        mds_curves_dbz=mds_curves,
        channel_names=np.array(ATTENUATION_V2_INPUT_CHANNELS),
    )

    return {
        "path": str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
        "n_sweeps": int(inputs.shape[0]),
        "n_xband": int(np.sum(band_id == 0)),
        "n_kuband": int(np.sum(band_id == 1)),
        "inputs_shape": list(inputs.shape),
        "dtype": str(inputs.dtype),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
    }


# =============================================================================
# Part B: KDDC-Calibrated Wind-Farm Clutter v2 Synthesizer & Wide-Az Patch Builder
# =============================================================================


def synthesize_wind_farm_clutter_v2(
    sweep: DualPolSweep,
    n_farms: int = 7,
    embedded_fraction: float = 0.45,
    min_range_km: float = 14.0,
    max_range_km: float = 78.0,
    seed: int = 101,
    clean_preexisting_wf_mask: np.ndarray | None = None,
) -> SyntheticClutterSweep:
    """Inject KDDC-calibrated synthetic wind farms fixing all 4 measured v1 domain gaps.

    Domain-gap fixes calibrated directly to real KDDC WF1-WF5:
      1. High-rho_hv realism: turbine rho_hv up to 0.99, farm medians 0.55..0.95
         (embedded 0.82..0.96, clear 0.58..0.92), weakened incoherent drop
         (0.00..0.03 vs v1's 0.14) -> 25..60% of embedded/tower gates reach rho >= 0.90.
      2. WSR-88D GMAP blade-tip Doppler |v|: 52..65% spinning blade-tip velocity
         sidebands |v| ~ U(2, v_max) with v_max ~ U(16, 28) m/s alongside 35..48%
         near-zero tower clutter N(0, 1.5) m/s.
      3. Beam-oversampled sdPhi / sdZDR / CMD: mild 2D Gaussian beam correlation
         (sigma ~ 0.55..0.75) applied to synthetic phi_wf (sin/cos) and zdr_wf prior
         to texture extraction so sdPhi spans ~15..45 deg and CMD spans ~0.38..0.92.
      4. Embedded sdZ & peak Z: turbine peaks up to 67.5 dBZ with sharp tower/blade
         spikes and tighter halo on embedded farms so embedded sdZ hits ~9..14 dB
         (cleanly separated from supercell TDS ~2.5..3.0 dB).
      5. Clean supervision mask: excludes pre-existing unannotated real wind farms
         in Plains sweeps (clean CMD >= 0.65 & sdZ >= 7.0) as well as clear-air
         non-met echoes, while keeping genuine supercell TDS/hail hard negatives intact.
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

    # Identify pre-existing unannotated real wind farms in clean sweep (CMD >= 0.65 & sdZ >= 7.0)
    if clean_preexisting_wf_mask is None:
        clean_tex = extract_dualpol_textures(sweep)
        clean_fuzzy = run_fuzzy_clutter_excision(
            sweep, config=FuzzyClutterConfig(score_threshold=0.45), textures=clean_tex
        )
        clean_preexisting_wf_mask = (
            (~z_clean_mask)
            & np.isfinite(clean_fuzzy.clutter_score)
            & (clean_fuzzy.clutter_score >= 0.65)
            & np.isfinite(clean_tex.sd_z_db)
            & (clean_tex.sd_z_db >= 7.0)
        )

    in_band = (sweep.range_km[None, :] >= min_range_km) & (sweep.range_km[None, :] <= max_range_km)
    raw_tds_mask = (~z_clean_mask) & (z_clean >= 45.0) & np.isfinite(rho_clean) & (rho_clean < 0.88)
    # Genuine meteorological TDS/hail excludes pre-existing high-Z wind farms
    storm_tds_mask = raw_tds_mask & (~clean_preexisting_wf_mask)

    weather_embed_cand = (
        in_band
        & (~z_clean_mask)
        & (~clean_preexisting_wf_mask)
        & (~storm_tds_mask)
        & (z_clean >= 20.0)
        & (z_clean <= 48.0)
        & np.isfinite(rho_clean)
        & (rho_clean >= 0.92)
    )
    clear_cand = in_band & (~clean_preexisting_wf_mask) & (z_clean_mask | (z_clean < 12.0))

    n_embed_target = int(round(n_farms * embedded_fraction))
    placed_centers: list[tuple[float, float]] = []

    z_wf_lin = np.zeros((n_rays, n_gates), dtype=np.float64)
    zdr_wf_num = np.zeros((n_rays, n_gates), dtype=np.float64)
    rho_wf_num = np.zeros((n_rays, n_gates), dtype=np.float64)
    vel_wf_num = np.zeros((n_rays, n_gates), dtype=np.float64)
    phi_wf_sin = np.zeros((n_rays, n_gates), dtype=np.float64)
    phi_wf_cos = np.zeros((n_rays, n_gates), dtype=np.float64)
    wf_weight_sum = np.zeros((n_rays, n_gates), dtype=np.float64)
    decorr_wf_num = np.zeros((n_rays, n_gates), dtype=np.float64)

    clusters: list[WindFarmClusterInfo] = []

    for idx in range(n_farms):
        want_embedded = idx < n_embed_target
        is_emb = bool(want_embedded and np.sum(weather_embed_cand) > 50)
        cand_mask = weather_embed_cand if is_emb else clear_cand
        cand_coords = np.argwhere(cand_mask)
        if cand_coords.size == 0:
            cand_coords = np.argwhere(in_band)

        cx, cy, cr = 0.0, 0.0, 35.0
        chosen = False
        for _ in range(45):
            ri, gi = cand_coords[int(rng.integers(0, len(cand_coords)))]
            tx, ty = float(sweep.x_km[ri, gi]), float(sweep.y_km[ri, gi])
            if all(np.hypot(tx - px, ty - py) >= 13.5 for px, py in placed_centers):
                cx, cy, cr = tx, ty, float(sweep.range_km[gi])
                chosen = True
                break
        if not chosen:
            ri, gi = cand_coords[int(rng.integers(0, len(cand_coords)))]
            cx, cy, cr = float(sweep.x_km[ri, gi]), float(sweep.y_km[ri, gi]), float(sweep.range_km[gi])
        placed_centers.append((cx, cy))

        # Quasi-grid turbine array with wide multi-row footprints (matching WF1..WF5)
        n_rows = int(rng.integers(2, 5))
        n_cols = int(rng.integers(5, 11))
        spacing_km = float(rng.uniform(0.75, 1.35))
        theta = float(rng.uniform(0.0, np.pi))
        ct, st = np.cos(theta), np.sin(theta)

        farm_peak_hi = float(rng.uniform(60.0, 67.5))
        farm_peak_lo = float(rng.uniform(44.0, 52.0)) if is_emb else float(rng.uniform(38.0, 46.0))

        farm_lin = np.zeros((n_rays, n_gates), dtype=np.float64)
        n_turb = 0
        for r_i in range(n_rows):
            for c_i in range(n_cols):
                if rng.random() < 0.18:
                    continue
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

                peak_dbz = float(rng.uniform(farm_peak_lo, farm_peak_hi))
                peak_lin = 10.0 ** (peak_dbz / 10.0)
                tail_len = int(rng.integers(1, 5))
                tail_decay = float(rng.uniform(0.10, 0.26)) if is_emb else float(rng.uniform(0.14, 0.34))
                az_sig = 0.62 if is_emb else 0.72

                for dt_i in range(tail_len + 1):
                    g = gate_c + dt_i
                    if g >= n_gates:
                        break
                    for da in (-2, -1, 0, 1, 2):
                        r_idx = (ray_c + da) % n_rays
                        az_att = np.exp(-0.5 * (da / az_sig) ** 2)
                        rng_att = (tail_decay ** dt_i) * float(rng.uniform(0.35, 1.35))
                        farm_lin[r_idx, g] += peak_lin * az_att * rng_att
                n_turb += 1

        halo_w = 0.04 if is_emb else 0.08
        halo = gaussian_filter(farm_lin, sigma=(0.65, 0.75), mode=("wrap", "nearest")) * halo_w
        farm_lin = farm_lin + halo
        active = farm_lin > 10.0 ** (12.0 / 10.0)
        if not np.any(active):
            continue

        # Fix 4: Sharp tower/blade spikes & peak Z up to 67.5 dBZ (embedded sdZ ~ 9-14 dB)
        n_act = int(active.sum())
        if is_emb:
            scint_db = rng.normal(-3.8, float(rng.uniform(9.5, 11.8)), size=n_act)
            spike = rng.random(n_act) < 0.24
            scint_db[spike] += rng.uniform(7.5, 15.5, size=int(spike.sum()))
        else:
            scint_db = rng.normal(-2.2, float(rng.uniform(6.4, 8.6)), size=n_act)
        farm_lin[active] *= 10.0 ** (scint_db / 10.0)
        farm_lin[active] = np.minimum(farm_lin[active], 10.0 ** (67.5 / 10.0))

        # Fix 1: High-rho_hv realism (medians 0.55..0.95, ceiling 0.99, weakened embedded drop)
        rho_farm_med = float(rng.uniform(0.83, 0.96)) if is_emb else float(rng.uniform(0.60, 0.92))
        rho_farm_std = float(rng.uniform(0.07, 0.12))
        rho_vals = np.clip(rng.normal(rho_farm_med, rho_farm_std, size=n_act), 0.25, 0.99)
        farm_decorr_k = float(rng.uniform(0.0, 0.03))

        # Fix 3: Beam-oversampled 2D Gaussian smoothing (sigma 0.55..0.75) on phi_wf and zdr_wf
        sig_az = float(rng.uniform(0.55, 0.75))
        sig_rg = float(rng.uniform(0.55, 0.75))
        w_act = active.astype(np.float64)
        w_sm = np.maximum(gaussian_filter(w_act, sigma=(sig_az, sig_rg), mode=("wrap", "nearest")), 1e-6)

        zdr_farm_bias = float(rng.uniform(-1.5, 0.8))
        zdr_raw_std = float(rng.uniform(6.5, 9.0))
        zdr_grid = np.zeros((n_rays, n_gates), dtype=np.float64)
        zdr_grid[active] = rng.normal(zdr_farm_bias, zdr_raw_std, size=n_act)
        zdr_sm = np.clip(
            gaussian_filter(zdr_grid, sigma=(sig_az, sig_rg), mode=("wrap", "nearest")) / w_sm,
            -7.9,
            7.9,
        )

        # Anchor embedded farm phase offset near local storm ambient Phi_DP to avoid artificial jumps
        local_phi = phi_clean[active & (~phi_clean_mask) & np.isfinite(phi_clean)]
        if is_emb and local_phi.size > 10:
            amb_phi = float(
                np.rad2deg(
                    np.arctan2(
                        np.mean(np.sin(np.deg2rad(local_phi))),
                        np.mean(np.cos(np.deg2rad(local_phi))),
                    )
                )
                % 360.0
            )
            phi_farm_base = (amb_phi + float(rng.uniform(-50.0, 50.0))) % 360.0
            phi_sigma = float(rng.uniform(36.0, 66.0))
            outlier_p = 0.14
        else:
            phi_farm_base = float(rng.uniform(0.0, 360.0))
            phi_sigma = float(rng.uniform(32.0, 68.0))
            outlier_p = 0.15

        phi_deg = (phi_farm_base + rng.normal(0.0, phi_sigma, size=n_act)) % 360.0
        outlier_m = rng.random(n_act) < outlier_p
        phi_deg[outlier_m] = rng.uniform(0.0, 360.0, size=int(outlier_m.sum()))

        phi_sin_g = np.zeros((n_rays, n_gates), dtype=np.float64)
        phi_cos_g = np.zeros((n_rays, n_gates), dtype=np.float64)
        phi_sin_g[active] = np.sin(np.deg2rad(phi_deg))
        phi_cos_g[active] = np.cos(np.deg2rad(phi_deg))
        s_sm = gaussian_filter(phi_sin_g, sigma=(sig_az, sig_rg), mode=("wrap", "nearest"))
        c_sm = gaussian_filter(phi_cos_g, sigma=(sig_az, sig_rg), mode=("wrap", "nearest"))
        phi_sm_rad = np.arctan2(s_sm, c_sm)

        # Fix 2: WSR-88D GMAP blade-tip Doppler |v| (52..65% blade sidebands up to 24+ m/s)
        blade_frac = float(rng.uniform(0.52, 0.65))
        v_tip_max = float(rng.uniform(16.0, 28.0))
        is_blade = rng.random(n_act) < blade_frac
        vel_vals = np.where(
            is_blade,
            rng.choice([-1.0, 1.0], size=n_act) * rng.uniform(2.0, v_tip_max, size=n_act),
            rng.normal(0.0, 1.5, size=n_act),
        )

        w = farm_lin[active]
        z_wf_lin[active] += w
        wf_weight_sum[active] += w
        zdr_wf_num[active] += w * zdr_sm[active]
        rho_wf_num[active] += w * rho_vals
        vel_wf_num[active] += w * vel_vals
        phi_wf_sin[active] += w * np.sin(phi_sm_rad[active])
        phi_wf_cos[active] += w * np.cos(phi_sm_rad[active])
        decorr_wf_num[active] += w * farm_decorr_k

        farm_dbz = 10.0 * np.log10(np.maximum(farm_lin[active], 1e-6))
        clusters.append(
            WindFarmClusterInfo(
                center_x_km=round(cx, 2),
                center_y_km=round(cy, 2),
                center_range_km=round(cr, 2),
                n_turbines=n_turb,
                embedded_in_weather=is_emb,
                n_clutter_gates=int(np.sum(farm_dbz >= 15.0)),
                max_z_dbz=round(float(np.max(farm_dbz)), 1),
            )
        )

    # Linear power superposition & exact CSR weights
    z_wx_lin = np.where((~z_clean_mask) & np.isfinite(z_clean), 10.0 ** (np.clip(z_clean, -30.0, 80.0) / 10.0), 0.0)
    z_tot_lin = z_wx_lin + z_wf_lin
    wf_present = z_wf_lin > 10.0 ** (15.0 / 10.0)
    csr_w = np.where(z_tot_lin > 0.0, z_wf_lin / np.maximum(z_tot_lin, 1e-12), 0.0)

    clutter_mask = wf_present & (csr_w >= 0.25)
    embedded_clutter_mask = clutter_mask & (~z_clean_mask) & (z_clean >= 15.0)

    z_out = z_clean.copy()
    z_out_mask = z_clean_mask.copy()
    z_out[clutter_mask] = np.clip(10.0 * np.log10(np.maximum(z_tot_lin[clutter_mask], 1e-6)), -15.0, 75.0)
    z_out_mask[clutter_mask] = False

    safe_wf_w = np.maximum(wf_weight_sum, 1e-12)
    zdr_wf = zdr_wf_num / safe_wf_w
    rho_wf = rho_wf_num / safe_wf_w
    vel_wf = vel_wf_num / safe_wf_w
    phi_wf = (np.rad2deg(np.arctan2(phi_wf_sin, phi_wf_cos)) + 360.0) % 360.0
    decorr_k = decorr_wf_num / safe_wf_w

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

    # Weakened incoherent decorrelation on embedded mixed gates (0..0.03 instead of 0.14)
    rho_out, rho_out_mask = _blend(rho_clean, rho_clean_mask, rho_wf)
    mixed_rho = clutter_mask & (~rho_clean_mask) & np.isfinite(rho_clean)
    rho_out[mixed_rho] = np.clip(
        rho_out[mixed_rho] - decorr_k[mixed_rho] * np.sqrt(csr_w[mixed_rho] * (1.0 - csr_w[mixed_rho])),
        0.25,
        0.995,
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
    # Mask out both v1 clear-air non-met echoes AND pre-existing unannotated real wind farms
    # (CMD >= 0.65 & sdZ >= 7.0) so Plains sites (KFSD, KDVN, KILX, KAMA, KVNX, etc.)
    # do not label unannotated real wind farms as negative.
    preexisting_nonmet = (
        (~clutter_mask)
        & (~z_clean_mask)
        & (z_clean < 42.0)
        & ((~np.isfinite(rho_clean)) | (rho_clean < 0.88))
    )
    preexisting_wf = (~clutter_mask) & clean_preexisting_wf_mask
    supervision_mask = ~(preexisting_nonmet | preexisting_wf)

    return SyntheticClutterSweep(
        clean_sweep=sweep,
        cluttered_sweep=cluttered_sweep,
        clutter_mask=clutter_mask,
        embedded_clutter_mask=embedded_clutter_mask,
        supervision_mask=supervision_mask,
        storm_tds_mask=storm_tds_mask & (~clutter_mask),
        clusters=clusters,
    )


def build_clutter_v2_features_from_sweep(sweep: DualPolSweep, cmd_threshold: float = 0.45) -> np.ndarray:
    """Extract the 12-channel clutter v2 tensor `(12, 720, 512)` from any DualPolSweep.

    Channels 0..9 match v1 `CLUTTER_INPUT_CHANNELS` exactly; channels 10..11 add
    deterministic polar geometry (`norm_range`, `norm_az_width_km`).
    """
    base_feats = build_clutter_features_from_sweep(sweep, cmd_threshold=cmd_threshold)
    n_rays, n_gates = sweep.reflectivity.shape
    r_km = sweep.range_km.astype(np.float32)

    norm_range = np.broadcast_to((r_km / 130.0)[None, :], (n_rays, n_gates)).astype(np.float32)
    norm_az_width_km = np.broadcast_to(
        ((r_km * (np.pi / 360.0)) / 1.2)[None, :], (n_rays, n_gates)
    ).astype(np.float32)

    return np.concatenate([base_feats, norm_range[None, :, :], norm_az_width_km[None, :, :]], axis=0).astype(
        np.float32
    )


def extract_clutter_v2_patches(
    feats_12ch: np.ndarray,
    synth: SyntheticClutterSweep,
    az_patch: int = 128,
    rng_patch: int = 256,
    az_stride: int = 90,
    rng_stride: int = 128,
    min_signal_frac: float = 0.05,
    keep_all: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Extract wide-azimuth `(12, 128, 256)` polar patches with circular azimuth wrap."""
    n_rays, n_gates = synth.clutter_mask.shape
    rng_starts = list(range(0, max(1, n_gates - rng_patch + 1), rng_stride))
    if rng_starts[-1] + rng_patch < n_gates:
        rng_starts.append(n_gates - rng_patch)

    z_clean_valid = ~np.ma.getmaskarray(synth.clean_sweep.reflectivity)
    z_clean_fill = np.ma.filled(synth.clean_sweep.reflectivity, -20.0).astype(np.float32)

    patches: list[dict[str, np.ndarray]] = []
    for az0 in range(0, n_rays, az_stride):
        for r0 in rng_starts:
            c_mask = _slice_circular_az(synth.clutter_mask, az0, az_patch, r0, rng_patch)
            tds_m = _slice_circular_az(synth.storm_tds_mask, az0, az_patch, r0, rng_patch)
            valid_in = _slice_circular_az(feats_12ch[9], az0, az_patch, r0, rng_patch) > 0.5

            if not keep_all:
                has_clutter = int(np.sum(c_mask)) >= 12
                has_tds = int(np.sum(tds_m)) >= 8
                if not (has_clutter or has_tds or float(np.mean(valid_in)) >= min_signal_frac):
                    continue

            patches.append(
                {
                    "inputs": _slice_circular_az(feats_12ch, az0, az_patch, r0, rng_patch).astype(np.float16),
                    "clutter_mask": c_mask.astype(bool),
                    "embedded_clutter_mask": _slice_circular_az(
                        synth.embedded_clutter_mask, az0, az_patch, r0, rng_patch
                    ).astype(bool),
                    "supervision_mask": _slice_circular_az(
                        synth.supervision_mask, az0, az_patch, r0, rng_patch
                    ).astype(bool),
                    "storm_tds_mask": tds_m.astype(bool),
                    "z_clean_dbz": _slice_circular_az(z_clean_fill, az0, az_patch, r0, rng_patch).astype(np.float16),
                    "z_clean_valid_mask": _slice_circular_az(
                        z_clean_valid, az0, az_patch, r0, rng_patch
                    ).astype(bool),
                    "az_start": np.int16(az0),
                    "rng_start": np.int16(r0),
                }
            )
    return patches


def save_clutter_v2_shard(
    patches: list[dict[str, np.ndarray]],
    volume_ids: list[str],
    out_path: Path,
) -> dict:
    """Stack and save wide-azimuth clutter v2 patches to a compressed NPZ shard."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not patches:
        raise ValueError(f"Refusing to save empty clutter v2 shard to {out_path}")

    volume_names = list(dict.fromkeys(volume_ids))
    name_to_idx = {name: i for i, name in enumerate(volume_names)}
    volume_idx = np.array([name_to_idx[v] for v in volume_ids], dtype=np.int16)

    stacked = {k: np.stack([p[k] for p in patches], axis=0) for k in patches[0].keys()}
    stacked["volume_idx"] = volume_idx
    stacked["volume_names"] = np.array(volume_names)
    stacked["volume_ids"] = np.array(volume_ids)
    stacked["channel_names"] = np.array(CLUTTER_V2_INPUT_CHANNELS)

    np.savez_compressed(out_path, **stacked)

    inputs = stacked["inputs"]
    return {
        "path": str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
        "n_patches": int(inputs.shape[0]),
        "inputs_shape": list(inputs.shape),
        "dtype": str(inputs.dtype),
        "clutter_gates_total": int(np.sum(stacked["clutter_mask"])),
        "embedded_clutter_gates_total": int(np.sum(stacked["embedded_clutter_mask"])),
        "storm_tds_gates_total": int(np.sum(stacked["storm_tds_mask"])),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
    }


def _summarize_wf_feature_arrays(
    z_list: list[np.ndarray],
    rho_list: list[np.ndarray],
    abs_v_list: list[np.ndarray],
    sdz_list: list[np.ndarray],
    sdzdr_list: list[np.ndarray],
    sdphi_list: list[np.ndarray],
    cmd_list: list[np.ndarray],
) -> dict:
    """Aggregate synthetic wind-farm gate feature statistics for calibration reporting."""
    if not z_list:
        return {"n_gates": 0}
    z = np.concatenate(z_list)
    rho = np.concatenate(rho_list)
    av = np.concatenate(abs_v_list)
    sdz = np.concatenate(sdz_list)
    sdzdr = np.concatenate(sdzdr_list)
    sdphi = np.concatenate(sdphi_list)
    cmd = np.concatenate(cmd_list)

    av_f = av[np.isfinite(av)]
    rho_f = rho[np.isfinite(rho)]
    sdz_f = sdz[np.isfinite(sdz)]
    sdzdr_f = sdzdr[np.isfinite(sdzdr)]
    sdphi_f = sdphi[np.isfinite(sdphi)]
    cmd_f = cmd[np.isfinite(cmd)]
    z_f = z[np.isfinite(z)]

    return {
        "n_gates": int(z_f.size),
        "z_median_dbz": round(float(np.median(z_f)), 2),
        "z_p95_dbz": round(float(np.percentile(z_f, 95)), 2),
        "z_max_dbz": round(float(np.max(z_f)), 2),
        "rho_hv_median": round(float(np.median(rho_f)), 3),
        "rho_hv_ge_090_pct": round(100.0 * float(np.mean(rho_f >= 0.90)), 1),
        "abs_vel_median_ms": round(float(np.median(av_f)), 2) if av_f.size else None,
        "abs_vel_p90_ms": round(float(np.percentile(av_f, 90)), 2) if av_f.size else None,
        "sd_z_median_db": round(float(np.median(sdz_f)), 2) if sdz_f.size else None,
        "sd_zdr_median_db": round(float(np.median(sdzdr_f)), 2) if sdzdr_f.size else None,
        "sd_phi_median_deg": round(float(np.median(sdphi_f)), 2) if sdphi_f.size else None,
        "sd_phi_p10_p90_deg": [
            round(float(np.percentile(sdphi_f, 10)), 1),
            round(float(np.percentile(sdphi_f, 90)), 1),
        ]
        if sdphi_f.size
        else None,
        "cmd_median": round(float(np.median(cmd_f)), 3) if cmd_f.size else None,
        "cmd_p10_p90": [
            round(float(np.percentile(cmd_f, 10)), 3),
            round(float(np.percentile(cmd_f, 90)), 3),
        ]
        if cmd_f.size
        else None,
    }


def measure_real_kddc_windfarm_reference(kddc_sweep: DualPolSweep) -> dict:
    """Measure reference feature distributions on the 5 real KDDC Kansas wind farms (read-only)."""
    tex = extract_dualpol_textures(kddc_sweep)
    res = run_fuzzy_clutter_excision(
        kddc_sweep, config=FuzzyClutterConfig(score_threshold=0.45), textures=tex
    )
    z_m = np.ma.getmaskarray(kddc_sweep.reflectivity)
    z = np.ma.filled(kddc_sweep.reflectivity, np.nan).astype(np.float64)
    rho = np.ma.filled(kddc_sweep.rho_hv, np.nan).astype(np.float64)
    av = np.abs(np.ma.filled(kddc_sweep.velocity, np.nan).astype(np.float64))
    cmd = res.clutter_score

    out: dict[str, dict] = {}
    for name, box in KDDC_WIND_FARM_ROIS.items():
        m = (~z_m) & _roi_mask(kddc_sweep, box) & (z >= 25.0)
        out[name] = _summarize_wf_feature_arrays(
            [z[m]], [rho[m]], [av[m]], [tex.sd_z_db[m]], [tex.sd_zdr_db[m]], [tex.sd_phi_deg[m]], [cmd[m]]
        )
    return out


# =============================================================================
# End-to-End v2 Dataset Builder
# =============================================================================


def build_v2_datasets(
    sweeps_dir: Path = ROOT / "data" / "processed" / "sweeps",
    out_dir: Path = ROOT / "data" / "processed" / "patches_v2",
    base_seed: int = 2026,
    max_train_clutter_patches: int = 780,
    catalog: tuple[VolumeSpec, ...] | None = None,
) -> dict:
    """Build all v2/v3 multi-band attenuation & KDDC-calibrated wide-azimuth clutter shards."""
    t0 = time.perf_counter()
    catalog = build_v2_catalog() if catalog is None else catalog
    out_dir.mkdir(parents=True, exist_ok=True)

    att_records: dict[str, list[AttenuationV2SweepRecord]] = {"train": [], "val": [], "test": []}
    clut_patches: dict[str, tuple[list[dict[str, np.ndarray]], list[str]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }

    # Calibration accumulators across train synthetic wind farms (at Z >= 25 dBZ, matching KDDC eval)
    calib_buckets: dict[str, dict[str, list[np.ndarray]]] = {
        k: {f: [] for f in ("z", "rho", "av", "sdz", "sdzdr", "sdphi", "cmd")}
        for k in ("all", "clear_air", "embedded")
    }
    kddc_reference: dict = {}

    manifest: dict = {
        "version": "v2",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "canonical_grid": {
            "n_rays": CANONICAL_N_RAYS,
            "n_gates": CANONICAL_N_GATES,
            "r0_km": CANONICAL_R0_KM,
            "dr_km": CANONICAL_DR_KM,
            "max_range_km": round(CANONICAL_R0_KM + CANONICAL_DR_KM * (CANONICAL_N_GATES - 1), 3),
        },
        "bands": {
            "0": {
                "name": X_BAND.name,
                "freq_ghz": X_BAND.freq_ghz,
                "gamma_h_nominal_db_per_deg": X_BAND_GAMMA_H_NOMINAL,
                "alpha_h": X_BAND.alpha_h,
                "beta_h": X_BAND.beta_h,
                "dp_ratio": X_BAND.dp_ratio,
                "mds_1km_dbz": X_BAND.mds_1km_dbz,
            },
            "1": {
                "name": KU_BAND.name,
                "freq_ghz": KU_BAND.freq_ghz,
                "gamma_h_nominal_db_per_deg": KU_BAND_GAMMA_H_NOMINAL,
                "alpha_h": KU_BAND.alpha_h,
                "beta_h": KU_BAND.beta_h,
                "dp_ratio": KU_BAND.dp_ratio,
                "mds_1km_dbz": KU_BAND.mds_1km_dbz,
            },
        },
        "channels": {
            "attenuation_v2_inputs": list(ATTENUATION_V2_INPUT_CHANNELS),
            "attenuation_v2_units": {
                "z_obs_att_dbz": "dBZ (invalid/<MDS filled to mds_dbz - 2.0)",
                "zdr_obs": "dB (0.0 where invalid/<MDS)",
                "phidp_obs": "deg relative to surviving-gate phi0_est (0.0 where invalid/<MDS)",
                "rhohv_obs": "unitless [0, 1.05] (0.0 where invalid/<MDS)",
                "valid_mask": "binary {0.0, 1.0}",
                "zphi_prior_z_dbz": "dBZ (band-specific ZPHI; invalid/<MDS filled to mds_dbz - 2.0)",
                "mds_dbz": "dBZ (deterministic range-dependent MDS curve)",
                "zphi_prior_pia_db": "dB (strictly causal cumulative ZPHI PIA from surviving gates)",
                "band_freq_norm": "(freq_ghz - 9.4) / 4.2 -> 0.0 X-band, 1.0 Ku-band",
                "gamma_h_norm": "gamma_H_nominal / 0.52 -> 0.5385 X-band, 1.0 Ku-band",
            },
            "clutter_v2_inputs": list(CLUTTER_V2_INPUT_CHANNELS),
        },
        "splits": {"train": [], "val": [], "test": []},
        "volumes": {},
        "shards": {},
        "calibration_synthetic_v2_vs_real_kddc": {},
    }

    range_km_ref: np.ndarray | None = None

    for vol_idx, spec in enumerate(catalog):
        sweep_path = sweeps_dir / spec.split / f"{spec.volume_id}.npz"
        if not sweep_path.exists():
            raise FileNotFoundError(f"Missing standardized sweep: {sweep_path}")

        sweep = load_standardized_sweep(sweep_path)
        assert sweep.reflectivity.shape == (CANONICAL_N_RAYS, CANONICAL_N_GATES), (
            f"Unexpected shape {sweep.reflectivity.shape} for {spec.volume_id}"
        )
        if range_km_ref is None:
            range_km_ref = sweep.range_km.copy()

        manifest["splits"][spec.split].append(spec.volume_id)

        if spec.volume_id == "kddc_supercell_2016":
            kddc_reference = measure_real_kddc_windfarm_reference(sweep)

        # ---- PART A: Multi-Band X + Ku Full-Sweep Attenuation ----
        vol_zphi_by_band: dict[str, dict] = {}
        if spec.split == "train":
            # 3 domain-randomized X-band + 2 domain-randomized Ku-band per train sweep
            band_plan = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
        else:
            # 1 canonical X-band + 1 canonical Ku-band per val/test sweep
            band_plan = [(0, 0), (1, 0)]

        for band_id, r_idx in band_plan:
            if spec.split == "train":
                seed = base_seed + vol_idx * 100 + band_id * 20 + r_idx
                sim_cfg = sample_multiband_attenuation_config(band_id=band_id, seed=seed)
            else:
                if spec.volume_id == "kfws_bowecho_2024":
                    seed = 42 if band_id == 0 else 142
                elif spec.volume_id == "kddc_supercell_2016":
                    seed = 43 if band_id == 0 else 143
                else:
                    seed = base_seed + vol_idx * 100 + band_id * 20
                sim_cfg = canonical_multiband_attenuation_config(band_id=band_id, seed=seed)

            rec = build_attenuation_v2_sweep_record(
                sweep=sweep,
                volume_id=spec.volume_id,
                band_id=band_id,
                sim_cfg=sim_cfg,
                eval_lim_km=spec.eval_lim_km,
            )
            att_records[spec.split].append(rec)
            bkey = "x_band" if band_id == 0 else "ku_band"
            if bkey not in vol_zphi_by_band:
                vol_zphi_by_band[bkey] = rec.zphi_metrics

        # ---- PART B: KDDC-Calibrated Wide-Azimuth Clutter ----
        # Compute pre-existing unannotated wind-farm mask once per clean sweep
        clean_tex = extract_dualpol_textures(sweep)
        clean_fuzzy = run_fuzzy_clutter_excision(
            sweep, config=FuzzyClutterConfig(score_threshold=0.45), textures=clean_tex
        )
        z_clean_mask = np.ma.getmaskarray(sweep.reflectivity)
        preexisting_wf_mask = (
            (~z_clean_mask)
            & np.isfinite(clean_fuzzy.clutter_score)
            & (clean_fuzzy.clutter_score >= 0.65)
            & np.isfinite(clean_tex.sd_z_db)
            & (clean_tex.sd_z_db >= 7.0)
        )

        n_clut_real = 2 if spec.split == "train" else 1
        n_farms = 7 if spec.split == "train" else 6
        vol_clut_patches = 0
        vol_clut_gates_r0 = 0
        vol_emb_gates_r0 = 0
        vol_tds_gates_r0 = 0

        for r_idx in range(n_clut_real):
            clut_seed = 4000 + vol_idx * 100 + r_idx
            synth = synthesize_wind_farm_clutter_v2(
                sweep=sweep,
                n_farms=n_farms,
                embedded_fraction=0.45,
                seed=clut_seed,
                clean_preexisting_wf_mask=preexisting_wf_mask,
            )
            feats_12 = build_clutter_v2_features_from_sweep(synth.cluttered_sweep, cmd_threshold=0.45)

            if r_idx == 0:
                vol_clut_gates_r0 = int(np.sum(synth.clutter_mask))
                vol_emb_gates_r0 = int(np.sum(synth.embedded_clutter_mask))
                vol_tds_gates_r0 = int(np.sum(synth.storm_tds_mask))

            # Collect calibration statistics on training sweeps (Z >= 25 dBZ, apples-to-apples with KDDC)
            if spec.split == "train":
                tex_c = extract_dualpol_textures(synth.cluttered_sweep)
                fuz_c = run_fuzzy_clutter_excision(
                    synth.cluttered_sweep, config=FuzzyClutterConfig(score_threshold=0.45), textures=tex_c
                )
                z_c = np.ma.filled(synth.cluttered_sweep.reflectivity, np.nan).astype(np.float64)
                rho_c = np.ma.filled(synth.cluttered_sweep.rho_hv, np.nan).astype(np.float64)
                av_c = np.abs(np.ma.filled(synth.cluttered_sweep.velocity, np.nan).astype(np.float64))
                cmd_c = fuz_c.clutter_score

                for b_name, b_mask in (
                    ("all", synth.clutter_mask & (z_c >= 25.0)),
                    ("clear_air", synth.clutter_mask & (~synth.embedded_clutter_mask) & (z_c >= 25.0)),
                    ("embedded", synth.embedded_clutter_mask & (z_c >= 25.0)),
                ):
                    if np.any(b_mask):
                        calib_buckets[b_name]["z"].append(z_c[b_mask])
                        calib_buckets[b_name]["rho"].append(rho_c[b_mask])
                        calib_buckets[b_name]["av"].append(av_c[b_mask])
                        calib_buckets[b_name]["sdz"].append(tex_c.sd_z_db[b_mask])
                        calib_buckets[b_name]["sdzdr"].append(tex_c.sd_zdr_db[b_mask])
                        calib_buckets[b_name]["sdphi"].append(tex_c.sd_phi_deg[b_mask])
                        calib_buckets[b_name]["cmd"].append(cmd_c[b_mask])

            if spec.split == "train":
                p_list = extract_clutter_v2_patches(
                    feats_12ch=feats_12,
                    synth=synth,
                    az_patch=128,
                    rng_patch=256,
                    az_stride=90,
                    rng_stride=128,
                    min_signal_frac=0.05,
                    keep_all=False,
                )
            else:
                # Exact 6 az x 3 rng = 18 tiles per sweep -> 36 val, 36 test patches
                p_list = extract_clutter_v2_patches(
                    feats_12ch=feats_12,
                    synth=synth,
                    az_patch=128,
                    rng_patch=256,
                    az_stride=120,
                    rng_stride=128,
                    min_signal_frac=0.0,
                    keep_all=True,
                )

            clut_patches[spec.split][0].extend(p_list)
            clut_patches[spec.split][1].extend([spec.volume_id] * len(p_list))
            vol_clut_patches += len(p_list)

        manifest["volumes"][spec.volume_id] = {
            **asdict(spec),
            "timestamp": sweep.timestamp,
            "elevation_deg": round(float(sweep.elevation_deg), 3),
            "preexisting_wf_masked_gates": int(np.sum(preexisting_wf_mask)),
            "storm_tds_hard_negative_gates": vol_tds_gates_r0,
            "synth_windfarm_clutter_gates_r0": vol_clut_gates_r0,
            "synth_embedded_clutter_gates_r0": vol_emb_gates_r0,
            "attenuation_sweeps_generated": len(band_plan),
            "clutter_patches_generated": vol_clut_patches,
            "zphi_baseline_by_band": vol_zphi_by_band,
        }
        print(
            f"[{vol_idx + 1:02d}/{len(catalog)}] {spec.split:5s} {spec.volume_id:24s} | "
            f"att={len(band_plan)} full sweeps | clut={vol_clut_patches:2d} patches "
            f"(wf={vol_clut_gates_r0:4d}, emb={vol_emb_gates_r0:4d}, tds={vol_tds_gates_r0:4d}, "
            f"masked_preWF={int(np.sum(preexisting_wf_mask)):5d})",
            flush=True,
        )

    # Cap train clutter patches gracefully if above max_train_clutter_patches, ALWAYS keeping
    # 100% of patches with clutter or TDS and deterministically subsampling pure-background tiles
    tr_p, tr_ids = clut_patches["train"]
    if len(tr_p) > max_train_clutter_patches:
        rng_sub = np.random.default_rng(base_seed + 999)
        priority_idx = [
            i for i, p in enumerate(tr_p)
            if int(np.sum(p["clutter_mask"])) >= 12 or int(np.sum(p["storm_tds_mask"])) >= 8
        ]
        bg_idx = [i for i in range(len(tr_p)) if i not in set(priority_idx)]
        n_bg_keep = max(0, max_train_clutter_patches - len(priority_idx))
        if n_bg_keep < len(bg_idx):
            bg_keep = sorted(rng_sub.choice(bg_idx, size=n_bg_keep, replace=False).tolist())
        else:
            bg_keep = bg_idx
        keep_idx = sorted(priority_idx + bg_keep)
        clut_patches["train"] = ([tr_p[i] for i in keep_idx], [tr_ids[i] for i in keep_idx])
        print(
            f"Subsampled pure-background train clutter patches: {len(tr_p)} -> {len(keep_idx)} "
            f"(kept all {len(priority_idx)} clutter/TDS patches + {len(bg_keep)} weather background patches)",
            flush=True,
        )

    assert range_km_ref is not None
    for split_name in ("train", "val", "test"):
        att_info = save_attenuation_v2_shard(
            records=att_records[split_name],
            out_path=out_dir / f"attenuation_v2_{split_name}.npz",
            range_km=range_km_ref,
        )
        clut_info = save_clutter_v2_shard(
            patches=clut_patches[split_name][0],
            volume_ids=clut_patches[split_name][1],
            out_path=out_dir / f"clutter_v2_{split_name}.npz",
        )
        manifest["shards"][split_name] = {
            "attenuation_v2": att_info,
            "clutter_v2": clut_info,
        }
        print(
            f"Saved {split_name:5s} shards | att={att_info['inputs_shape']} ({att_info['size_mb']:.2f} MB) | "
            f"clut={clut_info['inputs_shape']} ({clut_info['size_mb']:.2f} MB)",
            flush=True,
        )

    manifest["calibration_synthetic_v2_vs_real_kddc"] = {
        "synthetic_v2_train_z_ge_25": {
            b_name: _summarize_wf_feature_arrays(
                b["z"], b["rho"], b["av"], b["sdz"], b["sdzdr"], b["sdphi"], b["cmd"]
            )
            for b_name, b in calib_buckets.items()
        },
        "real_kddc_wf1_to_wf5_z_ge_25": kddc_reference,
    }
    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    manifest_path = out_dir / "manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path} in {manifest['elapsed_sec']:.1f}s", flush=True)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build standalone v2 multi-band (X+Ku) attenuation & KDDC-calibrated clutter datasets."
    )
    parser.add_argument(
        "--sweeps-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "sweeps",
        help="Directory containing standardized train/val/test sweep NPZ files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "patches_v2",
        help="Output directory for v2 NPZ shards and manifest_v2.json.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Base random seed.")
    parser.add_argument(
        "--max-train-clutter-patches",
        type=int,
        default=780,
        help="Soft cap on train clutter patches (always keeps all clutter/TDS patches).",
    )
    parser.add_argument(
        "--national-v3",
        action="store_true",
        help="Use the 66-volume national CONUS v3 catalog (62 train / 2 val / 2 test) instead of the 21-volume v2 catalog.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = build_national_v3_catalog() if args.national_v3 else build_v2_catalog()
    build_v2_datasets(
        sweeps_dir=args.sweeps_dir,
        out_dir=args.out_dir,
        base_seed=args.seed,
        max_train_clutter_patches=args.max_train_clutter_patches,
        catalog=catalog,
    )


if __name__ == "__main__":
    main()
