"""Day 3 dataset integrity, anti-leakage, synthetic clutter calibration, and GPU tests."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.clutter_baselines import extract_dualpol_textures
from weather_dsp.dataset import (
    ATTENUATION_INPUT_CHANNELS,
    CANONICAL_N_GATES,
    CANONICAL_N_RAYS,
    CLUTTER_INPUT_CHANNELS,
    DATASET_CATALOG,
    AttenuationPatchDataset,
    AttenuationSimConfig,
    ClutterPatchDataset,
    build_attenuation_sweep_sample,
    get_catalog_by_split,
    load_standardized_sweep,
    score_attenuation_predictions,
    standardize_sweep_polar,
    synthesize_wind_farm_clutter,
    verify_catalog_disjointness,
)
from weather_dsp.nexrad import load_nexrad_sweep


def test_catalog_disjointness_and_heldout_benchmarks() -> None:
    verify_catalog_disjointness(DATASET_CATALOG)

    train_sites = {v.site for v in get_catalog_by_split("train")}
    val_sites = {v.site for v in get_catalog_by_split("val")}
    test_sites = {v.site for v in get_catalog_by_split("test")}

    assert len(train_sites) >= 6
    assert len(val_sites) >= 2
    assert test_sites == {"KFWS", "KDDC"}
    assert train_sites.isdisjoint(val_sites)
    assert train_sites.isdisjoint(test_sites)
    assert val_sites.isdisjoint(test_sites)


def test_attenuation_zero_below_mds_leakage_and_dual_scoring() -> None:
    raw_kfws = ROOT / "data" / "raw" / "KFWS20240528_112131_V06"
    sweep = standardize_sweep_polar(load_nexrad_sweep(raw_kfws, target_elev_deg=0.5))
    assert sweep.reflectivity.shape == (CANONICAL_N_RAYS, CANONICAL_N_GATES)

    sample = build_attenuation_sweep_sample(
        sweep, volume_id="kfws_bowecho_2024", split="test", sim_cfg=AttenuationSimConfig(seed=42)
    )
    assert sample.inputs.shape == (len(ATTENUATION_INPUT_CHANNELS), CANONICAL_N_RAYS, CANONICAL_N_GATES)
    assert sample.targets.shape == (2, CANONICAL_N_RAYS, CANONICAL_N_GATES)
    assert np.all(np.isfinite(sample.inputs))
    assert np.all(np.isfinite(sample.targets))

    # STRICT ANTI-LEAKAGE: every single input channel MUST be exactly 0 where valid_mask == 0
    valid = sample.inputs[6] > 0.5
    assert np.all(sample.inputs[:, ~valid] == 0.0)
    # In particular, every extinguished below-MDS severe gate must have zero input across all 7 channels
    ext_sev = sample.extinguished_mask & sample.severe_mask
    assert int(np.sum(ext_sev)) > 2000
    assert np.all(sample.inputs[:, ext_sev] == 0.0)
    assert np.all(sample.targets[0, ext_sev] >= 40.0)

    # Dual scoring separates surviving vs. extinguished severe blind zones
    zphi_scores = score_attenuation_predictions(
        sample.zphi_prior_z_dbz, sample.zphi_prior_pia_db, sample, sweep.range_km, lim_km=120.0
    )
    oracle_scores = score_attenuation_predictions(
        sample.targets[0], sample.targets[1], sample, sweep.range_km, lim_km=120.0
    )
    assert zphi_scores["surviving_severe_z40"]["rmse_db"] < 3.0
    assert zphi_scores["severe_blindzone_recovery"]["extinguished_pct"] >= 20.0
    assert zphi_scores["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"] == 0.0
    assert oracle_scores["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"] == 100.0
    assert oracle_scores["extinguished_severe_z40"]["rmse_db"] == 0.0


def test_synthetic_windfarm_physics_and_clean_supervision() -> None:
    raw_kfws = ROOT / "data" / "raw" / "KFWS20240528_112131_V06"
    sweep = standardize_sweep_polar(load_nexrad_sweep(raw_kfws, target_elev_deg=0.5))
    synth = synthesize_wind_farm_clutter(sweep, n_farms=6, embedded_fraction=0.5, seed=77)

    # Must produce both clear-air and storm-embedded turbine clutter
    n_total = int(np.sum(synth.clutter_mask))
    n_embed = int(np.sum(synth.embedded_clutter_mask))
    n_clear = int(np.sum(synth.clutter_mask & (~synth.embedded_clutter_mask)))
    assert n_total >= 400
    assert n_embed >= 50
    assert n_clear >= 100

    # Clean supervision contract:
    # 1. Every injected clutter gate is supervised
    assert bool(np.all(synth.supervision_mask[synth.clutter_mask]))
    # 2. Every preserved supercell/hail TDS gate is supervised as negative (non-clutter)
    if np.any(synth.storm_tds_mask):
        assert bool(np.all(synth.supervision_mask[synth.storm_tds_mask]))
        assert not bool(np.any(synth.clutter_mask[synth.storm_tds_mask]))

    # Physical dual-pol texture calibration check against real KDDC wind-farm ranges
    tex = extract_dualpol_textures(synth.cluttered_sweep)
    z = np.ma.filled(synth.cluttered_sweep.reflectivity, np.nan)
    rho = np.ma.filled(synth.cluttered_sweep.rho_hv, np.nan)
    zdr = np.ma.filled(synth.cluttered_sweep.zdr, np.nan)
    wf_sig = synth.clutter_mask & np.isfinite(z) & (z >= 20.0)

    assert float(np.nanmedian(tex.sd_z_db[wf_sig])) >= 5.0
    assert float(np.nanmedian(rho[wf_sig])) <= 0.90
    assert float(np.nanstd(zdr[wf_sig])) >= 1.5
    assert float(np.nanmedian(tex.sd_phi_deg[wf_sig])) >= 15.0


def test_exported_patch_shards_leakage_and_gpu_dataloader() -> None:
    patches_dir = ROOT / "data" / "processed" / "patches"
    if not (patches_dir / "attenuation_train.npz").exists():
        pytest.skip("Processed Day 3 shards not generated yet; run scripts/run_day3.py first.")

    # Verify strict volume_id disjointness across all exported shards
    att_sets = {}
    clut_sets = {}
    for split in ("train", "val", "test"):
        att_ds = AttenuationPatchDataset(patches_dir / f"attenuation_{split}.npz", augment_az_flip=(split == "train"))
        clut_ds = ClutterPatchDataset(patches_dir / f"clutter_{split}.npz", augment_az_flip=(split == "train"))
        assert len(att_ds) > 0
        assert len(clut_ds) > 0
        att_sets[split] = set(att_ds.volume_ids)
        clut_sets[split] = set(clut_ds.volume_ids)

        # Zero below-MDS leakage inside exported attenuation patch tensors
        valid = att_ds.inputs[:, 6] > 0.5
        invalid_broadcast = np.broadcast_to(~valid[:, None, :, :], att_ds.inputs.shape)
        assert bool(np.all(att_ds.inputs[invalid_broadcast] == 0.0))
        assert bool(np.all(np.isfinite(att_ds.inputs)))
        assert bool(np.all(np.isfinite(att_ds.targets)))
        assert bool(np.all(np.isfinite(clut_ds.inputs)))

    for sdict in (att_sets, clut_sets):
        assert sdict["train"].isdisjoint(sdict["val"])
        assert sdict["train"].isdisjoint(sdict["test"])
        assert sdict["val"].isdisjoint(sdict["test"])
        assert sdict["test"] == {"kfws_bowecho_2024", "kddc_supercell_2016"}

    # PyTorch DataLoader + RTX 5070 CUDA batch check
    train_att = AttenuationPatchDataset(patches_dir / "attenuation_train.npz", augment_az_flip=True)
    train_clut = ClutterPatchDataset(patches_dir / "clutter_train.npz", augment_az_flip=True)
    att_batch = next(iter(DataLoader(train_att, batch_size=4, shuffle=True)))
    clut_batch = next(iter(DataLoader(train_clut, batch_size=4, shuffle=True)))

    assert att_batch["inputs"].shape == (4, len(ATTENUATION_INPUT_CHANNELS), 64, CANONICAL_N_GATES)
    assert att_batch["targets"].shape == (4, 2, 64, CANONICAL_N_GATES)
    assert clut_batch["inputs"].shape == (4, len(CLUTTER_INPUT_CHANNELS), 64, 256)
    assert clut_batch["clutter_mask"].shape == (4, 64, 256)

    # Confirm monotonic range MDS curve is preserved under azimuth-flip augmentation
    mds = att_batch["mds_curve_dbz"][0].numpy()
    assert bool(np.all(np.diff(mds) >= 0.0))

    if torch.cuda.is_available():
        device = torch.device("cuda")
        x = att_batch["inputs"].to(device)
        net = torch.nn.Conv2d(len(ATTENUATION_INPUT_CHANNELS), 2, 3, padding=1).to(device)
        y = net(x)
        loss = torch.nn.functional.mse_loss(y, att_batch["targets"].to(device))
        loss.backward()
        assert bool(torch.isfinite(loss).item())
