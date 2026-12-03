"""Verification suite for v2 Multi-Band (X+Ku) Attenuation & KDDC-Calibrated Clutter datasets.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) so it never contends with GPU training jobs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_v2_dataset import (
    ATTENUATION_V2_INPUT_CHANNELS,
    BAND_SPECS,
    CLUTTER_V2_INPUT_CHANNELS,
    KU_BAND_GAMMA_H_NOMINAL,
    X_BAND_GAMMA_H_NOMINAL,
    build_attenuation_v2_inputs_from_obs,
    build_attenuation_v2_sweep_record,
    build_clutter_v2_features_from_sweep,
    build_v2_catalog,
    canonical_multiband_attenuation_config,
    synthesize_wind_farm_clutter_v2,
    verify_v2_catalog_disjointness,
)
from weather_dsp.attenuation_baselines import simulate_xband_with_noisy_phidp
from weather_dsp.clutter_baselines import (
    FuzzyClutterConfig,
    extract_dualpol_textures,
    run_fuzzy_clutter_excision,
)
from weather_dsp.dataset import (
    CANONICAL_DR_KM,
    CANONICAL_N_GATES,
    CANONICAL_N_RAYS,
    CANONICAL_R0_KM,
    load_standardized_sweep,
)

SWEEPS_DIR = ROOT / "data" / "processed" / "sweeps"
PATCHES_V2_DIR = ROOT / "data" / "processed" / "patches_v2"


def test_v2_catalog_disjointness_and_21_sweeps() -> None:
    catalog = build_v2_catalog()
    verify_v2_catalog_disjointness(catalog)
    assert len(catalog) == 21

    train_vols = [v for v in catalog if v.split == "train"]
    val_vols = [v for v in catalog if v.split == "val"]
    test_vols = [v for v in catalog if v.split == "test"]

    assert len(train_vols) == 17
    assert len(val_vols) == 2
    assert len(test_vols) == 2

    train_sites = {v.site for v in train_vols}
    val_sites = {v.site for v in val_vols}
    test_sites = {v.site for v in test_vols}
    assert len(train_sites | val_sites | test_sites) == 21
    assert train_sites.isdisjoint(val_sites)
    assert train_sites.isdisjoint(test_sites)
    assert val_sites.isdisjoint(test_sites)

    train_dates = {v.event_date for v in train_vols}
    val_dates = {v.event_date for v in val_vols}
    test_dates = {v.event_date for v in test_vols}
    assert train_dates.isdisjoint(val_dates)
    assert train_dates.isdisjoint(test_dates)
    assert val_dates.isdisjoint(test_dates)

    assert {v.volume_id for v in val_vols} == {"klsx_quadstate_2021", "klbb_matador_2023"}
    assert {v.volume_id for v in test_vols} == {"kfws_bowecho_2024", "kddc_supercell_2016"}

    # Verify all 10 expansion volumes from v2_expansion_catalog.json are in train
    exp_json = json.loads((ROOT / "data" / "processed" / "v2_expansion_catalog.json").read_text())
    exp_ids = {v["volume_id"] for v in exp_json["volumes"]}
    assert len(exp_ids) == 10
    assert exp_ids.issubset({v.volume_id for v in train_vols})


@pytest.mark.parametrize("band_id", [0, 1])
def test_attenuation_v2_counterfactual_zero_leakage(band_id: int) -> None:
    """Prove mathematically that mutating hidden <MDS ground truth cannot alter any input channel 0..9."""
    sweep = load_standardized_sweep(SWEEPS_DIR / "test" / "kfws_bowecho_2024.npz")
    band, gamma_nom = BAND_SPECS[band_id]
    cfg = canonical_multiband_attenuation_config(band_id=band_id, seed=42 if band_id == 0 else 142)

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
    z_mask = np.ma.getmaskarray(att.z_obs_dbz)
    rho_obs = np.ma.masked_array(
        np.ma.filled(sweep.rho_hv, np.nan),
        mask=z_mask | np.ma.getmaskarray(sweep.rho_hv),
    )

    inputs_a, _ = build_attenuation_v2_inputs_from_obs(
        z_obs_dbz=att.z_obs_dbz,
        zdr_obs_db=att.zdr_obs_db,
        phi_dp_obs_deg=x_obs.phi_dp_obs_deg,
        rho_hv_obs=rho_obs,
        range_km=sweep.range_km,
        band=band,
        gamma_h_nominal=gamma_nom,
    )

    # Corrupt all masked/extinguished (<MDS) payload entries behind the mask with extreme values
    def _corrupt_masked(ma: np.ma.MaskedArray, val: float) -> np.ma.MaskedArray:
        m = np.ma.getmaskarray(ma).copy()
        d = np.ma.filled(ma, val).astype(np.float64)
        d[m] = val
        return np.ma.masked_array(d, mask=m)

    inputs_b, _ = build_attenuation_v2_inputs_from_obs(
        z_obs_dbz=_corrupt_masked(att.z_obs_dbz, 75.0),
        zdr_obs_db=_corrupt_masked(att.zdr_obs_db, -7.5),
        phi_dp_obs_deg=_corrupt_masked(x_obs.phi_dp_obs_deg, 355.0),
        rho_hv_obs=_corrupt_masked(rho_obs, 0.15),
        range_km=sweep.range_km,
        band=band,
        gamma_h_nominal=gamma_nom,
    )

    # Bit-for-bit invariance proves ZERO <MDS leakage on every channel 0..9
    assert inputs_a.shape == (10, CANONICAL_N_RAYS, CANONICAL_N_GATES)
    assert np.all(np.isfinite(inputs_a))
    assert np.array_equal(inputs_a, inputs_b), f"Leakage detected on band_id={band_id}!"

    # Explicit per-channel invariants
    valid = inputs_a[4] > 0.5
    inv = ~valid
    mds = inputs_a[6]
    assert np.allclose(inputs_a[0, inv], mds[inv] - 2.0, atol=1e-5)
    assert np.all(inputs_a[1, inv] == 0.0)
    assert np.all(inputs_a[2, inv] == 0.0)
    assert np.all(inputs_a[3, inv] == 0.0)
    assert np.all(inputs_a[4, inv] == 0.0)
    assert np.allclose(inputs_a[5, inv], mds[inv] - 2.0, atol=1e-5)
    # Channel 7 (zphi_prior_pia_db): strictly non-negative, monotonic non-decreasing, zero delta on invalid gates
    pia_prior = inputs_a[7]
    assert np.all(pia_prior >= 0.0)
    dpia = np.diff(pia_prior, axis=1)
    assert np.all(dpia >= -1e-5)
    assert np.allclose(dpia[inv[:, 1:]], 0.0, atol=1e-5)
    # Channels 8 & 9: band metadata constants
    expected_freq_norm = 0.0 if band_id == 0 else 1.0
    expected_gamma_norm = (X_BAND_GAMMA_H_NOMINAL if band_id == 0 else KU_BAND_GAMMA_H_NOMINAL) / 0.52
    assert np.allclose(inputs_a[8], expected_freq_norm, atol=1e-5)
    assert np.allclose(inputs_a[9], expected_gamma_norm, atol=1e-5)


def test_attenuation_v2_ku_band_stronger_than_x_band() -> None:
    sweep = load_standardized_sweep(SWEEPS_DIR / "test" / "kfws_bowecho_2024.npz")
    rec_x = build_attenuation_v2_sweep_record(
        sweep, "kfws_bowecho_2024", band_id=0, sim_cfg=canonical_multiband_attenuation_config(0, 42)
    )
    rec_ku = build_attenuation_v2_sweep_record(
        sweep, "kfws_bowecho_2024", band_id=1, sim_cfg=canonical_multiband_attenuation_config(1, 142)
    )

    assert int(np.sum(rec_ku.extinguished_mask & rec_ku.severe_mask)) > int(
        np.sum(rec_x.extinguished_mask & rec_x.severe_mask)
    )
    assert float(np.mean(rec_ku.pia_true_db.astype(np.float32))) > 1.8 * float(
        np.mean(rec_x.pia_true_db.astype(np.float32))
    )
    # Meteorological extinguished mask must strictly require true Z >= 15 dBZ and invalid obs
    for rec in (rec_x, rec_ku):
        valid = rec.inputs[4] > 0.5
        assert np.all(~valid[rec.extinguished_mask])
        assert np.all(rec.z_true_dbz[rec.extinguished_mask] >= 15.0)


def test_clutter_v2_kddc_calibration_and_supervision() -> None:
    """Verify synthetic v2 wind farms match real KDDC WF1-WF5 feature ranges and preserve TDS."""
    z_all, rho_all, av_all, sdz_all, sdzdr_all, sdphi_all, cmd_all = [], [], [], [], [], [], []
    rho_emb, sdz_emb = [], []

    for idx, name in enumerate(("ktlx_moore_2013", "kdmx_derecho_2020", "kvnx_ok_2019", "kdvn_outbreak_2023")):
        sw = load_standardized_sweep(SWEEPS_DIR / "train" / f"{name}.npz")
        synth = synthesize_wind_farm_clutter_v2(sw, n_farms=7, embedded_fraction=0.45, seed=700 + idx)

        # Clean supervision invariants
        assert bool(np.all(synth.supervision_mask[synth.clutter_mask]))
        if np.any(synth.storm_tds_mask):
            assert bool(np.all(synth.supervision_mask[synth.storm_tds_mask]))
            assert not bool(np.any(synth.clutter_mask[synth.storm_tds_mask]))

        # Pre-existing real Plains wind farms (CMD >= 0.65 & sdZ >= 7.0) must be excluded from supervision
        clean_tex = extract_dualpol_textures(sw)
        clean_fuz = run_fuzzy_clutter_excision(sw, config=FuzzyClutterConfig(score_threshold=0.45), textures=clean_tex)
        pre_wf = (
            (~np.ma.getmaskarray(sw.reflectivity))
            & (~synth.clutter_mask)
            & np.isfinite(clean_fuz.clutter_score)
            & (clean_fuz.clutter_score >= 0.65)
            & np.isfinite(clean_tex.sd_z_db)
            & (clean_tex.sd_z_db >= 7.0)
        )
        if np.any(pre_wf):
            assert not bool(np.any(synth.supervision_mask[pre_wf]))

        tex = extract_dualpol_textures(synth.cluttered_sweep)
        fuz = run_fuzzy_clutter_excision(
            synth.cluttered_sweep, config=FuzzyClutterConfig(score_threshold=0.45), textures=tex
        )
        z = np.ma.filled(synth.cluttered_sweep.reflectivity, np.nan).astype(np.float64)
        rho = np.ma.filled(synth.cluttered_sweep.rho_hv, np.nan).astype(np.float64)
        av = np.abs(np.ma.filled(synth.cluttered_sweep.velocity, np.nan).astype(np.float64))
        cmd = fuz.clutter_score

        m = synth.clutter_mask & np.isfinite(z) & (z >= 25.0)
        me = synth.embedded_clutter_mask & np.isfinite(z) & (z >= 25.0)
        z_all.append(z[m])
        rho_all.append(rho[m])
        av_all.append(av[m])
        sdz_all.append(tex.sd_z_db[m])
        sdzdr_all.append(tex.sd_zdr_db[m])
        sdphi_all.append(tex.sd_phi_deg[m])
        cmd_all.append(cmd[m])
        if np.any(me):
            rho_emb.append(rho[me])
            sdz_emb.append(tex.sd_z_db[me])

    z_c = np.concatenate(z_all)
    rho_c = np.concatenate(rho_all)
    av_c = np.concatenate(av_all)
    av_c = av_c[np.isfinite(av_c)]
    sdz_c = np.concatenate(sdz_all)
    sdzdr_c = np.concatenate(sdzdr_all)
    sdphi_c = np.concatenate(sdphi_all)
    cmd_c = np.concatenate(cmd_all)
    rho_e = np.concatenate(rho_emb)
    sdz_e = np.concatenate(sdz_emb)

    # 1. High-rho_hv realism (real KDDC: WF1/2 33-35% >=0.90, WF5 embedded 58.6% >=0.90)
    assert float(np.nanmax(rho_c)) >= 0.96
    assert 0.20 <= float(np.nanmean(rho_c >= 0.90)) <= 0.60
    assert 0.30 <= float(np.nanmean(rho_e >= 0.90)) <= 0.75

    # 2. GMAP blade-tip Doppler |v| (real KDDC: med 2.0-7.5, p90 10.5-25.2 m/s)
    assert 3.5 <= float(np.median(av_c)) <= 9.5
    assert 15.0 <= float(np.percentile(av_c, 90)) <= 26.5

    # 3. Beam-oversampled sdPhi & CMD (real KDDC: sdPhi 26-47 deg, CMD 0.61-0.81, sdZDR 2.3-2.9 dB)
    assert 15.0 <= float(np.nanmedian(sdphi_c)) <= 45.0
    assert 0.50 <= float(np.nanmedian(cmd_c)) <= 0.85
    assert 1.8 <= float(np.nanmedian(sdzdr_c)) <= 3.5

    # 4. Embedded sdZ & peak Z (real KDDC WF5 embedded sdZ = 11.5 dB, peaks up to 67.5 dBZ)
    assert float(np.nanmax(z_c)) >= 63.0
    assert 8.5 <= float(np.nanmedian(sdz_e)) <= 15.0
    assert 8.5 <= float(np.nanmedian(sdz_c)) <= 15.0

    # 12-channel geometry check
    feats12 = build_clutter_v2_features_from_sweep(synth.cluttered_sweep)
    assert feats12.shape == (12, CANONICAL_N_RAYS, CANONICAL_N_GATES)
    assert np.all(np.isfinite(feats12))
    r_km = CANONICAL_R0_KM + CANONICAL_DR_KM * np.arange(CANONICAL_N_GATES, dtype=np.float32)
    assert np.allclose(feats12[10, 0], r_km / 130.0, atol=1e-4)
    assert np.allclose(feats12[11, 0], (r_km * np.pi / 360.0) / 1.2, atol=1e-4)


def test_exported_v2_shards_integrity_disjointness_and_zero_leakage() -> None:
    """Validate all 6 exported NPZ shards + manifest_v2.json in data/processed/patches_v2/."""
    manifest_path = PATCHES_V2_DIR / "manifest_v2.json"
    if not manifest_path.exists():
        pytest.skip("v2 shards not built yet; run scripts/build_v2_dataset.py first.")

    manifest = json.loads(manifest_path.read_text())
    assert manifest["version"] == "v2"
    assert len(manifest["splits"]["train"]) == 17
    assert manifest["splits"]["val"] == ["klsx_quadstate_2021", "klbb_matador_2023"]
    assert manifest["splits"]["test"] == ["kfws_bowecho_2024", "kddc_supercell_2016"]

    # --- Attenuation v2 shards ---
    att_vol_sets: dict[str, set[str]] = {}
    expected_att_counts = {"train": (85, 51, 34), "val": (4, 2, 2), "test": (4, 2, 2)}
    for split, (n_tot, n_x, n_ku) in expected_att_counts.items():
        path = PATCHES_V2_DIR / f"attenuation_v2_{split}.npz"
        assert path.exists(), f"Missing {path}"
        with np.load(path, allow_pickle=False) as d:
            x = d["inputs"]
            z_true = d["z_true_dbz"]
            pia_true = d["pia_true_db"]
            ext_m = d["extinguished_mask"]
            tv_m = d["true_valid_mask"]
            band_id = d["band_id"]
            vol_idx = d["volume_idx"]
            vol_names = [str(v) for v in d["volume_names"]]
            ch_names = tuple(str(c) for c in d["channel_names"])

            assert ch_names == ATTENUATION_V2_INPUT_CHANNELS
            assert x.shape == (n_tot, 10, CANONICAL_N_RAYS, CANONICAL_N_GATES)
            assert x.dtype == np.float16
            assert z_true.shape == (n_tot, CANONICAL_N_RAYS, CANONICAL_N_GATES)
            assert pia_true.shape == (n_tot, CANONICAL_N_RAYS, CANONICAL_N_GATES)
            assert int(np.sum(band_id == 0)) == n_x
            assert int(np.sum(band_id == 1)) == n_ku
            assert int(vol_idx.min()) >= 0 and int(vol_idx.max()) < len(vol_names)
            att_vol_sets[split] = set(vol_names)

            assert bool(np.all(np.isfinite(x)))
            assert bool(np.all(np.isfinite(z_true)))
            assert bool(np.all(np.isfinite(pia_true)))

            # Verify zero <MDS leakage on EVERY sample and EVERY channel 0..9
            valid = x[:, 4] > 0.5
            inv = ~valid
            mds = x[:, 6].astype(np.float32)
            assert float(np.max(np.abs(x[:, 0].astype(np.float32)[inv] - (mds[inv] - 2.0)))) <= 0.05
            assert bool(np.all(x[:, 1][inv] == 0.0))
            assert bool(np.all(x[:, 2][inv] == 0.0))
            assert bool(np.all(x[:, 3][inv] == 0.0))
            assert bool(np.all(x[:, 4][inv] == 0.0))
            assert float(np.max(np.abs(x[:, 5].astype(np.float32)[inv] - (mds[inv] - 2.0)))) <= 0.05

            # Channel 7: strictly causal cumulative ZPHI PIA -> flat across invalid gates, >= 0
            pia_p = x[:, 7].astype(np.float32)
            assert float(np.min(pia_p)) >= 0.0
            dpia = np.diff(pia_p, axis=2)
            assert float(np.max(np.abs(dpia[inv[:, :, 1:]]))) <= 0.15

            # Channels 8 & 9 match band_id
            for i in range(n_tot):
                exp_f = 0.0 if int(band_id[i]) == 0 else 1.0
                exp_g = (X_BAND_GAMMA_H_NOMINAL if int(band_id[i]) == 0 else KU_BAND_GAMMA_H_NOMINAL) / 0.52
                assert np.allclose(x[i, 8].astype(np.float32), exp_f, atol=2e-3)
                assert np.allclose(x[i, 9].astype(np.float32), exp_g, atol=2e-3)

            # Extinguished mask strictly meteorological (Z_true >= 15 & below MDS)
            assert bool(np.all(inv[ext_m]))
            assert bool(np.all(tv_m[ext_m]))
            assert bool(np.all(z_true[ext_m] >= 15.0))

    assert att_vol_sets["train"].isdisjoint(att_vol_sets["val"])
    assert att_vol_sets["train"].isdisjoint(att_vol_sets["test"])
    assert att_vol_sets["val"].isdisjoint(att_vol_sets["test"])
    assert len(att_vol_sets["train"]) == 17
    assert att_vol_sets["test"] == {"kfws_bowecho_2024", "kddc_supercell_2016"}

    # --- Clutter v2 shards ---
    clut_vol_sets: dict[str, set[str]] = {}
    r_full = CANONICAL_R0_KM + CANONICAL_DR_KM * np.arange(CANONICAL_N_GATES, dtype=np.float32)
    for split in ("train", "val", "test"):
        path = PATCHES_V2_DIR / f"clutter_v2_{split}.npz"
        assert path.exists(), f"Missing {path}"
        with np.load(path, allow_pickle=False) as d:
            x = d["inputs"]
            cm = d["clutter_mask"]
            em = d["embedded_clutter_mask"]
            sm = d["supervision_mask"]
            tds = d["storm_tds_mask"]
            rng_start = d["rng_start"]
            vol_names = [str(v) for v in d["volume_names"]]
            ch_names = tuple(str(c) for c in d["channel_names"])

            assert ch_names == CLUTTER_V2_INPUT_CHANNELS
            assert x.ndim == 4 and x.shape[1:] == (12, 128, 256)
            assert x.dtype == np.float16
            assert bool(np.all(np.isfinite(x)))
            if split == "train":
                assert 550 <= x.shape[0] <= 850
            else:
                assert x.shape[0] == 36

            clut_vol_sets[split] = set(vol_names)

            # Channels 0..9 strictly zero where valid_mask (ch 9) == 0
            valid = x[:, 9] > 0.5
            inv_10 = np.broadcast_to((~valid)[:, None, :, :], (x.shape[0], 10, 128, 256))
            assert bool(np.all(x[:, :10][inv_10] == 0.0))

            # Channels 10 & 11 match exact polar range & az-width geometry for each patch's rng_start
            for i in range(min(x.shape[0], 40)):
                r0 = int(rng_start[i])
                r_slice = r_full[r0 : r0 + 256]
                assert np.allclose(x[i, 10, 0].astype(np.float32), r_slice / 130.0, atol=2e-3)
                assert np.allclose(x[i, 11, 0].astype(np.float32), (r_slice * np.pi / 360.0) / 1.2, atol=2e-3)

            # Supervision invariants across entire shard
            assert bool(np.all(sm[cm]))
            assert bool(np.all(cm[em]))
            if np.any(tds):
                assert bool(np.all(sm[tds]))
                assert not bool(np.any(cm[tds]))

    assert clut_vol_sets["train"].isdisjoint(clut_vol_sets["val"])
    assert clut_vol_sets["train"].isdisjoint(clut_vol_sets["test"])
    assert clut_vol_sets["val"].isdisjoint(clut_vol_sets["test"])
    assert len(clut_vol_sets["train"]) == 17
    assert clut_vol_sets["test"] == {"kfws_bowecho_2024", "kddc_supercell_2016"}
