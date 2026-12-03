"""Day 4 physics-constrained neural model invariant, equivariance, and benchmark tests."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.clutter_baselines import evaluate_kddc_clutter_baseline
from weather_dsp.dataset import (
    ATTENUATION_INPUT_CHANNELS,
    CANONICAL_DR_KM,
    CANONICAL_N_GATES,
    CANONICAL_N_RAYS,
    CLUTTER_INPUT_CHANNELS,
    AttenuationSimConfig,
    build_attenuation_sweep_sample,
    load_standardized_sweep,
)
from weather_dsp.models_attenuation import (
    AttenuationPhysicsLoss,
    PolarAttenuationUNet,
    evaluate_attenuation_sweep_physics,
    load_attenuation_checkpoint,
    predict_attenuation_sweep,
)
from weather_dsp.models_clutter import (
    ClutterExcisionLoss,
    PolarClutterUNet,
    load_clutter_checkpoint,
    predict_clutter_sweep,
)


def test_attenuation_unet_physics_invariants_and_circular_equivariance() -> None:
    torch.manual_seed(0)
    model = PolarAttenuationUNet(
        in_channels=len(ATTENUATION_INPUT_CHANNELS),
        base_ch=16,
        dr_km=CANONICAL_DR_KM,
        circular_az=True,
        dropout=0.0,
    ).eval()

    x = torch.rand(1, len(ATTENUATION_INPUT_CHANNELS), 64, 128)
    x[:, 6:7] = (x[:, 6:7] > 0.3).float()
    x[:, :6] *= x[:, 6:7]

    with torch.no_grad():
        out = model(x)
        # Shift by multiple of U-Net total stride (8) to verify exact circular azimuth equivariance
        shift = 16
        x_rolled = torch.roll(x, shifts=shift, dims=-2)
        out_rolled = model(x_rolled)

    z_p = out["z_pred_dbz"]
    pia_p = out["pia_pred_db"]
    ah_p = out["a_h_pred"]

    assert z_p.shape == (1, 1, 64, 128)
    assert pia_p.shape == (1, 1, 64, 128)
    assert torch.all(torch.isfinite(z_p))
    assert torch.all(torch.isfinite(pia_p))

    # Physics invariant 1: A_H >= 0 everywhere
    assert float(ah_p.min().item()) >= 0.0
    # Physics invariant 2: PIA_H monotonically non-decreasing along range
    dpia = pia_p[..., 1:] - pia_p[..., :-1]
    assert float(dpia.min().item()) >= -1e-5
    # Physics invariant 3: exact cumulative integral PIA_H = 2 * dr * cumsum(A_H)
    pia_check = 2.0 * CANONICAL_DR_KM * torch.cumsum(ah_p, dim=-1)
    assert torch.allclose(pia_p, pia_check, atol=1e-4)

    # Exact circular azimuth equivariance
    z_expected = torch.roll(z_p, shifts=shift, dims=-2)
    pia_expected = torch.roll(pia_p, shifts=shift, dims=-2)
    assert torch.allclose(out_rolled["z_pred_dbz"], z_expected, atol=1e-4)
    assert torch.allclose(out_rolled["pia_pred_db"], pia_expected, atol=1e-4)


def test_attenuation_physics_loss_backward_finite() -> None:
    torch.manual_seed(1)
    model = PolarAttenuationUNet(base_ch=16, circular_az=True, dropout=0.0)
    crit = AttenuationPhysicsLoss()

    b, h, w = 2, 32, 128
    x = torch.rand(b, 7, h, w)
    valid = x[:, 6] > 0.4
    x[:, 6] = valid.float()
    x[:, :6] *= valid.unsqueeze(1).float()

    z_true = torch.where(valid, torch.full((b, h, w), 42.0), torch.full((b, h, w), 45.0))
    pia_true = torch.cumsum(torch.full((b, h, w), 0.2), dim=-1)
    batch = {
        "inputs": x,
        "targets": torch.stack([z_true, pia_true], dim=1),
        "true_valid_mask": torch.ones((b, h, w), dtype=torch.bool),
        "surviving_mask": valid,
        "extinguished_mask": ~valid,
        "severe_mask": torch.ones((b, h, w), dtype=torch.bool),
        "mds_curve_dbz": torch.linspace(-25.0, 5.0, steps=w),
    }

    out = model(x, mds_curve_dbz=batch["mds_curve_dbz"])
    loss, comps = crit(out, batch)
    assert torch.isfinite(loss)
    assert all(np.isfinite(v) for v in comps.values())
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)


def test_clutter_unet_equivariance_and_loss_backward() -> None:
    torch.manual_seed(2)
    model = PolarClutterUNet(
        in_channels=len(CLUTTER_INPUT_CHANNELS),
        base_ch=16,
        circular_az=True,
        dropout=0.0,
    ).eval()

    b, h, w = 1, 64, 128
    x = torch.rand(b, len(CLUTTER_INPUT_CHANNELS), h, w)
    x[:, 9:10] = (x[:, 9:10] > 0.25).float()
    x[:, :9] *= x[:, 9:10]

    with torch.no_grad():
        out = model(x)
        out_r = model(torch.roll(x, shifts=16, dims=-2))

    assert out["clutter_logits"].shape == (1, 1, h, w)
    assert out["z_inpaint_dbz"].shape == (1, 1, h, w)
    assert torch.allclose(out_r["clutter_logits"], torch.roll(out["clutter_logits"], shifts=16, dims=-2), atol=1e-4)

    model.train()
    crit = ClutterExcisionLoss()
    clut = torch.zeros((b, h, w), dtype=torch.bool)
    clut[:, 10:18, 20:30] = True
    emb = torch.zeros((b, h, w), dtype=torch.bool)
    emb[:, 12:16, 22:28] = True
    tds = torch.zeros((b, h, w), dtype=torch.bool)
    tds[:, 40:48, 50:60] = True
    batch = {
        "inputs": x,
        "clutter_mask": clut,
        "embedded_clutter_mask": emb,
        "supervision_mask": torch.ones((b, h, w), dtype=torch.bool),
        "storm_tds_mask": tds,
        "z_clean_dbz": torch.full((b, h, w), 35.0),
        "z_clean_valid_mask": torch.ones((b, h, w), dtype=torch.bool),
    }
    loss, comps = crit(model(x), batch)
    assert torch.isfinite(loss)
    assert all(np.isfinite(v) for v in comps.values())
    loss.backward()


def test_trained_day4_checkpoints_beat_classical_baselines_on_heldout_sweeps() -> None:
    att_ckpt = ROOT / "out" / "day4" / "checkpoints" / "attenuation_polar_unet.pt"
    clut_ckpt = ROOT / "out" / "day4" / "checkpoints" / "clutter_polar_unet.pt"
    if not (att_ckpt.exists() and clut_ckpt.exists()):
        pytest.skip("Day 4 checkpoints not yet trained; run train_attenuation.py and train_clutter.py first.")

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Held-out KFWS attenuation recovery check
    kfws = load_standardized_sweep(ROOT / "data" / "processed" / "sweeps" / "test" / "kfws_bowecho_2024.npz")
    assert kfws.reflectivity.shape == (CANONICAL_N_RAYS, CANONICAL_N_GATES)
    att_sample = build_attenuation_sweep_sample(
        kfws, volume_id="kfws_bowecho_2024", split="test", sim_cfg=AttenuationSimConfig(seed=42)
    )
    att_model = load_attenuation_checkpoint(att_ckpt, device=dev)
    att_preds = predict_attenuation_sweep(att_model, att_sample, device=dev)
    att_eval = evaluate_attenuation_sweep_physics(att_preds, att_sample, kfws.range_km, lim_km=120.0)

    assert att_eval["physics_checks"]["pia_monotonic_non_decreasing"] is True
    assert att_eval["physics_checks"]["mds_inequality_compliant_pct"] >= 85.0
    assert att_eval["surviving_severe_z40"]["rmse_db"] <= 1.60
    assert att_eval["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"] >= 35.0
    assert att_eval["physics_checks"]["clear_air_false_alarm_z40_pct"] <= 1.0

    # 2. Held-out KDDC real 5-wind-farm vs. supercell TDS clutter check
    kddc = load_standardized_sweep(ROOT / "data" / "processed" / "sweeps" / "test" / "kddc_supercell_2016.npz")
    clut_model = load_clutter_checkpoint(clut_ckpt, device=dev)
    clut_res, _ = predict_clutter_sweep(clut_model, kddc, threshold=0.50, device=dev)
    kddc_eval = evaluate_kddc_clutter_baseline(kddc, clut_res, lim_km=100.0)

    # Must strongly beat classical fuzzy CMD's 29.9% TDS carveout while keeping high wind-farm recall
    assert kddc_eval["wind_farms_overall"]["excised_recall_pct"] >= 85.0
    assert kddc_eval["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"] <= 10.0
