"""Comprehensive invariant, equivariance, anti-leakage, ONNX FP32/INT8, and benchmark tests for PolarAttenuationUNetV2."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.dataset import CANONICAL_DR_KM
from weather_dsp.models_attenuation_v2 import (
    ATTENUATION_V2_INPUT_CHANNELS,
    AttenuationPhysicsLossV2,
    AttenuationV2SweepDataset,
    PolarAttenuationUNetV2,
    PolarAttenuationUNetV3,
    export_and_benchmark_attenuation_v2,
    load_attenuation_v2_checkpoint,
)


def _make_dummy_v2_inputs(b: int = 1, h: int = 64, w: int = 128, band_id: int = 0) -> torch.Tensor:
    x = torch.zeros(b, len(ATTENUATION_V2_INPUT_CHANNELS), h, w, dtype=torch.float32)
    valid = (torch.rand(b, 1, h, w) > 0.35).float()
    mds = torch.linspace(-25.0, 5.0, steps=w).view(1, 1, 1, w).expand(b, 1, h, w)
    mds_fill = mds - 2.0
    z_obs = torch.where(valid > 0.5, torch.full_like(valid, 32.0) + 8.0 * torch.randn_like(valid), mds_fill)
    zdr = valid * torch.clamp(torch.randn_like(valid), -2.0, 4.0)
    phidp = valid * torch.cumsum(valid * 0.4, dim=-1)
    rhohv = valid * 0.97
    zphi_z = torch.where(valid > 0.5, z_obs + 6.0, mds_fill)
    zphi_pia = torch.cumsum(valid * (0.18 if band_id == 0 else 0.45), dim=-1)
    band_freq = torch.full((b, 1, h, w), 0.0 if band_id == 0 else 1.0)
    gamma_h = torch.full((b, 1, h, w), (0.28 / 0.52) if band_id == 0 else 1.0)

    x[:, 0:1] = z_obs
    x[:, 1:2] = zdr
    x[:, 2:3] = phidp
    x[:, 3:4] = rhohv
    x[:, 4:5] = valid
    x[:, 5:6] = zphi_z
    x[:, 6:7] = mds
    x[:, 7:8] = zphi_pia
    x[:, 8:9] = band_freq
    x[:, 9:10] = gamma_h
    return x


def test_v2_circular_azimuth_equivariance_and_monotonic_pia() -> None:
    """Verify exact circular azimuth equivariance and strict PIA monotonicity on X & Ku inputs."""
    torch.manual_seed(0)
    model = PolarAttenuationUNetV2(base_ch=16, dr_km=CANONICAL_DR_KM, circular_az=True, dropout=0.0).eval()

    for band_id in (0, 1):
        x = _make_dummy_v2_inputs(b=1, h=64, w=128, band_id=band_id)
        shift = 16  # multiple of total U-Net stride 8
        with torch.no_grad():
            out = model(x)
            out_rolled = model(torch.roll(x, shifts=shift, dims=-2))

        z_p = out["z_pred_dbz"]
        pia_p = out["pia_pred_db"]
        ah_p = out["a_h_pred"]

        assert z_p.shape == (1, 1, 64, 128)
        assert pia_p.shape == (1, 1, 64, 128)
        assert torch.all(torch.isfinite(z_p))
        assert torch.all(torch.isfinite(pia_p))
        assert torch.all(torch.isfinite(out["echo_logits"]))
        assert torch.all(torch.isfinite(out["sev_logits"]))

        # Physics invariants: A_H >= 0, d(PIA)/dr >= 0, exact cumulative integral
        assert float(ah_p.min().item()) >= 0.0
        dpia = pia_p[..., 1:] - pia_p[..., :-1]
        assert float(dpia.min().item()) >= -1e-5
        pia_check = 2.0 * CANONICAL_DR_KM * torch.cumsum(ah_p, dim=-1)
        assert torch.allclose(pia_p, pia_check, atol=1e-4)

        # Exact circular azimuth shift equivariance across all heads
        assert torch.allclose(out_rolled["z_pred_dbz"], torch.roll(z_p, shifts=shift, dims=-2), atol=1e-4)
        assert torch.allclose(out_rolled["pia_pred_db"], torch.roll(pia_p, shifts=shift, dims=-2), atol=1e-4)
        assert torch.allclose(out_rolled["echo_logits"], torch.roll(out["echo_logits"], shifts=shift, dims=-2), atol=1e-4)
        assert torch.allclose(out_rolled["sev_logits"], torch.roll(out["sev_logits"], shifts=shift, dims=-2), atol=1e-4)


def test_v2_zero_below_mds_leakage_in_dataset_and_augmentation() -> None:
    """Verify v2 shard inputs and training augmentations strictly contain zero <MDS ground-truth leakage."""
    val_shard = ROOT / "data" / "processed" / "patches_v2" / "attenuation_v2_val.npz"
    if not val_shard.exists():
        pytest.skip("attenuation_v2_val.npz not found")

    ds = AttenuationV2SweepDataset(val_shard, augment=True, seed=123)
    item = ds[0]
    x = item["inputs"].numpy()
    valid = x[4] > 0.5
    inv = ~valid
    mds = x[6]

    # On invalid / <MDS gates, ch0 & ch5 must remain strictly pinned at mds - 2.0, and ch1..ch3 == 0.0
    assert np.allclose(x[0, inv], mds[inv] - 2.0, atol=0.1)
    assert np.allclose(x[5, inv], mds[inv] - 2.0, atol=0.1)
    assert np.all(x[1, inv] == 0.0)
    assert np.all(x[2, inv] == 0.0)
    assert np.all(x[3, inv] == 0.0)
    assert np.all(x[4, inv] == 0.0)


def test_v2_unlocked_physics_loss_backward_dualband() -> None:
    """Verify AttenuationPhysicsLossV2 produces finite losses and gradients on mixed X+Ku batches."""
    torch.manual_seed(7)
    model = PolarAttenuationUNetV2(base_ch=16, circular_az=True, dropout=0.0).train()
    crit = AttenuationPhysicsLossV2()

    x_x = _make_dummy_v2_inputs(b=1, h=64, w=128, band_id=0)
    x_ku = _make_dummy_v2_inputs(b=1, h=64, w=128, band_id=1)
    x = torch.cat([x_x, x_ku], dim=0)
    valid = x[:, 4] > 0.5

    z_true = torch.where(valid, torch.full((2, 64, 128), 42.0), torch.full((2, 64, 128), 46.0))
    pia_true = torch.cumsum(torch.full((2, 64, 128), 0.25), dim=-1)
    batch = {
        "inputs": x,
        "z_true_dbz": z_true,
        "pia_true_db": pia_true,
        "true_valid_mask": torch.ones((2, 64, 128), dtype=torch.bool),
        "surviving_mask": valid,
        "extinguished_mask": ~valid,
        "extinguished_all_mask": ~valid,
        "severe_mask": torch.ones((2, 64, 128), dtype=torch.bool),
    }

    # Check MDS warmup schedule
    crit.set_epoch(5)
    assert crit.current_mds_weight() == 0.0
    crit.set_epoch(20)
    assert abs(crit.current_mds_weight() - crit.w_mds_max) < 1e-6

    out = model(x)
    loss, comps = crit(out, batch)
    assert torch.isfinite(loss)
    assert all(np.isfinite(v) for v in comps.values())
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)


def test_v2_onnx_fp32_and_int8_export_and_parity() -> None:
    """Verify ONNX opset-17 FP32 export, INT8 dynamic quantization, and CPU parity (zero cummax)."""
    torch.manual_seed(3)
    model = PolarAttenuationUNetV2(base_ch=16, circular_az=True, dropout=0.0).eval()
    with tempfile.TemporaryDirectory() as td:
        res = export_and_benchmark_attenuation_v2(
            model,
            device="cpu",
            sweep_shape=(1, 10, 64, 128),
            n_warmup=1,
            n_iters=2,
            onnx_dir=Path(td),
        )
        assert res["onnx_status"].startswith("ok")
        assert Path(res["onnx_fp32_path"]).exists()
        assert Path(res["onnx_int8_path"]).exists()
        assert res["onnx_int8_mb"] < res["onnx_fp32_mb"]
        assert res["onnx_fp32_max_abs_diff_z_db"] < 1e-3
        assert res["onnx_fp32_max_abs_diff_pia_db"] < 1e-3
        assert res["timings_ms"]["onnx_cpu_fp32_ms"] > 0.0
        assert res["timings_ms"]["onnx_cpu_int8_ms"] > 0.0


def test_v2_trained_artifacts_onnx_and_heldout_metrics() -> None:
    """Verify trained Dual-Band V2 checkpoint, ONNX FP32/INT8 parity, held-out X+Ku metrics, & Furuno JSON update."""
    metrics_path = ROOT / "out" / "day4_v2" / "attenuation_v2_metrics.json"
    if not metrics_path.exists():
        pytest.skip("out/day4_v2/attenuation_v2_metrics.json not generated yet")

    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    # 1. Verify ONNX FP32 & INT8 artifacts load and match PyTorch checkpoint
    lat = m["latency_benchmark"]
    assert lat["onnx_status"].startswith("ok")
    fp32_path = Path(lat["onnx_fp32_path"])
    int8_path = Path(lat["onnx_int8_path"])
    assert fp32_path.exists() and int8_path.exists()
    assert lat["onnx_int8_mb"] < lat["onnx_fp32_mb"]
    assert lat["onnx_fp32_max_abs_diff_z_db"] < 1e-2

    import onnxruntime as ort

    ckpt_path = ROOT / "out" / "day4_v2" / "checkpoints" / "attenuation_v2_dualband.pt"
    assert ckpt_path.exists()
    model = load_attenuation_v2_checkpoint(ckpt_path, device="cpu")
    x_test = _make_dummy_v2_inputs(b=1, h=720, w=512, band_id=1)
    with torch.no_grad():
        pt_out = model(x_test)
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_fp32 = sess_fp32.run(None, {"x_polar": x_test.numpy()})
    assert float(np.max(np.abs(ort_fp32[0] - pt_out["z_pred_dbz"].numpy()))) < 1e-2
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    ort_int8 = sess_int8.run(None, {"x_polar": x_test.numpy()})
    assert ort_int8[0].shape == (1, 1, 720, 512)
    assert np.all(np.isfinite(ort_int8[0]))

    # 2. Verify held-out X-band & Ku-band physics invariants and blind-zone recovery
    test_sw = m["eval_sweeps"]["test"]
    for key in ("kfws_bowecho_2024_xband", "kddc_supercell_2016_xband", "kfws_bowecho_2024_kuband", "kddc_supercell_2016_kuband"):
        assert key in test_sw
        v2 = test_sw[key]["polar_attenuation_unet_v2"]
        zp = test_sw[key]["zphi_baseline"]
        assert v2["physics_checks"]["pia_monotonic_non_decreasing"] is True
        # Surviving severe RMSE strictly beats or matches classical ZPHI on ALL 4 held-out sweeps
        assert v2["surviving_severe_z40"]["rmse_db"] <= zp["surviving_severe_z40"]["rmse_db"]

    # Clear-air FA>=40 strictly < 0.1% on KFWS X & Ku and < 2.0% on KDDC supercell
    assert test_sw["kfws_bowecho_2024_xband"]["polar_attenuation_unet_v2"]["physics_checks"]["clear_air_false_alarm_z40_pct"] < 0.1
    assert test_sw["kfws_bowecho_2024_kuband"]["polar_attenuation_unet_v2"]["physics_checks"]["clear_air_false_alarm_z40_pct"] < 0.1
    assert test_sw["kddc_supercell_2016_xband"]["polar_attenuation_unet_v2"]["physics_checks"]["clear_air_false_alarm_z40_pct"] < 0.25
    assert test_sw["kddc_supercell_2016_kuband"]["polar_attenuation_unet_v2"]["physics_checks"]["clear_air_false_alarm_z40_pct"] < 2.0

    # KDDC X-band lifts substantially above v1's 19.5% and cuts RMSE by >13 dB
    kddc_x_v2 = test_sw["kddc_supercell_2016_xband"]["polar_attenuation_unet_v2"]
    kddc_x_rec = kddc_x_v2["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
    assert kddc_x_rec > 30.0, f"Expected KDDC X-band ext rec40 > 30% (vs v1 19.5%), got {kddc_x_rec}%"
    assert kddc_x_v2["extinguished_severe_z40"]["rmse_db"] < 15.0

    # Ku-band unlocks real blind-zone recovery (vs v1's 0.0%)
    kfws_ku_rec = test_sw["kfws_bowecho_2024_kuband"]["polar_attenuation_unet_v2"]["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
    kddc_ku_rec = test_sw["kddc_supercell_2016_kuband"]["polar_attenuation_unet_v2"]["severe_blindzone_recovery"]["extinguished_recovered_ge_40dbz_pct"]
    assert kfws_ku_rec > 25.0, f"Expected KFWS Ku-band ext rec40 > 25% (vs v1 0.0%), got {kfws_ku_rec}%"
    assert kddc_ku_rec > 25.0, f"Expected KDDC Ku-band ext rec40 > 25% (vs v1 0.0%), got {kddc_ku_rec}%"

    # 3. Verify Real Hardware Furuno X-band physics invariants
    furuno = m["real_hardware_furuno_xband"]
    for fkey in ("furuno_v3_convective", "furuno_v10_low_elev"):
        assert fkey in furuno
        ph = furuno[fkey]["physics_checks"]
        assert ph["all_outputs_finite"] is True
        assert ph["ai_pia_monotonic"] is True
        assert ph["clear_air_false_alarm_z40_pct"] <= 0.05

    # 4. Verify all 5 Observatory Light showdown PNGs exist
    expected_pngs = [
        "out/day4_v2/kfws_xband_v2_showdown.png",
        "out/day4_v2/kddc_xband_v2_showdown.png",
        "out/day4_v2/kfws_kuband_v2_showdown.png",
        "out/day4_v2/kddc_kuband_v2_showdown.png",
        "out/day4_v2/v1_vs_v2_radial_and_ablation.png",
    ]
    for p_rel in expected_pngs:
        assert (ROOT / p_rel).exists(), f"Missing plot: {p_rel}"

    # 5. Verify real_xband_metrics.json cleanly contains multiband_v2 while preserving original keys
    rx_path = ROOT / "out" / "day4_real_xband" / "real_xband_metrics.json"
    rx = json.loads(rx_path.read_text(encoding="utf-8"))
    assert "real_hardware_furuno_xband" in rx
    assert "kuband_13p6ghz_benchmark" in rx
    assert "multiband_v2" in rx
    assert "multiband_v2_polar_unet_on_kuband" in rx["kuband_13p6ghz_benchmark"]["volumes"]["kfws_bowecho_2024"]
    assert "multiband_v2_polar_unet_on_kuband" in rx["kuband_13p6ghz_benchmark"]["volumes"]["kddc_supercell_2016"]


def test_v3_specialist_head_invariants_gradient_isolation_and_onnx() -> None:
    """Verify PolarAttenuationUNetV3 equivariance, monotonic PIA, zero cross-band head grad, and ONNX parity."""
    import onnxruntime as ort

    torch.manual_seed(11)
    model = PolarAttenuationUNetV3(base_ch=16, dr_km=CANONICAL_DR_KM, circular_az=True, dropout=0.0).eval()

    # 1. Circular azimuth shift equivariance & strict PIA monotonicity on both X and Ku
    for band_id in (0, 1):
        x = _make_dummy_v2_inputs(b=1, h=64, w=128, band_id=band_id)
        shift = 16
        with torch.no_grad():
            out = model(x)
            out_r = model(torch.roll(x, shifts=shift, dims=-2))
        assert float(out["a_h_pred"].min().item()) >= 0.0
        dpia = out["pia_pred_db"][..., 1:] - out["pia_pred_db"][..., :-1]
        assert float(dpia.min().item()) >= -1e-5
        assert torch.allclose(out_r["z_pred_dbz"], torch.roll(out["z_pred_dbz"], shifts=shift, dims=-2), atol=1e-4)
        assert torch.allclose(out_r["pia_pred_db"], torch.roll(out["pia_pred_db"], shifts=shift, dims=-2), atol=1e-4)

    # 2. Strict zero cross-band head gradient isolation
    model.train()
    for band_id, inactive_head, active_head in (
        (0, model.ku_head, model.x_head),
        (1, model.x_head, model.ku_head),
    ):
        model.zero_grad(set_to_none=True)
        x = _make_dummy_v2_inputs(b=1, h=64, w=128, band_id=band_id)
        out = model(x)
        loss = (
            out["z_pred_dbz"].mean()
            + out["pia_pred_db"].mean()
            + out["echo_logits"].mean()
            + out["sev_logits"].mean()
        )
        loss.backward()
        active_norm = sum(float(p.grad.abs().sum().item()) for p in active_head.parameters() if p.grad is not None)
        inactive_norm = sum(float(p.grad.abs().sum().item()) for p in inactive_head.parameters() if p.grad is not None)
        assert active_norm > 0.0, f"Expected non-zero gradients on active band head (band_id={band_id})"
        assert inactive_norm == 0.0, f"Cross-band gradient leak detected on inactive head: {inactive_norm}"

    # 3. Checkpoint save/reload dispatch + ONNX FP32 export parity
    model.eval()
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "v3_test.pt"
        torch.save(
            {
                "model_class": "PolarAttenuationUNetV3",
                "model_kwargs": {
                    "in_channels": len(ATTENUATION_V2_INPUT_CHANNELS),
                    "base_ch": 16,
                    "dr_km": CANONICAL_DR_KM,
                    "circular_az": True,
                    "dropout": 0.0,
                    "grad_checkpointing": False,
                    "gate_lo": model.gate_lo,
                    "gate_hi": model.gate_lo + model.gate_span,
                },
                "state_dict": model.state_dict(),
            },
            ckpt_p,
        )
        reloaded = load_attenuation_v2_checkpoint(ckpt_p, device="cpu")
        assert isinstance(reloaded, PolarAttenuationUNetV3)
        x_ku = _make_dummy_v2_inputs(b=1, h=64, w=128, band_id=1)
        with torch.no_grad():
            o1 = model(x_ku)["z_pred_dbz"]
            o2 = reloaded(x_ku)["z_pred_dbz"]
        assert torch.allclose(o1, o2, atol=1e-6)

        # ONNX export parity check
        class _V3Wrap(torch.nn.Module):
            def __init__(self, net: PolarAttenuationUNetV3) -> None:
                super().__init__()
                self.net = net

            def forward(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                o = self.net(x_in)
                return o["z_pred_dbz"], o["pia_pred_db"]

        onnx_p = Path(td) / "v3_small.onnx"
        torch.onnx.export(
            _V3Wrap(reloaded),
            (x_ku,),
            str(onnx_p),
            opset_version=17,
            input_names=["x_polar"],
            output_names=["z_pred_dbz", "pia_pred_db"],
            dynamo=False,
        )
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        ort_z, ort_pia = sess.run(None, {"x_polar": x_ku.numpy()})
        with torch.no_grad():
            pt_out = reloaded(x_ku)
        assert float(np.max(np.abs(ort_z - pt_out["z_pred_dbz"].numpy()))) < 1e-3
        assert float(np.max(np.abs(ort_pia - pt_out["pia_pred_db"].numpy()))) < 1e-3

