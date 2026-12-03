"""End-to-End WeatherRadarDSPPipeline, Specialist v1 ONNX FP32/INT8, & Coupled KDDC Cascade Tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from weather_dsp.attenuation_baselines import simulate_xband_with_noisy_phidp
from weather_dsp.clutter_baselines import (
    KDDC_STORM_ROIS,
    KDDC_WIND_FARM_ROIS,
    evaluate_kddc_clutter_baseline,
)
from weather_dsp.dataset import (
    CANONICAL_N_GATES,
    CANONICAL_N_RAYS,
    AttenuationSimConfig,
    build_attenuation_sweep_sample,
    load_standardized_sweep,
)
from weather_dsp.models_attenuation import (
    PolarAttenuationUNet,
    export_attenuation_v1_onnx,
    load_attenuation_checkpoint,
    onnx_safe_cummax_last_dim,
)
from weather_dsp.nexrad import DualPolSweep
from weather_dsp.physics import KU_BAND, X_BAND
from weather_dsp.pipeline import (
    WSR88D_SWEEP_BUDGET_MS,
    PipelineConfig,
    WeatherRadarDSPPipeline,
    compute_nonclutter_weather_support,
)


def _active_torch_backend() -> str:
    return "torch_cuda_bf16" if torch.cuda.is_available() else "torch_cpu"


def test_onnx_safe_cummax_bit_exact() -> None:
    """Hillis-Steele prefix max must be bit-for-bit identical to torch.cummax for any width."""
    torch.manual_seed(0)
    for w in (1, 7, 64, 300, 512):
        x = torch.randn(2, 3, 8, w, dtype=torch.float32)
        ref = torch.cummax(x, dim=-1).values
        got = onnx_safe_cummax_last_dim(x)
        assert float(torch.max(torch.abs(ref - got)).item()) == 0.0

    # Binary mask check (used by had_echo_before / has_echo_beyond)
    b_mask = (torch.rand(1, 1, 16, 512) > 0.7).float()
    assert float(torch.max(torch.abs(torch.cummax(b_mask, dim=-1).values - onnx_safe_cummax_last_dim(b_mask))).item()) == 0.0


def test_attenuation_v1_onnx_export_and_parity_small() -> None:
    """Verify opset-17 ONNX FP32 parity (<1e-3 dB) & INT8 accuracy (<0.5 dB MAE) on PolarAttenuationUNet v1."""
    torch.manual_seed(7)
    model = PolarAttenuationUNet(base_ch=16, circular_az=True, dropout=0.0).eval()
    with tempfile.TemporaryDirectory() as td:
        res = export_attenuation_v1_onnx(
            model,
            onnx_dir=Path(td),
            sweep_shape=(1, 7, 64, 128),
            n_cpu_iters=2,
            ort_threads=2,
        )
        assert res["onnx_status"].startswith("ok")
        assert Path(res["onnx_fp32_path"]).exists()
        assert Path(res["onnx_int8_path"]).exists()
        assert res["onnx_int8_mb"] < res["onnx_fp32_mb"]
        assert res["onnx_fp32_max_abs_diff_z_db"] < 1e-3
        assert res["onnx_fp32_max_abs_diff_pia_db"] < 1e-3
        assert res["onnx_int8_mae_vs_fp32_z_db"] < 0.5
        assert res["onnx_fp32_pia_monotonic"] is True
        assert res["onnx_int8_pia_monotonic"] is True
        assert res["timings_ms"]["onnx_cpu_fp32_ms"] > 0.0
        assert res["timings_ms"]["onnx_cpu_int8_ms"] > 0.0


def test_trained_v1_onnx_fp32_parity_and_int8_accuracy() -> None:
    """Verify trained specialist v1 ONNX FP32/INT8 artifacts match PyTorch checkpoint on held-out KFWS."""
    ckpt = ROOT / "out" / "day4" / "checkpoints" / "attenuation_polar_unet.pt"
    fp32 = ROOT / "out" / "day4" / "checkpoints" / "onnx" / "attenuation_v1_fp32.onnx"
    int8 = ROOT / "out" / "day4" / "checkpoints" / "onnx" / "attenuation_v1_int8.onnx"
    if not (ckpt.exists() and fp32.exists() and int8.exists()):
        pytest.skip("Trained v1 checkpoint or ONNX artifacts not present")

    assert int8.stat().st_size < fp32.stat().st_size * 0.45

    kfws = load_standardized_sweep(ROOT / "data" / "processed" / "sweeps" / "test" / "kfws_bowecho_2024.npz")
    sample = build_attenuation_sweep_sample(
        kfws, volume_id="kfws_bowecho_2024", split="test", sim_cfg=AttenuationSimConfig(seed=42)
    )
    x_np = sample.inputs[None, ...].astype(np.float32)
    mds_np = sample.mds_curve_dbz.astype(np.float32)
    valid = x_np[:, 6:7] > 0.5

    model = load_attenuation_checkpoint(ckpt, device="cpu")
    with torch.no_grad():
        pt = model(torch.from_numpy(x_np), mds_curve_dbz=torch.from_numpy(mds_np))
    pt_z = pt["z_pred_dbz"].numpy()
    pt_pia = pt["pia_pred_db"].numpy()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    feed = {"x_polar": x_np, "mds_curve_dbz": mds_np}

    s32 = ort.InferenceSession(str(fp32), sess_options=opts, providers=["CPUExecutionProvider"])
    o32 = s32.run(None, feed)
    dz32 = np.abs(o32[0] - pt_z)
    assert float(np.max(dz32[valid])) < 1e-3, "Surviving Z FP32 ONNX diff must be < 1e-3 dB"
    assert float(np.mean(dz32)) < 1e-3, "All-gate mean Z FP32 ONNX diff must be < 1e-3 dB"
    assert float(np.max(dz32)) < 1e-2, "All-gate max Z FP32 ONNX diff must be < 1e-2 dB"
    assert bool(np.all(np.diff(o32[1], axis=-1) >= -1e-4))
    assert bool(np.all(o32[2] >= -1e-6))

    s8 = ort.InferenceSession(str(int8), sess_options=opts, providers=["CPUExecutionProvider"])
    o8 = s8.run(None, feed)
    assert float(np.mean(np.abs(o8[0] - pt_z))) < 0.5
    assert float(np.mean(np.abs(o8[0][valid] - pt_z[valid]))) < 0.1
    assert float(np.mean(np.abs(o8[1] - pt_pia))) < 0.5
    assert bool(np.all(np.diff(o8[1], axis=-1) >= -1e-4))
    assert bool(np.all(o8[2] >= -1e-6))


def test_pipeline_band_aware_routing_and_physics_guardrails() -> None:
    """Verify automatic band routing (X -> v1, Ku -> v2), monotonic PIA, and finite outputs."""
    assert WeatherRadarDSPPipeline.resolve_attenuation_model("x", "auto") == "v1"
    assert WeatherRadarDSPPipeline.resolve_attenuation_model("ku", "auto") == "v2"
    assert WeatherRadarDSPPipeline.resolve_attenuation_model("x", "v2") == "v2"
    assert WeatherRadarDSPPipeline.resolve_attenuation_model("ku", "v1") == "v1"
    with pytest.raises(ValueError):
        WeatherRadarDSPPipeline.resolve_attenuation_model("c", "auto")  # type: ignore[arg-type]

    kfws = load_standardized_sweep(ROOT / "data" / "processed" / "sweeps" / "test" / "kfws_bowecho_2024.npz")
    pipe = WeatherRadarDSPPipeline(
        PipelineConfig(backend=_active_torch_backend(), band="x", model_choice="auto", ort_intra_op_threads=2)
    )

    for band_name, band_params, gamma_h, expected_model in (
        ("x", X_BAND, 0.28, "v1"),
        ("ku", KU_BAND, 0.52, "v2"),
    ):
        obs = simulate_xband_with_noisy_phidp(
            kfws.reflectivity, kfws.zdr, kfws.range_km, rho_hv=kfws.rho_hv, band=band_params, gamma_h_db_per_deg=gamma_h, seed=42
        )
        m = np.ma.getmaskarray(obs.att_obs.z_obs_dbz)
        sw_att = DualPolSweep(
            site=kfws.site, timestamp=kfws.timestamp, elevation_deg=kfws.elevation_deg,
            azimuth_deg=kfws.azimuth_deg.copy(), range_km=kfws.range_km.copy(),
            x_km=kfws.x_km.copy(), y_km=kfws.y_km.copy(),
            reflectivity=obs.att_obs.z_obs_dbz,
            velocity=np.ma.masked_array(np.ma.filled(kfws.velocity, np.nan).astype(np.float32), mask=np.ma.getmaskarray(kfws.velocity) | m),
            zdr=obs.att_obs.zdr_obs_db,
            rho_hv=np.ma.masked_array(np.ma.filled(kfws.rho_hv, np.nan).astype(np.float32), mask=np.ma.getmaskarray(kfws.rho_hv) | m),
            phi_dp=obs.phi_dp_obs_deg,
        )
        res = pipe.process_nexrad_sweep(sw_att, band=band_name, model_choice="auto")
        assert res.model_used == expected_model
        assert res.band == band_name
        assert res.sweep_shape == (CANONICAL_N_RAYS, CANONICAL_N_GATES)
        assert res.stage1 is not None
        g = res.stage2.physics_guardrails
        assert g["all_outputs_finite"] is True
        assert g["pia_monotonic_non_decreasing"] is True
        assert g["ah_non_negative"] is True
        assert g["mds_inequality_compliant_pct"] >= 85.0
        fused = res.get_fused_reflectivity()
        assert fused.shape == (CANONICAL_N_RAYS, CANONICAL_N_GATES)
        assert np.all(np.isfinite(fused.compressed()))


def test_coupled_kddc_cascade_excision_and_downrange_artifact_reduction() -> None:
    """Verify full 2-stage cascade excises KDDC wind farms, preserves TDS, & kills downrange streaks."""
    from run_end_to_end_pipeline import build_coupled_kddc_xband_sweep

    kddc = load_standardized_sweep(ROOT / "data" / "processed" / "sweeps" / "test" / "kddc_supercell_2016.npz")
    kddc_x, x_obs, wf_roi_mask = build_coupled_kddc_xband_sweep(kddc, seed=42)
    att = x_obs.att_obs
    z_obs_mask = np.ma.getmaskarray(att.z_obs_dbz)
    z_true = np.ma.filled(kddc.reflectivity, np.nan).astype(np.float64)

    pipe = WeatherRadarDSPPipeline(
        PipelineConfig(backend=_active_torch_backend(), band="x", model_choice="auto", ort_intra_op_threads=2)
    )
    res_un = pipe.process_nexrad_sweep(kddc_x, enable_clutter_stage=False)
    res_full = pipe.process_nexrad_sweep(kddc_x, enable_clutter_stage=True)

    assert res_full.stage1 is not None
    s1_ev = evaluate_kddc_clutter_baseline(kddc_x, res_full.stage1.clutter_result, lim_km=100.0)
    assert s1_ev["wind_farms_overall"]["excised_recall_pct"] >= 90.0
    assert s1_ev["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"] <= 5.0

    in_dom = np.broadcast_to(kddc.range_km[None, :] <= 100.0, kddc.reflectivity.shape).copy()
    storm_union = np.zeros_like(in_dom, dtype=bool)
    for box in KDDC_STORM_ROIS.values():
        x0, x1, y0, y1 = box
        storm_union |= (kddc.x_km >= x0) & (kddc.x_km <= x1) & (kddc.y_km >= y0) & (kddc.y_km <= y1)

    wf124_mask = np.zeros_like(in_dom, dtype=bool)
    for k in ("WF1_Cimarron_East_WNW", "WF2_Cimarron_West_WNW", "WF4_Spearville_ENE"):
        x0, x1, y0, y1 = KDDC_WIND_FARM_ROIS[k]
        wf124_mask |= (kddc.x_km >= x0) & (kddc.x_km <= x1) & (kddc.y_km >= y0) & (kddc.y_km <= y1)
    wf124_active = in_dom & wf124_mask & (~z_obs_mask) & (np.ma.filled(att.z_obs_dbz, -99.0) >= 25.0)
    storm_any_ray = np.any(in_dom & storm_union & (z_true >= 35.0), axis=1)
    wf124_dr = np.zeros_like(in_dom, dtype=bool)
    for r_i in range(in_dom.shape[0]):
        if storm_any_ray[r_i]:
            continue
        g = np.where(wf124_active[r_i])[0]
        if g.size > 0:
            wf124_dr[r_i, g[0] :] = (
                in_dom[r_i, g[0] :]
                & np.ma.getmaskarray(kddc.reflectivity)[r_i, g[0] :]
                & (~wf_roi_mask[r_i, g[0] :])
            )

    z_un = np.ma.filled(res_un.get_fused_reflectivity(), np.nan)
    z_fu = np.ma.filled(res_full.get_fused_reflectivity(), np.nan)

    wf_z25 = in_dom & wf_roi_mask & (~z_obs_mask) & (np.ma.filled(att.z_obs_dbz, -99.0) >= 25.0)
    wf_rem_un = int(np.sum(wf_z25 & np.isfinite(z_un) & (z_un >= 25.0)))
    wf_rem_fu = int(np.sum(wf_z25 & np.isfinite(z_fu) & (z_fu >= 25.0)))
    assert wf_rem_fu < wf_rem_un * 0.10, "Full cascade must suppress >90% of wind-farm gates vs un-excised AI"

    pia_un = float(np.mean(res_un.stage2.pia_pred_db[wf124_dr]))
    pia_fu = float(np.mean(res_full.stage2.pia_pred_db[wf124_dr]))
    assert pia_fu < pia_un * 0.50, f"Full cascade must slash spurious downrange PIA by >50% ({pia_un:.2f} -> {pia_fu:.2f})"

    fa_un = 100.0 * float(np.mean(np.isfinite(z_un[wf124_dr]) & (z_un[wf124_dr] >= 15.0)))
    fa_fu = 100.0 * float(np.mean(np.isfinite(z_fu[wf124_dr]) & (z_fu[wf124_dr] >= 15.0)))
    assert fa_un > 50.0 and fa_fu <= 2.0, f"Downrange false-echo streak must drop sharply ({fa_un:.1f}% -> {fa_fu:.2f}%)"

    # Storm fidelity & blind-zone recovery preserved
    surv_sev = in_dom & storm_union & (~z_obs_mask) & (z_true >= 40.0) & np.isfinite(z_fu)
    surv_rmse = float(np.sqrt(np.mean((z_fu[surv_sev] - z_true[surv_sev]) ** 2)))
    assert surv_rmse <= 2.2
    ext_sev = in_dom & storm_union & att.extinguished_mask & (z_true >= 40.0)
    ext_rec_pct = 100.0 * float(np.mean(np.isfinite(z_fu[ext_sev]) & (z_fu[ext_sev] >= 40.0)))
    assert ext_rec_pct >= 15.0
    assert res_full.stage2.physics_guardrails["pia_monotonic_non_decreasing"] is True
    assert res_full.stage2.physics_guardrails["all_outputs_finite"] is True


def test_real_furuno_xband_end_to_end_pipeline() -> None:
    """Verify real hardware Furuno X-band archive runs cleanly end-to-end with strict physics guardrails."""
    furuno_v3 = ROOT / "data" / "raw" / "real_xband" / "0080_20210730_160000_01_02.scn.gz"
    if not furuno_v3.exists():
        pytest.skip("Real Furuno X-band archive not present")

    pipe = WeatherRadarDSPPipeline(
        PipelineConfig(backend=_active_torch_backend(), band="x", model_choice="auto", ort_intra_op_threads=2)
    )
    res = pipe.process_furuno_file(furuno_v3, band="x", model_choice="auto", enable_clutter_stage=True)
    assert res.model_used == "v1"
    assert res.band == "x"
    assert res.sweep_shape == (CANONICAL_N_RAYS, CANONICAL_N_GATES)
    assert res.stage1 is not None
    assert res.metadata["clutter_excised_gates"] > 0
    assert float(res.stage2.pia_pred_db.max()) > 3.0
    g = res.stage2.physics_guardrails
    assert g["all_outputs_finite"] is True
    assert g["pia_monotonic_non_decreasing"] is True
    assert g["ah_non_negative"] is True
    assert g["mds_inequality_compliant_pct"] >= 95.0
    fused = res.get_fused_reflectivity()
    assert fused.shape == (CANONICAL_N_RAYS, CANONICAL_N_GATES)
    assert np.all(np.isfinite(fused.compressed()))


def test_day5_pipeline_artifacts_and_metrics_manifest() -> None:
    """Verify out/day5_pipeline/pipeline_metrics.json and kddc_e2e_cascade.png meet all production budgets."""
    metrics_path = ROOT / "out" / "day5_pipeline" / "pipeline_metrics.json"
    fig_path = ROOT / "out" / "day5_pipeline" / "kddc_e2e_cascade.png"
    if not metrics_path.exists():
        pytest.skip("out/day5_pipeline/pipeline_metrics.json not generated yet")

    assert fig_path.exists() and fig_path.stat().st_size > 50_000
    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert "provenance_receipt" in m
    assert m["attenuation_v1_onnx"]["cummax_hillis_steele_max_abs_diff"] == 0.0
    assert m["attenuation_v1_onnx"]["fp32_parity_vs_pytorch"]["surviving_max_abs_diff_z_db"] < 1e-3
    assert m["attenuation_v1_onnx"]["int8_accuracy_vs_pytorch_fp32"]["all_gates_mae_z_db"] < 0.5

    assert m["band_aware_routing"]["x_band_auto"]["routing_correct"] is True
    assert m["band_aware_routing"]["ku_band_auto"]["routing_correct"] is True

    # Every benchmarked 2-stage backend must stay strictly below the 4,000 ms WSR-88D sweep budget
    for bkey, bm in m["combined_throughput_vs_4000ms_wsr88d"].items():
        assert bm["combined_2stage_model_ms"] < WSR88D_SWEEP_BUDGET_MS, f"{bkey} exceeded 4000 ms budget"
        assert bm["speedup_vs_4000ms_wsr88d_xrt"] > 1.0


def test_neighbor_support_gate_blanks_clear_air_and_preserves_embedded_storm() -> None:
    """Verify Stage 1 non-clutter weather-support gate blanks clear-air mega-clusters & preserves embedded storms."""
    assert PipelineConfig().use_neighbor_support_gate is True

    n_rays, n_gates = 128, 128
    az = np.linspace(0.0, 360.0, n_rays, endpoint=False, dtype=np.float32)
    rng = (2.125 + 0.25 * np.arange(n_gates, dtype=np.float32))
    theta = np.deg2rad(az)[:, None]
    x_km = (rng[None, :] * np.sin(theta)).astype(np.float32)
    y_km = (rng[None, :] * np.cos(theta)).astype(np.float32)

    z_data = np.full((n_rays, n_gates), np.nan, dtype=np.float32)
    rho_data = np.full((n_rays, n_gates), np.nan, dtype=np.float32)
    vel_data = np.full((n_rays, n_gates), np.nan, dtype=np.float32)
    zdr_data = np.full((n_rays, n_gates), np.nan, dtype=np.float32)
    phi_data = np.full((n_rays, n_gates), np.nan, dtype=np.float32)

    # 1. Isolated clear-air mega-cluster (28 rays x 32 gates) surrounded by clear air
    mega_mask = np.zeros((n_rays, n_gates), dtype=bool)
    mega_mask[44:72, 40:72] = True
    z_data[mega_mask] = 48.0
    rho_data[mega_mask] = 0.65
    vel_data[mega_mask] = 0.2
    zdr_data[mega_mask] = -1.5
    phi_data[mega_mask] = 120.0

    # 2. Storm-embedded wind farm straddling the 0/360 azimuth wrap seam
    storm_mask = np.zeros((n_rays, n_gates), dtype=bool)
    storm_rays = np.r_[0:18, n_rays - 18 : n_rays]
    storm_mask[np.ix_(storm_rays, np.arange(75, 115))] = True
    z_data[storm_mask] = 36.0
    rho_data[storm_mask] = 0.97
    vel_data[storm_mask] = 14.0
    zdr_data[storm_mask] = 1.2
    phi_data[storm_mask] = 45.0

    emb_mask = np.zeros((n_rays, n_gates), dtype=bool)
    emb_rays = np.r_[0:5, n_rays - 5 : n_rays]
    emb_mask[np.ix_(emb_rays, np.arange(88, 102))] = True
    z_data[emb_mask] = 54.0
    rho_data[emb_mask] = 0.60
    vel_data[emb_mask] = 0.5
    zdr_data[emb_mask] = -2.0
    phi_data[emb_mask] = 140.0

    valid = np.isfinite(z_data)
    sweep = DualPolSweep(
        site="SYNTH",
        timestamp="2026-01-01T00:00:00Z",
        elevation_deg=0.5,
        azimuth_deg=az,
        range_km=rng,
        x_km=x_km,
        y_km=y_km,
        reflectivity=np.ma.masked_array(z_data, mask=~valid),
        velocity=np.ma.masked_array(vel_data, mask=~valid),
        zdr=np.ma.masked_array(zdr_data, mask=~valid),
        rho_hv=np.ma.masked_array(rho_data, mask=~valid),
        phi_dp=np.ma.masked_array(phi_data, mask=~valid),
    )

    clut_true = mega_mask | emb_mask
    support = compute_nonclutter_weather_support(sweep.reflectivity, clut_true, sweep.rho_hv)
    assert float(support[mega_mask].max()) < 0.05, "Clear-air mega-cluster must have near-zero weather support"
    assert float(support[emb_mask].min()) > 0.60, "Storm-embedded wind farm across 0/360 seam must retain high support"

    # Simulate neural weather_behind falsely firing (0.95) on BOTH clear-air mega-cluster and embedded farm
    pipe = WeatherRadarDSPPipeline(PipelineConfig(backend="torch_cpu", use_neighbor_support_gate=True))
    fake_clut_prob = np.where(clut_true, 0.98, 0.01).astype(np.float32)
    fake_wx_prob = np.where(clut_true, 0.95, 0.0).astype(np.float32)
    fake_z_inp = np.where(mega_mask, 26.5, np.where(emb_mask, 35.5, 0.0)).astype(np.float32)
    pipe._infer_clutter_raw = lambda _feats: (fake_clut_prob, fake_wx_prob, fake_z_inp, 0.1)  # type: ignore[method-assign]

    # Gate OFF -> clear-air mega-cluster suffers phantom over-inpainting
    s1_off = pipe.run_stage1_clutter(sweep, use_neighbor_support_gate=False)
    assert int(np.sum(mega_mask & s1_off.clutter_result.inpainted_mask)) == int(np.sum(mega_mask))

    # Gate ON (default) -> 0 phantom inpainted gates on mega-cluster, 100% embedded-storm inpainting preserved!
    s1_on = pipe.run_stage1_clutter(sweep)
    res_on = s1_on.clutter_result
    assert int(np.sum(mega_mask & res_on.clutter_mask)) == int(np.sum(mega_mask))
    assert int(np.sum(mega_mask & res_on.inpainted_mask)) == 0
    assert bool(np.all(np.ma.getmaskarray(res_on.z_inpainted_dbz)[mega_mask]))

    assert int(np.sum(emb_mask & res_on.clutter_mask)) == int(np.sum(emb_mask))
    assert int(np.sum(emb_mask & res_on.inpainted_mask)) == int(np.sum(emb_mask))
    assert np.allclose(np.ma.filled(res_on.z_inpainted_dbz, np.nan)[emb_mask], 35.5, atol=1e-4)


def test_neighbor_support_gate_real_kdyx_and_kddc_wf5() -> None:
    """Verify default neighbor-support gate cures blind KDYX 4.7% over-inpainting while preserving KDDC WF5."""
    from run_blind_kdyx_validation import (
        DEFAULT_RAW_PATH,
        DEFAULT_TURBINE_CACHE,
        build_usgs_objective_masks,
        evaluate_kdyx_result,
        fetch_kdyx_usgs_turbines,
        load_kdyx_standardized_sweep,
    )

    kddc_path = ROOT / "data" / "processed" / "sweeps" / "test" / "kddc_supercell_2016.npz"
    if not (DEFAULT_RAW_PATH.exists() and DEFAULT_TURBINE_CACHE.exists() and kddc_path.exists()):
        pytest.skip("Real KDYX/KDDC archives or USGS turbine cache not present")

    pipe = WeatherRadarDSPPipeline(
        PipelineConfig(backend=_active_torch_backend(), ort_intra_op_threads=2, use_neighbor_support_gate=True)
    )

    # 1. Blind KDYX: 100.0% excised AND 100.0% cleanly blanked (0 phantom echoes!)
    kdyx, kdyx_meta = load_kdyx_standardized_sweep(DEFAULT_RAW_PATH)
    turbines = fetch_kdyx_usgs_turbines(DEFAULT_TURBINE_CACHE, kdyx_meta["lat_deg"], kdyx_meta["lon_deg"])
    kdyx_masks = build_usgs_objective_masks(kdyx, turbines)

    s1_kdyx_off = pipe.run_stage1_clutter(kdyx, use_neighbor_support_gate=False)
    s1_kdyx_on = pipe.run_stage1_clutter(kdyx, use_neighbor_support_gate=True)
    ev_off = evaluate_kdyx_result(kdyx, s1_kdyx_off.clutter_result, kdyx_masks, turbines)
    ev_on = evaluate_kdyx_result(kdyx, s1_kdyx_on.clutter_result, kdyx_masks, turbines)

    assert ev_off["usgs_wind_farm_1p5km"]["excised_recall_pct"] == 100.0
    assert ev_off["usgs_wind_farm_1p5km"]["inpainted_instead_of_blanked_gates"] > 0

    assert ev_on["usgs_wind_farm_1p5km"]["excised_recall_pct"] == 100.0
    assert ev_on["usgs_wind_farm_1p5km"]["cleanly_blanked_pct"] == 100.0
    assert ev_on["usgs_wind_farm_1p5km"]["inpainted_instead_of_blanked_gates"] == 0
    assert ev_on["usgs_wind_farm_1p5km"]["residual_max_z_after_inpainting_dbz"] is None

    # 2. Real KDDC: WF5 Bucklin SE embedded storm inpainting stays completely intact
    kddc = load_standardized_sweep(kddc_path)
    s1_kddc_off = pipe.run_stage1_clutter(kddc, use_neighbor_support_gate=False)
    s1_kddc_on = pipe.run_stage1_clutter(kddc, use_neighbor_support_gate=True)
    ev_kddc_off = evaluate_kddc_clutter_baseline(kddc, s1_kddc_off.clutter_result, lim_km=100.0)
    ev_kddc_on = evaluate_kddc_clutter_baseline(kddc, s1_kddc_on.clutter_result, lim_km=100.0)

    wf5_off = ev_kddc_off["wind_farms_by_site"]["WF5_Bucklin_SE_Embedded"]
    wf5_on = ev_kddc_on["wind_farms_by_site"]["WF5_Bucklin_SE_Embedded"]
    assert wf5_on["excised_pct"] == 100.0
    assert wf5_on["cleanly_blanked_pct"] == wf5_off["cleanly_blanked_pct"]
    assert wf5_on["cleanly_blanked_pct"] < 80.0, "WF5 embedded storm gates must remain neural-inpainted, not blanked"
    assert ev_kddc_on["supercell_preservation"]["low_rho_hail_tds_false_carveout_pct"] <= 0.5
