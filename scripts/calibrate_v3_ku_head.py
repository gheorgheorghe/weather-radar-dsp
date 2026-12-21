"""Frozen-backbone `ku_head`-only convective calibration for 66-storm PolarAttenuationUNetV3.

Freezes 100% of the shared circular-azimuth Polar U-Net backbone and `x_head`
(guaranteeing bit-exact invariance on X-band & real-hardware Furuno X-band), and
fine-tunes ONLY `model.ku_head` (~80k params) on the 17-storm severe convective
Ku-band sweeps (`attenuation_v2_train.npz`, band_id == 1), selecting strictly on
validation Ku-band (`KLSX`, `KLBB`) in `attenuation_v2_val.npz`.

Eliminates the -10..-12 dB stratiform cold bias introduced by atmospheric rivers /
broad hurricane rain shields in the 66-storm national pretraining set while keeping
100% of the 66-storm X-band & real Furuno X-band gains intact.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from weather_dsp.models_attenuation import polar_upsample2d
from weather_dsp.models_attenuation_v2 import (
    ATTENUATION_V2_INPUT_CHANNELS,
    AttenuationPhysicsLossV2,
    AttenuationV2SweepDataset,
    PolarAttenuationUNetV3,
    _eval_val_v2,
    load_attenuation_v2_checkpoint,
    predict_attenuation_v2_sweep,
    score_attenuation_v2_sweep,
)
from train_attenuation_v2 import BAND_LABELS, EVAL_LIMS, evaluate_real_furuno_v2


def _forward_ku_only_frozen_backbone(
    model: PolarAttenuationUNetV3,
    x: torch.Tensor,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> dict[str, torch.Tensor]:
    """Run frozen backbone under `torch.no_grad()` and backprop strictly through `model.ku_head`."""
    with torch.no_grad():
        with torch.amp.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=(use_amp and x.device.type == "cuda")):
            feats, band_vec, zphi_z_f32, valid_f32, band_freq_f32 = model._build_features_and_context(x)
            e0 = model.film_e0(model.enc0(model.stem(feats)), band_vec)
            e1 = model.film_e1(model.enc1(model.down1(e0)), band_vec)
            e2 = model.film_e2(model.enc2(model.down2(e1)), band_vec)
            b3 = model.film_b3(model.bottleneck(model.down3(e2)), band_vec)
            d2 = model.film_d2(
                model.dec2(model.up2(torch.cat([polar_upsample2d(b3, e2.shape[-2:], circular_az=model.circular_az), e2], dim=1))),
                band_vec,
            )
            d1 = model.film_d1(
                model.dec1(model.up1(torch.cat([polar_upsample2d(d2, e1.shape[-2:], circular_az=model.circular_az), e1], dim=1))),
                band_vec,
            )
            d0 = model.film_d0(
                model.dec0(model.up0(torch.cat([polar_upsample2d(d1, e0.shape[-2:], circular_az=model.circular_az), e0], dim=1))),
                band_vec,
            )

    # Backprop strictly into model.ku_head (d0 detached; x_head untouched!)
    d0_det = d0.detach()
    ah_ku_raw, dz_ku, echo_ku, sev_ku, zb_ku = model.ku_head(d0_det)

    a_h_pred = F.softplus(ah_ku_raw) * 2.68
    pia_pred_db = 2.0 * model.dr_km * torch.cumsum(a_h_pred, dim=-1)
    z_surv_dbz = torch.clamp(zphi_z_f32 + dz_ku, -25.0, 80.0)
    z_blind_echo_dbz = torch.clamp(zb_ku * 18.0 + 38.0, 5.0, 75.0)
    p_echo = torch.sigmoid(echo_ku)
    echo_gate = torch.clamp((p_echo - model.gate_lo) / model.gate_span, 0.0, 1.0)
    z_blind_dbz = echo_gate * z_blind_echo_dbz + (1.0 - echo_gate) * (-20.0)
    z_pred_dbz = torch.where(valid_f32 > 0.5, z_surv_dbz, z_blind_dbz)

    return {
        "z_pred_dbz": z_pred_dbz,
        "pia_pred_db": pia_pred_db,
        "a_h_pred": a_h_pred,
        "echo_logits": echo_ku,
        "sev_logits": sev_ku,
        "z_surv_dbz": z_surv_dbz,
        "z_blind_echo_dbz": z_blind_echo_dbz,
        "z_blind_dbz": z_blind_dbz,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen-backbone ku_head convective calibration for PolarAttenuationUNetV3")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=ROOT / "out/day4_v3_sweep/v3_specialist_ch64_ep120_seed42/attenuation_v3_specialist_ch64.pt",
    )
    parser.add_argument("--patches-dir", type=Path, default=ROOT / "data/processed/patches_v2")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "out/day4_v3_sweep/v3_specialist_ch64_ku_calibrated",
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = load_attenuation_v2_checkpoint(args.ckpt, device=dev)
    assert isinstance(model, PolarAttenuationUNetV3), f"Expected PolarAttenuationUNetV3, got {type(model).__name__}"

    # Snapshot frozen parameters to assert 0-bit drift after calibration
    frozen_snap = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("ku_head.")
    }

    # Freeze everything except ku_head
    model.eval()
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("ku_head."))
    ku_params = [p for p in model.ku_head.parameters() if p.requires_grad]
    n_ku = sum(p.numel() for p in ku_params)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"Loaded {type(model).__name__} ({n_tot/1e6:.2f}M total; calibrating ONLY ku_head = {n_ku:,} params on {dev})")

    train_full = AttenuationV2SweepDataset(args.patches_dir / "attenuation_v2_train.npz", augment=True, seed=args.seed)
    ku_indices = [i for i in range(len(train_full)) if int(train_full.band_id[i]) == 1]
    train_ku = Subset(train_full, ku_indices)
    val_ds = AttenuationV2SweepDataset(args.patches_dir / "attenuation_v2_val.npz", augment=False, seed=args.seed + 1)
    print(f"Convective Ku-band train sweeps: {len(train_ku)} | Val sweeps (X+Ku): {len(val_ds)}")

    loader = DataLoader(train_ku, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(dev.type == "cuda"))

    criterion = AttenuationPhysicsLossV2(
        w_surv=2.5,
        w_blind_echo=1.8,
        w_composed=1.4,
        w_echo_bce=5.5,
        w_sev_bce=3.5,
        w_pia=0.90,
        w_ah_diff=3.0,
        w_ah_z_gt=0.65,
        mds_warmup_start=1,
        mds_warmup_end=3,
    )
    opt = torch.optim.AdamW(ku_params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    # Baseline val metrics before calibration
    criterion.set_epoch(10)
    base_val = _eval_val_v2(model, val_ds, criterion, dev, use_amp=True)
    print(
        f"  [Before] ValSel={base_val['val_composite_score']:.2f} | "
        f"Ku: surv={base_val['val_ku_surv_sev_rmse_db']:.2f} ext={base_val['val_ku_ext_sev_rmse_db']:.2f} "
        f"r40={base_val['val_ku_ext_sev_rec40_pct']:.1f}% +-5={base_val['val_ku_ext_sev_within5_pct']:.1f}% "
        f"fa40={base_val['val_ku_clear_fa40_pct']:.3f}%"
    )

    best_sel = float("inf")
    best_ep = 0
    best_val_m = dict(base_val)
    best_ku_state = deepcopy(model.ku_head.state_dict())
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.eval()
        model.ku_head.train()
        criterion.set_epoch(ep)
        tr_sum, n_b = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(loader, start=1):
            bdev = {k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            out = _forward_ku_only_frozen_backbone(model, bdev["inputs"], amp_dtype=amp_dtype, use_amp=True)
            loss, _ = criterion(out, bdev)
            (loss / float(args.grad_accum)).backward()
            if (step_idx % args.grad_accum == 0) or (step_idx == len(loader)):
                torch.nn.utils.clip_grad_norm_(ku_params, 1.5)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tr_sum += float(loss.detach().item())
            n_b += 1
        sched.step()

        model.eval()
        val_m = _eval_val_v2(model, val_ds, criterion, dev, use_amp=True)
        # Strict validation-only selection targeting Ku-band composite score while capping clear-air FA
        ku_sel = (
            1.2 * val_m["val_ku_surv_sev_rmse_db"]
            + 0.45 * val_m["val_ku_ext_sev_rmse_db"]
            + 0.16 * (100.0 - val_m["val_ku_ext_sev_rec40_pct"])
            + 0.10 * (100.0 - val_m["val_ku_ext_sev_within5_pct"])
            + 60.0 * max(0.0, val_m["val_ku_clear_fa40_pct"] - 0.08)
        )
        val_m["val_ku_calib_score"] = round(float(ku_sel), 4)
        improved = ep >= 3 and ku_sel < best_sel
        if improved:
            best_sel = ku_sel
            best_ep = ep
            best_val_m = dict(val_m)
            best_ku_state = {k: v.detach().cpu().clone() for k, v in model.ku_head.state_dict().items()}
        history.append({"epoch": ep, "train_loss": round(tr_sum / max(n_b, 1), 4), **val_m})
        if ep == 1 or ep % 5 == 0 or improved or ep == args.epochs:
            print(
                f"  [KuCal Ep {ep:02d}/{args.epochs} {time.perf_counter()-t0:4.0f}s] tr={tr_sum/max(n_b,1):.2f} | "
                f"Ku: surv={val_m['val_ku_surv_sev_rmse_db']:.2f} ext={val_m['val_ku_ext_sev_rmse_db']:.2f} "
                f"r40={val_m['val_ku_ext_sev_rec40_pct']:.1f}% +-5={val_m['val_ku_ext_sev_within5_pct']:.1f}% "
                f"fa40={val_m['val_ku_clear_fa40_pct']:.3f}% | ValSel={val_m['val_composite_score']:.2f}"
                + (" *BEST*" if improved else ""),
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 1)
    model.ku_head.load_state_dict(best_ku_state)
    model.eval()

    # Assert exact 0-bit drift on shared backbone and x_head
    for k, orig in frozen_snap.items():
        now = model.state_dict()[k].detach().cpu()
        assert torch.equal(orig, now), f"Frozen tensor {k} drifted!"
    print(f"Verified 0-bit drift across all {len(frozen_snap)} frozen backbone + x_head tensors ({elapsed}s).")

    # Save calibrated checkpoint
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = args.out_dir / "attenuation_v3_ch64_ku_cal.pt"
    new_payload = dict(payload)
    new_payload["state_dict"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    new_payload["ku_calibration"] = {
        "source_ckpt": str(args.ckpt),
        "best_epoch": best_ep,
        "elapsed_sec": elapsed,
        "best_val_metrics": best_val_m,
    }
    torch.save(new_payload, out_ckpt)

    # Full zero-shot evaluation on held-out test sweeps (X + Ku) & real Furuno X-band
    test_ds = AttenuationV2SweepDataset(args.patches_dir / "attenuation_v2_test.npz", augment=False)
    test_scores: dict[str, Any] = {}
    print("\n=== Zero-Shot Held-Out Test Scorecard (Calibrated V3-ch64) ===")
    for idx in range(len(test_ds)):
        vol_id = test_ds.volume_ids[idx]
        band_id = int(test_ds.band_id[idx])
        bkey, bname, _ = BAND_LABELS[band_id]
        lim_km = EVAL_LIMS.get(vol_id, 120.0)
        x10 = test_ds.inputs[idx].astype(np.float32)
        preds = predict_attenuation_v2_sweep(model, x10, device=dev, use_amp=False)
        sc = score_attenuation_v2_sweep(
            preds,
            test_ds.z_true_dbz[idx].astype(np.float32),
            test_ds.pia_true_db[idx].astype(np.float32),
            test_ds.true_valid_mask[idx],
            test_ds.surviving_mask[idx],
            test_ds.extinguished_mask[idx],
            test_ds.severe_mask[idx],
            x10[6],
            test_ds.range_km,
            lim_km=lim_km,
        )
        test_scores[f"{vol_id}_{bkey}"] = sc
        print(
            f"  {vol_id.split('_')[0].upper()} {bname:7s}: "
            f"Surv={sc['surviving_severe_z40']['rmse_db']:.2f} dB | "
            f"Ext={sc['extinguished_severe_z40']['rmse_db']:.2f} dB "
            f"(rec40={sc['severe_blindzone_recovery']['extinguished_recovered_ge_40dbz_pct']:.1f}%, "
            f"+-5={sc['severe_blindzone_recovery']['extinguished_within_5db_pct']:.1f}%) | "
            f"All={sc['severe_blindzone_recovery']['all_severe_recovered_ge_40dbz_pct']:.1f}% | "
            f"MDS={sc['physics_checks']['mds_inequality_compliant_pct']:.1f}% | "
            f"FA40={sc['physics_checks']['clear_air_false_alarm_z40_pct']:.3f}%"
        )

    furuno_scores: dict[str, Any] = {}
    for fkey, fname in (
        ("furuno_v3_convective", "0080_20210730_160000_01_02.scn.gz"),
        ("furuno_v10_low_elev", "2006_20220324_000000_000.scnx.gz"),
    ):
        fp = ROOT / "data/raw/real_xband" / fname
        if fp.exists():
            fres = evaluate_real_furuno_v2(fp, model_v2=model, gamma_h_db_per_deg=0.28, device=dev)
            furuno_scores[fkey] = fres
            pa = fres["pia_vs_gamma_dphi_high_rho"]["polar_attenuation_unet_v2_zeroshot"]
            print(f"  [Furuno {fkey}] PIA r={pa['pearson_r']} | FA40={fres['physics_checks']['clear_air_false_alarm_z40_pct']}%")

    out_json = args.out_dir / "calibration_metrics.json"
    out_json.write_text(
        json.dumps(
            {
                "checkpoint": str(out_ckpt),
                "elapsed_sec": elapsed,
                "best_epoch": best_ep,
                "before_val": base_val,
                "after_val": best_val_m,
                "test_sweeps": test_scores,
                "furuno": furuno_scores,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved calibrated checkpoint -> {out_ckpt}")
    print(f"Saved metrics -> {out_json}")


if __name__ == "__main__":
    main()
