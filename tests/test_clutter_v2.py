"""Unit tests for 12-channel geometry-aware PolarClutterUNetV2."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.models_clutter import (
    CLUTTER_V2_INPUT_CHANNELS,
    ClutterExcisionLoss,
    PolarClutterUNetV2,
    augment_clutter_batch_gpu,
    load_clutter_checkpoint,
)


def _dummy_12ch(b: int = 1, h: int = 64, w: int = 128) -> torch.Tensor:
    x = torch.randn((b, len(CLUTTER_V2_INPUT_CHANNELS), h, w), dtype=torch.float32) * 0.2
    x[:, 3:4] = 0.95
    x[:, 8:9] = 0.2
    x[:, 9:10] = 1.0
    rng = torch.linspace(0.02, 1.0, steps=w).view(1, 1, 1, w).expand(b, 1, h, w)
    x[:, 10:11] = rng
    x[:, 11:12] = rng * 0.95
    return x


def test_clutter_v2_circular_equivariance_aug_and_checkpoint() -> None:
    torch.manual_seed(0)
    model = PolarClutterUNetV2(base_ch=16, circular_az=True, dropout=0.0).eval()
    x = _dummy_12ch(b=1, h=64, w=128)
    shift = 16
    with torch.no_grad():
        o1 = model(x)
        o2 = model(torch.roll(x, shifts=shift, dims=-2))
    assert o1["clutter_logits"].shape == (1, 1, 64, 128)
    assert torch.allclose(o2["clutter_logits"], torch.roll(o1["clutter_logits"], shifts=shift, dims=-2), atol=1e-4)
    assert torch.allclose(o2["z_inpaint_dbz"], torch.roll(o1["z_inpaint_dbz"], shifts=shift, dims=-2), atol=1e-4)

    # Verify 12-ch augmentation preserves geometry channels ch10..11 identically
    x_aug = augment_clutter_batch_gpu(x)
    assert x_aug.shape == x.shape
    assert torch.equal(x_aug[:, 10:], x[:, 10:])

    # Verify loss backward works on 12-ch inputs
    model.train()
    batch = {
        "inputs": x,
        "clutter_mask": (torch.rand(1, 64, 128) > 0.95),
        "embedded_clutter_mask": (torch.rand(1, 64, 128) > 0.98),
        "supervision_mask": torch.ones(1, 64, 128, dtype=torch.bool),
        "storm_tds_mask": (torch.rand(1, 64, 128) > 0.97),
        "z_clean_dbz": torch.full((1, 64, 128), 30.0),
        "z_clean_valid_mask": torch.ones(1, 64, 128, dtype=torch.bool),
    }
    loss, comps = ClutterExcisionLoss()(model(x), batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert comps["total"] > 0.0

    # Checkpoint save/reload dispatch
    model.eval()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clutter_v2.pt"
        torch.save(
            {
                "model_class": "PolarClutterUNetV2",
                "model_kwargs": {"in_channels": 12, "base_ch": 16, "circular_az": True, "dropout": 0.0},
                "state_dict": model.state_dict(),
            },
            p,
        )
        reloaded = load_clutter_checkpoint(p, device="cpu")
        assert isinstance(reloaded, PolarClutterUNetV2)
        with torch.no_grad():
            assert torch.allclose(model(x)["clutter_logits"], reloaded(x)["clutter_logits"], atol=1e-6)
