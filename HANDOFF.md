# Session Handoff — `weather-radar-dsp` (Day 4 Complete — Week 4 Interactive Showcase Ready)

## Current State (Completed through Day 4 — Dec 2, 2026)
- **Repo:** `/home/gheorghe/.gemini/antigravity/scratch/weather-radar-dsp` (git `main`, Python 3.12 `.venv` with `torch==2.11.0+cu128`, `onnx==1.23.2`, `onnxruntime==1.32.0`, `arm-pyart`, `cmweather`, `numpy`, `scipy`, `matplotlib`, `pytest`).
- **GPU:** `NVIDIA GeForce RTX 5070 Laptop GPU` (CUDA 12.8, `bfloat16` AMP).
- **11 Real Public NEXRAD Level-II Volumes Cached (`data/raw/` → standardized `(720, 512)` sweeps in `data/processed/sweeps/`):**
  - **Train (7 sites):** `KTLX`, `KICT`, `KDMX`, `KOAX`, `KHGX`, `KLOT`, `KBMX`.
  - **Val (2 sites — strict checkpoint selection):** `KLSX`, `KLBB`.
  - **Held-Out Test (untouched during train/val):** `KFWS` (2024 bow echo, 27.1% `<MDS`), `KDDC` (2016 71 dBZ supercell + 5 real KS wind farms + 5,071 TDS/hail gates).

## Day 4 Physics-Constrained AI Models (Completed on RTX 5070)
1. **`src/weather_dsp/models_attenuation.py` + `scripts/train_attenuation.py` (`PolarAttenuationUNet`):**
   - Circular-azimuth `PolarConv2d` + exact circular `polar_upsample2d` (verified circular shift equivariance), 6 strictly causal radial physics channels (zero `<MDS` leakage), monotonic cumulative $\text{PIA}_H(r) = 2\Delta r \sum A_H(s)$ ($A_H \ge 0$), ZPHI residual surviving head, and MDS extinction inequality loss.
   - **Zero-shot Held-Out `KFWS`:** Surviving severe RMSE **`1.44 → 1.18 dB`**, extinguished `<MDS` severe recovery **`0.0% → 75.3%`** (`8.40 dB` RMSE, `40.5%` within ±5 dB), **all-severe recovery `72.3% → 91.8%`**, `100%` monotonic PIA, **`99.9%`** MDS compliance, **`0.000%`** clear-air severe FA.
   - **Zero-shot Held-Out `KDDC`:** Surviving severe RMSE **`1.71 → 1.57 dB`**, all-severe recovery **`82.9% → 85.5%`**, **`99.5%`** MDS compliance, **`0.000%`** clear-air severe FA.
   - **Val `KLSX` / `KLBB`:** Extinguished `<MDS` severe recovery **`91.9% / 100.0%`** (`4.76 / 2.85 dB` RMSE).
   - **Edge Footprint & Latency (`(1, 7, 720, 512)` full sweep):** `3.775M` params (`15.1 MB` FP32 / `7.55 MB` FP16 / `3.77 MB` INT8), `105.9 GMACs`, **`57.6 ms`** BF16 / **`58.3 ms`** FP16 / **`68.1 ms`** FP32 on RTX 5070 (`629 MB` peak VRAM).
2. **`src/weather_dsp/models_clutter.py` + `scripts/train_clutter.py` (`PolarClutterUNet`):**
   - Wide-context circular-azimuth Polar U-Net + dilated Polar ASPP bottleneck, hard-negative TDS weighting (`28×`), soft real non-meteorological weak supervision (`~sup & CMD >= 0.55`) on training volumes, and joint embedded-clutter reflectivity inpainting (`3.48 dB` RMSE on `kfws_synth` vs. Gaussian `3.50 dB`).
   - **Zero-shot Real `KDDC` (5 KS wind farms vs. 71 dBZ supercell TDS, `thr=0.50`):**
     - **Wind-farm recall:** **`98.5%`** (`89.8%` cleanly blanked) vs. Classical Fuzzy CMD `92.1%` / Naive $\rho_{hv}$ `68.7%`.
       Per-farm: `WF1 Cimarron East` **`100.0%`**, `WF2 Cimarron West` **`100.0%`**, `WF3 Ensign` **`90.9%`**, `WF4 Spearville` **`98.9%`**, `WF5 Bucklin SE Embedded` **`100.0%`** (vs. Fuzzy CMD `76.6%`).
     - **Supercell core carveout ($Z \ge 45$ dBZ):** **`0.2%`** (vs. Fuzzy CMD `7.2%` — 36× lower).
     - **Low-$\rho_{hv}$ Hail / Tornado Debris Signature carveout:** **`0.3%`** (vs. Fuzzy CMD **`29.9%`** — **100× lower**; and at `thr=0.65`: `97.1%` WF recall at **`0.1%`** TDS FP vs. Fuzzy CMD's `49.3%` TDS FP at `97.1%` recall — **493× lower**!).
   - **Edge Footprint & Latency (`(1, 10, 720, 512)` full sweep):** `3.774M` params (`15.1 MB` FP32 / `7.55 MB` FP16 / `3.77 MB` INT8), `105.6 GMACs`, **`56.5 ms`** BF16 / **`56.9 ms`** FP16 GPU (`608 MB` VRAM), **`572.2 ms`** ONNX FP32 CPU (`15.41 MB`), **`623.0 ms`** ONNX INT8 CPU (**`4.32 MB`**).
3. **Saved Outputs (`out/day4/`):**
   - `attenuation_metrics.json`, `clutter_metrics.json`
   - `kfws_attenuation_ai_showdown.png`, `kfws_attenuation_ai_radial.png`, `kddc_attenuation_ai_showdown.png`
   - `kddc_clutter_ai_showdown.png`, `kddc_clutter_pareto_breakthrough.png`
   - `checkpoints/{attenuation,clutter}_polar_unet.pt` + `checkpoints/onnx/clutter_unet_{fp32,int8}.onnx` (gitignored).
4. **Tests:** `tests/test_day4_models.py` added; full `pytest` suite **20/20 passing**.

## Next Steps (Week 4 Interactive Showcase & Outreach)
1. Fold Day 4 AI+Physics results (before/after sweeps, KDDC Pareto breakthrough chart, KFWS radial blind-zone recovery, and FP16/ONNX/INT8 edge-latency table) into the interactive GitHub Pages showcase (`scripts/build_report.py` / `scripts/build_showcase.py` → `docs/index.html`).
2. Begin Wave 1/2 discovery & executive outreach armed with the live clickable before/after demo.
