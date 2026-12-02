# Session Handoff — `weather-radar-dsp` (Day 4 / Week 3 AI+Physics Training Ready)

## Current State (Completed on Days 1–3 — Dec 2, 2026)
- **Repo:** `/home/gheorghe/.gemini/antigravity/scratch/weather-radar-dsp` (git `main`, Python 3.12 `.venv` with `torch==2.11.0+cu128`, `arm-pyart`, `cmweather`, `numpy`, `scipy`, `matplotlib`, `pytest`).
- **GPU Verified:** `NVIDIA GeForce RTX 5070 Laptop GPU` (CUDA 12.8, `bfloat16` AMP verified on both `AttenuationPatchDataset` and `ClutterPatchDataset` `DataLoader`s: `115 MB` / `61 MB` peak VRAM at batch size 8).
- **11 Real Public NEXRAD Level-II Volumes Cached (`data/raw/` → standardized `(720, 512)` sweeps in `data/processed/sweeps/`):**
  - **Train (7 distinct radar sites & storm events):** `KTLX` (2013 Moore EF5), `KICT` (2022 Andover EF3), `KDMX` (2020 Iowa Derecho — 18.2% `<MDS`, 3,585 hail/TDS hard negatives), `KOAX` (2024 Elkhorn EF4), `KHGX` (2024 Houston Derecho — 19.8% `<MDS`), `KLOT` (2020 Chicago Derecho — 14.6% `<MDS`), `KBMX` (2021 Pelham AL supercell).
  - **Val (2 distinct radar sites & storm events):** `KLSX` (2021 Quad-State supercell/squall — 16.2% `<MDS`), `KLBB` (2023 Matador TX supercell — 19.6% `<MDS`).
  - **Held-Out Test (exact Day 1–2 benchmarks — strictly untouched during train/val):** `KFWS` (2024 Dallas–Fort Worth bow echo — 27.1% `<MDS`), `KDDC` (2016 Dodge City 71 dBZ supercell + 5 real KS wind farms + 5,379 TDS/hail gates).
- **Implemented Modules (`pytest` 10/10 passing):**
  - `src/weather_dsp/nexrad.py`: Public AWS S3 fetcher + dual-pol-aware split-cut surveillance/Doppler alignment (fixed SAILS Doppler-only cut selection bug on `KDMX`/`KLOT`).
  - `src/weather_dsp/physics.py`: $\rho_{hv}$-gated two-way $A_H(Z)$ / $\text{PIA}_H$ + range-dependent MDS forward model (X-band 9.4 GHz & Ku-band 13.6 GHz).
  - `src/weather_dsp/attenuation_baselines.py`: Realistic noisy X-band $\Phi_{DP}$ forward model, Hitschfeld–Bordan (1954), ZPHI (Testud et al. 2000), and quantitative evaluator.
  - `src/weather_dsp/clutter_baselines.py`: Azimuth-wrapped polar texture extractor, Dual-Pol Fuzzy-Logic CMD, polar Gaussian inpainting, and KDDC 5-wind-farm vs. supercell TDS evaluator.
  - `src/weather_dsp/dataset.py`: Strictly site- & event-disjoint multi-volume catalog, canonical `(720, 512)` polar grid standardization, zero-leakage 7-channel X-band attenuation sample builder + dual surviving/blind-zone scorer, KDDC-calibrated synthetic wind-farm injector (clear-air + storm-embedded + clean supervision mask preserving real TDS hard negatives), and PyTorch `AttenuationPatchDataset` & `ClutterPatchDataset` with circular azimuth wrap and azimuth-flip augmentation.
  - `scripts/run_day1.py`, `scripts/run_day2.py`, `scripts/run_day3.py`: Reproduce all outputs in `out/day1/`, `out/day2/`, and `out/day3/`.
- **Exported PyTorch Shards (`data/processed/patches/` & `data/processed/manifest.json`):**
  - **Attenuation (`[7, 64, 512]` full 0–130 km radial sectors):** `483` train (3 domain-randomized physics realizations/vol, 96.9 MB), `24` val (4.8 MB), `24` test (5.0 MB). Zero below-MDS leakage verified across all shards.
  - **Clutter (`[10, 64, 256]` polar patches):** `1,416` train (210.1 MB), `42` val (6.2 MB), `48` test (7.9 MB). Synthetic wind-farm calibration matches real `KDDC` 5 wind farms (`ρ_hv` 0.79 vs. 0.79, `SD(Φ_DP)` 36.9° vs. 32.6°, `SD(Z)` 8.1 vs. 10.0 dB, `SD(v)` 4.7 vs. 5.2 m/s).

## Immediate Next Task (Day 4 / Week 3 — RTX 5070 Physics-Constrained AI Models)
1. **Physics-Constrained Polar U-Net / ConvNeXt for X-Band Attenuation Recovery (`src/weather_dsp/models_attenuation.py`):**
   - Train on `attenuation_train.npz` (selecting checkpoint on `attenuation_val.npz`), leveraging circular-azimuth convolutions (`padding_mode='circular'` along azimuth!), monotonic cumulative $\text{PIA}_H$ head ($A_H \ge 0 \implies \text{PIA}_H = 2\int A_H\,dr$), and MDS extinction physics inequality (`Z_pred - PIA_pred <= MDS(r)` inside extinguished blind zones).
   - Benchmark zero-shot on held-out `KFWS` & `KDDC` against ZPHI across **both surviving gates AND extinguished `<MDS` blind zones**.
2. **Polar Context U-Net for Wind-Farm Clutter Excision & Embedded-Clutter Inpainting (`src/weather_dsp/models_clutter.py`):**
   - Train on `clutter_train.npz` with hard-negative upweighting on `storm_tds_mask` and clean `supervision_mask` + masked L1 inpainting loss on `embedded_clutter_mask` (`z_clean_dbz`).
   - Benchmark zero-shot on the 5 real `KDDC` wind farms vs. supercell TDS Pareto curve (target: $\ge 95\%$ wind-farm recall with $<5\%$ hail/TDS carveout!).
3. **Edge-Latency Benchmark:** Export FP16 / ONNX / INT8 inference timings (ms per full 720×512 PPI sweep) alongside accuracy for the Week 4 interactive web showcase.
