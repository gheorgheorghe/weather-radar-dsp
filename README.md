# weather-radar-dsp

**Physics-Constrained AI + Software DSP for Weather Radar** (Track 1 of the 8-Week Radar Sprint).

Combines **real public NOAA NEXRAD Level-II dual-pol volumes** (11 site- and event-disjoint storms from Unidata/NOAA AWS Open Data), **real Japanese Furuno X-band dual-pol hardware scans** (`furuno_v3` & `furuno_v10`), and **forward RF physics** (X-band 9.4 GHz & Ku-band 13.6 GHz two-way rain attenuation, wind-turbine/terrain clutter, and edge-quantized ONNX FP32/INT8 inference benchmarks).

## Live Interactive Deliverables (GitHub Pages)

- **Executive Interactive Showcase ("Before / After"):** https://gheorgheorghe.github.io/weather-radar-dsp/showcase.html (`docs/showcase.html`) — Audience Mode toggle (*Executive* vs. *Radar Engineer*), pixel-aligned curtain-swipe PPI comparisons (`KFWS` X-band blind-zone recovery & `KDDC` wind-farm excision vs. 71 dBZ tornadic supercell), Real Furuno X-band + Ku-band gallery, Pareto frontier, and edge latency charts.
- **Clutter-Modulation Physics, Classical MTI/GMAP & KDDC Validation Dashboard:** https://gheorgheorghe.github.io/weather-radar-dsp/clutter_modulation.html (`docs/clutter_modulation.html`, mirrored from `out/clutter_modulation/clutter_modulation_dashboard.html`) — Carbon Graphite interactive Plotly RDM/STFT/PPI dashboard comparing coherent S-band ground & rotating-turbine I/Q physics (with 4/3-Earth Probert-Jones beam-height RCS calibration), five classical MTI/IIR/Legendre/GMAP baselines, ZUBoard 1CG Stage 2 Q1.15 replay parity, independent falsification checks, and honest KDDC sim-to-real failure modes.
- **Full Engineering Report (Days 1–4 + Dual-Band v2):** https://gheorgheorghe.github.io/weather-radar-dsp/ (`docs/index.html`, mirrored from `out/report.html`) — Observatory Light interactive report (Plotly.js + KaTeX + Carto Web-Mercator basemaps) with full equation derivations, USGS/SPC external verification, 11-volume dataset QA, Section 4E Dual-Band X+Ku v1-vs-v2 ablation, and ONNX edge benchmarks.

---

## Verified Headline Scorecard (Zero-Shot Held-Out Tests)

All neural models were trained strictly on 7 site- and event-disjoint NEXRAD sites (`KTLX, KICT, KDMX, KOAX, KHGX, KLOT, KBMX`), checkpoint-selected on `KLSX`/`KLBB`, and evaluated strictly zero-shot on untouched `KFWS`, `KDDC`, and real Furuno hardware scans on canonical `(720 × 512)` polar sweeps.

### 1. X-Band (9.4 GHz) & Ku-Band (13.6 GHz) Rain Attenuation Recovery

| Held-Out Benchmark | Method | Surviving Severe RMSE (`Z≥40`) | Total Severe Rec (`≥40 dBZ`) | Blind-Zone `<MDS` Rec (`≥40 dBZ`) | Clear-Air Severe FA (`≥40`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`KFWS` X-Band** (`27.1%` `<MDS`) | Hitschfeld–Bordan (Classical) | `13.61 dB` (`266` blowup rays) | `72.9%` (`27.3%` within 5 dB) | `0.0%` | `0.000%` |
| **`KFWS` X-Band** (`27.1%` `<MDS`) | Testud ZPHI (`γ_H = 0.28`) | `1.44 dB` | `72.3%` | `0.0%` | `0.000%` |
| **`KFWS` X-Band** (`27.1%` `<MDS`) | **`PolarAttenuationUNet` v1 (X-Only)** | **`1.18 dB`** | **`91.8%`** | **`75.3%`** | **`0.000%`** |
| **`KFWS` X-Band** (`27.1%` `<MDS`) | `PolarAttenuationUNetV2` (X+Ku Dual-Band) | `1.42 dB` | `75.4%` | `11.5%` | `0.000%` |
| **`KFWS` X-Band** (`27.1%` `<MDS`) | **`PolarAttenuationUNetV3` (`ch=64` Specialist, 66-Storm A100)** | **`1.26 dB`** | **`85.7%`** | **`51.3%`** (`7.81 dB`) | **`0.000%`** |
| **`KDDC` X-Band** (`16.1%` `<MDS`) | Testud ZPHI (`γ_H = 0.28`) | `1.71 dB` | `82.9%` | `0.0%` | `0.000%` |
| **`KDDC` X-Band** (`16.1%` `<MDS`) | `PolarAttenuationUNet` v1 (X-Only) | **`1.57 dB`** | `85.5%` | `19.5%` | `0.000%` |
| **`KDDC` X-Band** (`16.1%` `<MDS`) | **`PolarAttenuationUNetV2` (X+Ku Dual-Band)** | `1.69 dB` | **`88.3%`** | **`34.5%`** | `0.148%` |
| **`KDDC` X-Band** (`16.1%` `<MDS`) | `PolarAttenuationUNetV3` (`ch=64` Specialist, 66-Storm A100) | `1.58 dB` | `85.5%` | `19.4%` (`11.88 dB`) | `0.136%` |
| **`KFWS` Ku-Band** (`66.3%` `<MDS`) | Classical Ku-ZPHI (`γ_H = 0.52`) | `1.74 dB` (`1.77 dB` Day 4 ref) | `33.4%` (`33.5%`) | `0.0%` | `0.000%` |
| **`KFWS` Ku-Band** (`66.3%` `<MDS`) | `PolarAttenuationUNet` v1 (Zero-Shot X→Ku) | **`1.47 dB`** | `33.2%` | `0.0%` | `0.000%` |
| **`KFWS` Ku-Band** (`66.3%` `<MDS`) | `PolarAttenuationUNetV2` (X+Ku Dual-Band) | `1.66 dB` | `55.2%` | `33.0%` | `0.000%` |
| **`KFWS` Ku-Band** (`66.3%` `<MDS`) | **`PolarAttenuationUNetV3` (`ch=64` Specialist + KuCal)** | `1.50 dB` | **`66.6%`** | **`50.6%`** (`9.06 dB`) | **`0.000%`** |
| **`KDDC` Ku-Band** (`41.0%` `<MDS`) | Classical Ku-ZPHI (`γ_H = 0.52`) | `2.61 dB` (`2.62 dB` Day 4 ref) | `57.4%` | `0.0%` | `0.000%` |
| **`KDDC` Ku-Band** (`41.0%` `<MDS`) | `PolarAttenuationUNet` v1 (Zero-Shot X→Ku) | `2.57 dB` | `57.1%` | `0.0%` | `0.000%` |
| **`KDDC` Ku-Band** (`41.0%` `<MDS`) | `PolarAttenuationUNetV2` (X+Ku Dual-Band) | `2.59 dB` | `74.9%` | `43.1%` (`25.10 dB`) | `1.776%` |
| **`KDDC` Ku-Band** (`41.0%` `<MDS`) | **`PolarAttenuationUNetV3` (`ch=64` Specialist + KuCal)** | **`2.52 dB`** | `74.7%` | `42.7%` (**`19.37 dB`**) | **`1.229%`** |

> **Specialist-Head Dual-Band Resolution (`V3`):** Decoupling dedicated X-band and Ku-band refinement towers (`PolarAttenuationUNetV3`, trained on 66 site-disjoint CONUS storms on A100 + frozen-backbone `ku_head` convective calibration with 0-bit drift on X-band) resolves `v2`'s X-band regression (`KFWS` X-band `<MDS` `11.5% → 51.3%`, `7.81 dB` RMSE; real Furuno X-band `r = 0.609 → 0.857`, `100.0%` MDS) while pushing `KFWS` Ku-band to **`66.6%` all-severe (`50.6% <MDS`, `9.06 dB` RMSE, `0.000%` FA)** and cutting `KDDC` Ku-band RMSE `-5.73 dB` (`25.10 → 19.37 dB`).

### 2. Real-Hardware Furuno X-Band Sim-to-Real Transfer *(Zero-Shot, Real Empirical Scans)*

| Real Hardware Sweep | Method | PIA vs. `0.28·ΔΦ_DP` (`ρ_hv≥0.92`) | Surviving vs. ZPHI (`Z≥35`) | Far-Side Gain (`K_DP≥3 °/km`) | Physics / Clear-Air FA |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`furuno_v3_convective`** (`7.8°`, `61.0 dBZ`, `ΔΦ_DP=81.9°`) | Classical ZPHI | `r = 0.961` (`2.07 dB`) | Reference | `+13.09 dB` (`51.0%` `≥40 dBZ`) | Monotonic, `0.000%` FA |
| **`furuno_v3_convective`** | **`PolarAttenuationUNet` v1 (Zero-Shot)** | **`r = 0.910` (`2.70 dB`)** | **`0.27 dB` RMSE** | **`+12.53 dB` (`48.8%` `≥40 dBZ`)** | **`100.0%` MDS · `0.000%` FA (`≥15/≥40`)** |
| **`furuno_v3_convective`** | `PolarAttenuationUNetV2` (Zero-Shot) | `r = 0.609` (`5.46 dB`) | `0.39 dB` RMSE | `+13.09 dB` (`51.0%` `≥40 dBZ`) | `94.1%` MDS · `0.000%` severe FA |
| **`furuno_v10_low_elev`** (`0.5°`, clutter-heavy) | **`PolarAttenuationUNet` v1 (Zero-Shot)** | Sparse rain (`448` gates) | `0.53 dB` RMSE | N/A (`0` gates `K_DP≥3`) | **`99.58%` MDS · `0.000%` FA (`≥15/≥40`)** |

### 3. Wind-Farm Clutter Excision vs. Tornadic Supercell Preservation (`KDDC`, Real Empirical NEXRAD)

Evaluated zero-shot across **5 real USGS-verified Kansas wind farms** (`546` turbines in the 5 ROIs / `874` within 100 km standing $\le 2016$, `1,562` gates `Z≥25 dBZ`) directly adjacent to the **71 dBZ Dodge City tornadic supercell** (`5,071` low-`ρ_hv` hail/TDS gates, `23,151` core gates `Z≥45 dBZ`):

| Method (`KDDC` Real Sweep) | Overall WF Recall (`Z≥25`) | Embedded `WF5 Bucklin SE` | Supercell Core FP (`Z≥45`) | Hail / TDS Carveout (`ρ_hv<0.88`) |
| :--- | :---: | :---: | :---: | :---: |
| Naive `ρ_hv < 0.88` | `68.7%` | `37.9%` | `21.9%` | `100.0%` |
| Fuzzy-Logic CMD (`thr = 0.45`) | `92.1%` | `76.6%` | `7.2%` | `29.9%` |
| Fuzzy-Logic CMD (`thr = 0.35`, matched recall) | `97.1%` | — | `13.7%` | `49.3%` |
| **`PolarClutterUNet` (`thr = 0.50`)** | **`98.5%`** | **`100.0%`** | **`0.2%`** | **`0.3%` (`100×` cut)** |
| **`PolarClutterUNet` (`thr = 0.65`, matched recall)** | **`97.1%`** | **`99.3%`** | **`0.1%`** | **`0.1%` (`493×` cut)** |

### 4. Edge Compute Latency & Footprint (`720 × 512` = `368,640` Gates / Sweep)

Measured on **NVIDIA GeForce RTX 5070 Laptop GPU** (`cu128`) and local CPU (`OMP_NUM_THREADS=2`, ONNX Runtime opset 17 FP32 + INT8 dynamic quantization):

| Model | Params / GMACs | RTX 5070 BF16 / FP16 | Peak FP16 VRAM | ONNX CPU FP32 | ONNX CPU INT8 | ONNX Footprint (FP32 / INT8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PolarAttenuationUNet` v1** (X-Band) | `3.775M` / `105.90` | `57.6 ms` / `58.3 ms` | `629.4 MB` | `1,412.0 ms` *(Day 5 Hillis–Steele)* | `1,121.9 ms` (`3.57× RT`) | `16.92 MB` / `5.61 MB` |
| **`PolarAttenuationUNetV2`** (X+Ku Dual-Band) | `3.819M` / `106.44` | `59.7 ms` / `58.9 ms` | `644.4 MB` | **`700.2 ms`** | **`826.6 ms`** | **`17.12 MB` / `5.71 MB`** |
| **`PolarClutterUNet`** (Wind-Farm Excision) | `3.774M` / `105.57` | `56.5 ms` / `56.9 ms` | `608.0 MB` | **`572.2 ms`** | **`623.0 ms`** | **`15.41 MB` / `4.32 MB`** |

### 5. Day 5 — End-to-End 2-Stage Pipeline & Blind Second-Site `KDYX` Validation

Unified production inference in `WeatherRadarDSPPipeline` (`src/weather_dsp/pipeline.py`) couples **Stage 1 (`PolarClutterUNet`) → Stage 2 (band-routed `v1` X-band / `v2` Ku-band)** with zero-retraining opset-17 ONNX FP32/INT8 exports (`Hillis–Steele` prefix-max `cummax` diff = `0.0`, `4.2×10⁻⁵ dB` surviving FP32 parity, `0.071 dB` INT8 MAE) and strict physics guardrails (`out/day5_pipeline/pipeline_metrics.json`, `out/day5_blind_kdyx/kdyx_blind_metrics.json`):

- **Combined 2-Stage Real-Time Throughput (`720 × 512` vs. `4,000 ms` WSR-88D sweep budget):**
  - **GPU BF16 / FP16 (RTX 5070 Laptop):** **`112.2 ms`** (`35.65× RT` X-band `v1` BF16) / **`111.3 ms`** (`35.96× RT` X-band FP16) / **`111.1 ms`** (`36.01× RT` Ku-band `v2` BF16), peak VRAM `669.8–672.7 MB`.
  - **Edge CPU ONNX INT8 (`OMP_NUM_THREADS=2`, 0 VRAM):** **`2,095 ms`** (**`1.91× RT`**) in **`9.93 MB`** combined (`4.32 MB` Stage 1 + `5.61 MB` Stage 2 `v1`; Ku-band `v2`: `2,118 ms` = `1.89× RT` in `10.03 MB`).
- **Coupled `KDDC` Wind-Farm + X-Band Attenuation Cascade:**
  - Un-excised Stage 2 alone turns turbine backscatter spikes into severe downrange phantom attenuation (`10.54 dB` mean spurious PIA, **`94.03%`** downrange clear-air false echoes `Z≥15 dBZ`).
  - Full 2-stage cascade achieves **`98.9%`** wind-farm suppression (`0.1%` TDS false carveout vs. `7.7%` Classical Fuzzy CMD), slashing downrange phantom PIA by **`-83.0%`** (`10.54 → 1.79 dB`; **`-83.4%`**, `1.75 dB` with default neighbor-support gate) and downrange phantom echoes **`94.03% → 0.00%`**, while preserving `1.87 dB` surviving severe RMSE and `22.8%` below-MDS blind-zone recovery (`≥40 dBZ`).
- **Blind Zero-Shot Second-Site `KDYX` (Sweetwater/Roscoe, TX — `2,064` Real USGS Turbines `≤100 km`, `32` Wind Farms):**
  - Strictly disjoint unseen NEXRAD site (`1,935` USGS-colocated turbine gates `Z≥25 dBZ`): zero-shot `PolarClutterUNet` (`t=0.50`) achieves **`100.0%` (`1,935/1,935`)** excision recall (vs. `95.6%` Fuzzy CMD `t=0.45` leaving `64.0 dBZ` and `84.5%` Naive `ρ_hv < 0.88` leaving `68.5 dBZ`; `100.0%` vs. `28.0%` on high-`ρ_hv` Hackberry) with **`0.00%`** false carveout on the ESE convective storm (`Z≥40`, `Z≥45`, and all `1,946` ESE rain gates `Z≥15, ρ_hv≥0.92`).
  - **Failure Mode Found & Closed:** On ultra-dense Texas mega-clusters, the raw neural `weather_behind` head over-inpainted `90/1,935` (`4.7%`) clear-air turbine gates (`95.3%` cleanly blanked, up to `28.2 dBZ` phantom echoes). Adding the non-clutter meteorological neighbor-support gate (`use_neighbor_support_gate=True`, default in `WeatherRadarDSPPipeline`) cures this to **`100.0%` (`1,935/1,935`) clean blanking (`0` phantom echoes)** while keeping `KDDC WF5 Bucklin SE` embedded-storm inpainting (`48/48` gates) 100% intact (`KDDC` real sweep clean blanking `89.8% → 92.6%`). *(Caveat: `KDYX20240502_003030_V06` has `0` low-`ρ_hv` hail/TDS gates inside 130 km, so TDS preservation remains anchored on held-out `KDDC`.)*

---

## Reproducible Quick Start & Full Pipeline Commands

### Environment Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy scipy matplotlib requests arm-pyart cmweather pillow pytest onnx onnxruntime
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
```

### Run Pipeline Stages (Days 1–4, Dual-Band v2, Real Furuno X/Ku, Deliverables & Tests)

```bash
# Day 1: Real NEXRAD S-band -> X/Ku-band forward attenuation & dual-pol PPIs
OMP_NUM_THREADS=2 .venv/bin/python scripts/run_day1.py

# Day 2: Classical DSP baselines (Hitschfeld-Bordan, Testud ZPHI, Fuzzy-Logic CMD + Pareto sweep)
OMP_NUM_THREADS=2 .venv/bin/python scripts/run_day2.py

# Day 3: 11-volume site-disjoint NEXRAD dataset + synthetic wind-farm QA
OMP_NUM_THREADS=2 .venv/bin/python scripts/run_day3.py

# Day 4: Train circular-azimuth PolarAttenuationUNet (v1) & PolarClutterUNet on GPU
OMP_NUM_THREADS=2 .venv/bin/python scripts/train_attenuation.py
OMP_NUM_THREADS=2 .venv/bin/python scripts/train_clutter.py

# Real Furuno X-band hardware zero-shot transfer & Ku-band 13.6 GHz stress test
OMP_NUM_THREADS=2 .venv/bin/python scripts/run_real_xband_eval.py

# Dual-Band X+Ku v2 dataset build, training, ONNX FP32/INT8 export & evaluation
OMP_NUM_THREADS=2 .venv/bin/python scripts/build_v2_dataset.py
OMP_NUM_THREADS=2 .venv/bin/python scripts/train_attenuation_v2.py

# Day 5: Unified 2-stage E2E pipeline (ONNX v1 parity, coupled KDDC cascade, Furuno E2E) & blind KDYX validation
OMP_NUM_THREADS=2 .venv/bin/python scripts/run_end_to_end_pipeline.py
OMP_NUM_THREADS=2 .venv/bin/python scripts/run_blind_kdyx_validation.py

# Week 4 Interactive Showcase & Full Engineering Report (mirrored to docs/ for GitHub Pages)
OMP_NUM_THREADS=2 .venv/bin/python scripts/build_showcase.py   # -> docs/showcase.html
OMP_NUM_THREADS=2 .venv/bin/python scripts/build_report.py     # -> out/report.html & docs/index.html

# Coherent Clutter-Modulation Study, KDDC 4/3-Earth Validation, ZUBoard Q1.15 Replay & Dashboard
OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python scripts/run_clutter_modulation_study.py --output out/clutter_modulation/metrics.json
OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python scripts/build_clutter_modulation_dashboard.py \
  --metrics out/clutter_modulation/metrics.json \
  --output out/clutter_modulation/clutter_modulation_dashboard.html \
  --docs-mirror docs/clutter_modulation.html
OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python scripts/run_zuboard_clutter_replay.py --mode auto

# Complete automated test suite (Days 1–5, v2, Real X/Ku, E2E Pipeline, Blind KDYX, Showcase, Report)
OMP_NUM_THREADS=2 .venv/bin/pytest -v tests/
```

---

## Project Output Structure

- `out/day1/` — Real `KDDC` & `KFWS` dual-pol PPIs, S-band vs. X/Ku forward attenuation, `summary.json`.
- `out/day2/` — Classical Hitschfeld–Bordan / ZPHI / Fuzzy-CMD comparisons, radial diagnostics, `baseline_metrics.json`.
- `out/day3/` & `data/processed/` — 11-volume site-disjoint NEXRAD gallery, zero-leakage polar patch QA, synthetic wind-farm calibration, `dataset_summary.json`.
- `out/day4/` — `PolarAttenuationUNet` v1 & `PolarClutterUNet` checkpoints, ONNX FP32/INT8 exports, showdown figures, `attenuation_metrics.json`, `clutter_metrics.json`.
- `out/day4_real_xband/` — Real Japanese Furuno X-band (`v3`/`v10`) & Ku-band (`KFWS`/`KDDC`) validation figures and `real_xband_metrics.json` (including `multiband_v2`).
- `out/day4_v2/` — Dual-Band X+Ku `PolarAttenuationUNetV2` checkpoint, ONNX FP32/INT8 exports (`17.12 MB` / `5.71 MB`), v1-vs-v2 ablation figures, `attenuation_v2_metrics.json`.
- `out/day5_pipeline/` — End-to-end 2-stage cascade verification (`kddc_e2e_cascade.png`, `pipeline_metrics.json`), specialist v1 ONNX FP32/INT8 parity, and combined GPU/CPU throughput benchmarks.
- `out/day5_blind_kdyx/` — Blind zero-shot second-site `KDYX` Texas wind-farm validation against `2,064` real USGS USWTDB turbines (`kdyx_blind_generalization.png`, `kdyx_blind_metrics.json`).
- `docs/showcase.html` & `docs/index.html` (`out/report.html`) — Self-contained interactive HTML deliverables published to GitHub Pages.
