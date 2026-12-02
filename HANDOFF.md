# Session Handoff — `weather-radar-dsp` (Week 1, Day 2)

## Current State (Completed on Day 1 — Dec 2, 2026)
- **Repo:** `/home/gheorghe/.gemini/antigravity/scratch/weather-radar-dsp` (git `main`, Python 3.12 `.venv` with `arm-pyart`, `cmweather`, `numpy`, `scipy`, `matplotlib`, `pytest`).
- **Real Public Data Cached (`data/raw/`):**
  - `KDDC20160524_232840_V06.gz` (Dodge City, KS — 71 dBZ supercell + **5 distinct wind-farm clutter clusters** with $\rho_{hv} < 0.85$).
  - `KFWS20240528_112131_V06` (Dallas–Fort Worth, TX — 64 dBZ severe bow echo + outflow velocity fold; **76.9%** of severe gates degraded ≥ 10 dB and **27.0%** extinguished below MDS at X-band).
- **Implemented Modules (`pytest` 2/2 passing):**
  - `src/weather_dsp/nexrad.py`: Public AWS S3 fetcher (`unidata-nexrad-level2`) + split-cut surveillance/Doppler azimuth-aligned loader (`DualPolSweep`).
  - `src/weather_dsp/physics.py`: $\rho_{hv}$-gated two-way $A_H(Z)$ / $\text{PIA}_H$ + range-dependent MDS forward model for X-band (9.4 GHz) and Ku-band (13.6 GHz).
  - `scripts/run_day1.py`: Generates 4-panel dual-pol PPIs and S-band vs. X/Ku-band attenuation figures in `out/day1/`.
- **Sprint HQ Tracker:** `/home/gheorghe/.gemini/antigravity/scratch/radar-sprint-hq/PLAN.md` & `DAILY_LOG.md`.

## Immediate Next Task (Day 2 — Classical DSP Baselines)
Build honest, physics-standard **classical DSP baselines** before training our Week 3 AI-physics model on the RTX 5070:

1. **Classical X-Band Attenuation Recovery (`src/weather_dsp/attenuation_baselines.py`):**
   - Forward-simulate realistic noisy X-band $\Phi_{DP}$ along each radial from the true S-band rain field ($\Phi_{DP,X}(r) \approx 2\int K_{DP,X}(s)\,ds + \text{noise}$).
   - Implement **Hitschfeld–Bordan** (to show classic numerical instability!) and **ZPHI** (Testud et al. 2000 — $\Phi_{DP}$-constrained specific attenuation recovery $A_H(r)$) + differential attenuation $Z_{DR}$ correction.
   - Benchmark on `KFWS` and `KDDC` against S-band ground truth: quantify **reflectivity RMSE, bias, and severe-core recovery** inside surviving gates vs. where signal falls below MDS (exposing the exact gap AI+physics can close!).

2. **Classical Dual-Pol Wind-Farm & Non-Meteorological Clutter Excision (`src/weather_dsp/clutter_baselines.py`):**
   - Implement fuzzy-logic / dual-pol texture clutter classifier (using $\rho_{hv}$, $\text{SD}(Z_{DR})$, $\text{SD}(\Phi_{DP})$, local $Z$ texture, and near-zero/erratic velocity variance) + classical spatial interpolation/inpainting baseline.
   - Benchmark on `KDDC` (5 real wind farms next to a 71 dBZ supercell): show where classical clutter masks **clean wind farms vs. where they falsely carve out hail cores / tornado debris signatures** (low $\rho_{hv}$ meteorological edge cases!).

3. **Outputs & Verification:**
   - Save side-by-side comparison PNGs in `out/day2/` (Raw X-band → Hitschfeld–Bordan → ZPHI → S-band Ground Truth; and Raw KDDC → Classical Clutter Excision → Clutter Mask vs. Supercell Hail/Debris).
   - Save quantitative baseline scorecard to `out/day2/baseline_metrics.json`.
   - Add unit + regression tests in `tests/test_day2_baselines.py` and update `/home/gheorghe/.gemini/antigravity/scratch/radar-sprint-hq/DAILY_LOG.md`.
