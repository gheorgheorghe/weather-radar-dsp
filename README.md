# weather-radar-dsp

**Physics-Constrained AI + Software DSP for Weather Radar** (Track 1 of the 8-Week Radar Sprint).

Combines **real public NOAA NEXRAD Level-II dual-pol volumes** (Unidata/NOAA AWS Open Data) with **forward RF physics** (X-band 9.4 GHz & Ku-band 13.6 GHz two-way rain attenuation, wind-turbine/terrain clutter, and edge-quantized inference benchmarks).

## Quick Start

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy scipy matplotlib requests arm-pyart pillow pytest
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python scripts/run_day1.py
.venv/bin/python scripts/run_day2.py
.venv/bin/python scripts/run_day3.py
.venv/bin/python scripts/build_report.py   # -> out/report.html (running interactive report)
.venv/bin/pytest
```

## Running Project Report (`out/report.html` & GitHub Pages)
- **Live Report:** https://gheorgheorghe.github.io/weather-radar-dsp/ (`docs/index.html`, mirrored from `out/report.html`)
- **`out/report.html`** — Single-file Observatory Light interactive HTML report (Plotly.js + KaTeX + Web-Mercator Carto basemaps) covering:
  - **Day 1:** Georeferenced `KDDC` & `KFWS` radar overlays on real maps cross-verified against **874 USGS USWTDB wind turbines** ($\le 2016$) and **112 NOAA SPC storm reports** (`data/external/`).
  - **Day 2:** Interactive 1D radial physics anatomy (Hitschfeld–Bordan divergence vs. ZPHI stability vs. below-MDS extinction wall), 2D spatial attenuation recovery, and the `KDDC` wind-farm clutter vs. Tornado Debris Signature (TDS) Pareto wall.
  - **Day 3:** 11-volume site-disjoint NEXRAD dataset explorer, 7-step S-band $\to$ X-band forward dBZ/$\Phi_{DP}$ physics pipeline, polar patch `(64 az × 512 range)` zero-leakage QA, and synthetic vs. real `KDDC` wind-farm calibration.

## Day 1 Outputs (`out/day1/`)
- `kddc_dualpol_ppi.png` — KDDC (Dodge City, KS) 2016-05-24 supercell + wind-farm clutter ($Z, v, Z_{DR}, \rho_{hv}$).
- `kfws_dualpol_ppi.png` — KFWS (Dallas-Fort Worth, TX) 2024-05-28 severe bow echo / hail core ($Z, v, Z_{DR}, \rho_{hv}$).
- `kfws_sband_vs_x_ku_attenuation.png` & `kddc_sband_vs_x_ku_attenuation.png` — Real S-band ground truth vs. physically forward-modeled X-band (9.4 GHz) and Ku-band (13.6 GHz) observed reflectivity + two-way $\text{PIA}_H$.

## Day 2 Outputs (`out/day2/`) — Classical DSP Baselines
- `kfws_attenuation_recovery_comparison.png` & `kddc_attenuation_recovery_comparison.png` — Raw noisy X-band $\to$ Hitschfeld–Bordan (classic instability) $\to$ ZPHI ($\Phi_{DP}$-constrained recovery) $\to$ S-band ground truth with extinguished MDS blind-zone contours.
- `kfws_radial_diagnostics.png` — 1D radial physics trace ($Z$, noisy vs. isotonic $\Phi_{DP}$, and two-way $\text{PIA}_H$) exposing both Hitschfeld–Bordan divergence and the MDS extinction wall.
- `kddc_clutter_excision_comparison.png` & `kddc_clutter_zoom_tradeoff.png` — Dual-pol fuzzy-logic CMD wind-farm clutter excision + spatial inpainting across 5 Kansas wind farms vs. false carveout on the adjacent Dodge City supercell Tornado Debris Signature / hail core (including classical Pareto sweep).
- `baseline_metrics.json` — Quantitative baseline scorecard for Week 3 AI+Physics comparisons.

## Day 3 Outputs (`out/day3/` & `data/processed/`) — Multi-Volume Dataset & Synthetic Ground-Truth Pipeline
- `multi_volume_gallery.png` — 11 real public NOAA NEXRAD Level-II volumes across strictly site- and event-disjoint `train` (7 sites: `KTLX, KICT, KDMX, KOAX, KHGX, KLOT, KBMX`), `val` (2 sites: `KLSX, KLBB`), and held-out `test` (`KFWS, KDDC`) splits, standardized onto `(720, 512)` polar grids (`2.125–129.875 km`).
- `attenuation_patch_qa.png` — Full-range `(7, 64, 512)` polar sector QA confirming zero below-MDS input leakage across all 7 channels (`Z_obs_X, Z_DR_obs_X, Phi_DP_obs_X, rho_hv, mds_margin, ZPHI_prior_Z, valid_mask`) against clean S-band `[Z_true, PIA_H_true]`.
- `synthetic_windfarm_qa.png` — KDDC-calibrated synthetic wind-farm turbine generator (clear-air + storm-embedded clusters with exact masks, clean supervision masks, and intact supercell hail/TDS hard negatives) compared empirically against the 5 real `KDDC` wind farms.
- `dataset_summary.json` — Full manifest, per-volume ZPHI baseline metrics, synthetic wind-farm calibration QA, and RTX 5070 PyTorch `cu128` `DataLoader` readiness stats.
