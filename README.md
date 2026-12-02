# weather-radar-dsp

**Physics-Constrained AI + Software DSP for Weather Radar** (Track 1 of the 8-Week Radar Sprint).

Combines **real public NOAA NEXRAD Level-II dual-pol volumes** (Unidata/NOAA AWS Open Data) with **forward RF physics** (X-band 9.4 GHz & Ku-band 13.6 GHz two-way rain attenuation, wind-turbine/terrain clutter, and edge-quantized inference benchmarks).

## Quick Start

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy scipy matplotlib requests arm-pyart pytest
.venv/bin/python scripts/run_day1.py
.venv/bin/pytest
```

## Day 1 Outputs (`out/day1/`)
- `kddc_dualpol_ppi.png` — KDDC (Dodge City, KS) 2016-05-24 supercell + wind-farm clutter ($Z, v, Z_{DR}, \rho_{hv}$).
- `kfws_dualpol_ppi.png` — KFWS (Dallas-Fort Worth, TX) 2024-05-28 severe bow echo / hail core ($Z, v, Z_{DR}, \rho_{hv}$).
- `kfws_sband_vs_x_ku_attenuation.png` & `kddc_sband_vs_x_ku_attenuation.png` — Real S-band ground truth vs. physically forward-modeled X-band (9.4 GHz) and Ku-band (13.6 GHz) observed reflectivity + two-way $\text{PIA}_H$.
