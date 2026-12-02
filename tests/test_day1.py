"""Unit and smoke tests for Day 1 NEXRAD loader and attenuation forward physics."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weather_dsp.nexrad import load_nexrad_sweep
from weather_dsp.physics import KU_BAND, X_BAND, simulate_band_attenuation


def test_attenuation_physics_monotonic_and_band_ordering() -> None:
    rng_km = np.arange(0.5, 100.5, 0.25)
    # 10-ray synthetic heavy rain band (50 dBZ between 20 and 50 km)
    z = np.ma.masked_all((10, len(rng_km)), dtype=np.float64)
    zdr = np.ma.masked_all((10, len(rng_km)), dtype=np.float64)
    in_rain = (rng_km >= 20.0) & (rng_km <= 50.0)
    z[:, in_rain] = 50.0
    zdr[:, in_rain] = 2.0

    obs_x = simulate_band_attenuation(z, zdr, rng_km, band=X_BAND)
    obs_ku = simulate_band_attenuation(z, zdr, rng_km, band=KU_BAND)

    # Monotonic non-decreasing two-way PIA along range
    assert np.all(np.diff(obs_x.pia_h_db, axis=1) >= -1e-12)
    assert np.all(np.diff(obs_ku.pia_h_db, axis=1) >= -1e-12)
    # Zero attenuation before rain starts
    assert np.allclose(obs_x.pia_h_db[:, rng_km < 20.0], 0.0)
    # Ku-band attenuates strictly more than X-band through heavy rain
    assert obs_ku.pia_h_db[0, -1] > 2.0 * obs_x.pia_h_db[0, -1]
    assert obs_x.pia_h_db[0, -1] > 10.0


def test_real_nexrad_volumes_load_with_split_cut_velocity() -> None:
    raw_dir = ROOT / "data" / "raw"
    files = sorted(raw_dir.glob("K*V06*"))
    assert len(files) >= 2, "Expected downloaded KDDC and KFWS NEXRAD Level-II archives"
    for f in files:
        sweep = load_nexrad_sweep(f, target_elev_deg=0.5)
        assert 0.3 <= sweep.elevation_deg <= 0.8
        assert np.ma.count(sweep.reflectivity) > 10_000
        assert np.ma.count(sweep.velocity) > 5_000
        assert np.ma.count(sweep.zdr) > 10_000
        assert np.ma.count(sweep.rho_hv) > 10_000
