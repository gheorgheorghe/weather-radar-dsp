"""Public NOAA NEXRAD Level-II fetching and split-cut dual-pol sweep loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import requests
import numpy as np
import pyart

S3_BASE_URL = "https://unidata-nexrad-level2.s3.amazonaws.com"


@dataclass
class DualPolSweep:
    site: str
    timestamp: str
    elevation_deg: float
    azimuth_deg: np.ndarray        # (n_rays,)
    range_km: np.ndarray           # (n_gates,)
    x_km: np.ndarray               # (n_rays, n_gates)
    y_km: np.ndarray               # (n_rays, n_gates)
    reflectivity: np.ma.MaskedArray
    velocity: np.ma.MaskedArray
    zdr: np.ma.MaskedArray
    rho_hv: np.ma.MaskedArray
    phi_dp: np.ma.MaskedArray


def fetch_nexrad_key(s3_key: str, dest_dir: Path) -> Path:
    """Download a NEXRAD Level-II archive from public Unidata/NOAA AWS S3."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / Path(s3_key).name
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path
    url = f"{S3_BASE_URL}/{s3_key.lstrip('/')}"
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        tmp_path = out_path.with_suffix(out_path.suffix + ".part")
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
        tmp_path.replace(out_path)
    return out_path


def _find_split_cut_pair(radar: pyart.core.Radar, target_elev_deg: float = 0.5) -> tuple[int, int]:
    """Return (surveillance_sweep, doppler_sweep) indices near target elevation.

    On NEXRAD split-cut VCPs (including SAILS/MRLE), Doppler-only cuts contain
    short-range reflectivity + velocity but zero dual-pol (`Z_DR`, `rho_hv`, `Phi_DP`).
    Always prefer a surveillance sweep with populated dual-pol fields and pair it
    with the closest-elevation (and nearest-in-time) Doppler sweep.
    """
    n_sweeps = radar.nsweeps
    elevs = [float(np.median(radar.get_elevation(i))) for i in range(n_sweeps)]

    has_zdr_field = "differential_reflectivity" in radar.fields
    has_rho_field = "cross_correlation_ratio" in radar.fields

    dualpol_surv_candidates = []
    refl_candidates = []
    vel_candidates = []
    for i in range(n_sweeps):
        r_data = radar.get_field(i, "reflectivity")
        v_data = radar.get_field(i, "velocity")
        r_valid = int(np.ma.count(r_data))
        v_valid = int(np.ma.count(v_data))
        zdr_valid = int(np.ma.count(radar.get_field(i, "differential_reflectivity"))) if has_zdr_field else 0
        rho_valid = int(np.ma.count(radar.get_field(i, "cross_correlation_ratio"))) if has_rho_field else 0
        elev_err = abs(elevs[i] - target_elev_deg)
        if r_valid > 1000:
            refl_candidates.append((elev_err, i, r_valid))
            if zdr_valid > 1000 and rho_valid > 1000:
                dualpol_surv_candidates.append((elev_err, i, r_valid))
        if v_valid > 1000:
            vel_candidates.append((elev_err, i, v_valid))

    if not refl_candidates:
        raise ValueError("No valid reflectivity sweep found in NEXRAD volume.")

    pool = dualpol_surv_candidates if dualpol_surv_candidates else refl_candidates
    # Prefer closest elevation (within 0.15 deg bucket) and earliest/fullest surveillance cut
    surv_idx = min(pool, key=lambda t: (round(t[0] / 0.15), round(t[0], 2), -t[2], t[1]))[1]

    if not vel_candidates:
        return surv_idx, surv_idx
    # Prefer Doppler sweep matching surveillance elevation and closest in sweep index (same split-cut pair)
    surv_elev = elevs[surv_idx]
    dopp_idx = min(
        vel_candidates,
        key=lambda t: (round(abs(elevs[t[1]] - surv_elev), 1), abs(t[1] - surv_idx), -t[2]),
    )[1]
    return surv_idx, dopp_idx


def _align_velocity_to_surveillance(
    radar: pyart.core.Radar, surv_idx: int, dopp_idx: int
) -> np.ma.MaskedArray:
    """Align Doppler-cut velocity onto the surveillance-cut azimuth/range grid."""
    if surv_idx == dopp_idx:
        return radar.get_field(dopp_idx, "velocity").copy()

    az_s = radar.get_azimuth(surv_idx) % 360.0
    az_d = radar.get_azimuth(dopp_idx) % 360.0
    vel_d = radar.get_field(dopp_idx, "velocity")

    # Nearest-azimuth match (circular distance on 0..360 deg)
    diff = np.abs(az_s[:, None] - az_d[None, :])
    diff = np.minimum(diff, 360.0 - diff)
    nearest = np.argmin(diff, axis=1)
    aligned = vel_d[nearest, :]

    # Match gate count if needed
    n_gates_s = radar.get_field(surv_idx, "reflectivity").shape[1]
    if aligned.shape[1] < n_gates_s:
        pad = np.ma.masked_all((aligned.shape[0], n_gates_s - aligned.shape[1]), dtype=aligned.dtype)
        aligned = np.ma.concatenate([aligned, pad], axis=1)
    elif aligned.shape[1] > n_gates_s:
        aligned = aligned[:, :n_gates_s]
    return aligned


def load_nexrad_sweep(path: Path, target_elev_deg: float = 0.5) -> DualPolSweep:
    """Read a NEXRAD Level-II archive and extract paired 0.5-deg dual-pol + Doppler fields."""
    radar = pyart.io.read_nexrad_archive(str(path))
    surv_idx, dopp_idx = _find_split_cut_pair(radar, target_elev_deg=target_elev_deg)

    az = np.asarray(radar.get_azimuth(surv_idx), dtype=np.float64)
    rng_km = np.asarray(radar.range["data"], dtype=np.float64) / 1000.0
    elev_deg = float(np.median(radar.get_elevation(surv_idx)))

    # Sort rays monotonically by azimuth for clean plotting & radial operations
    order = np.argsort(az % 360.0)
    az = (az[order]) % 360.0

    def _get(field: str, idx: int) -> np.ma.MaskedArray:
        if field not in radar.fields:
            return np.ma.masked_all((len(order), len(rng_km)), dtype=np.float32)
        return radar.get_field(idx, field)[order, :]

    refl = _get("reflectivity", surv_idx)
    vel = _align_velocity_to_surveillance(radar, surv_idx, dopp_idx)[order, :]
    zdr = _get("differential_reflectivity", surv_idx)
    rho = _get("cross_correlation_ratio", surv_idx)
    phi = _get("differential_phase", surv_idx)

    # Polar -> Cartesian (x=East, y=North) in km
    az_rad = np.deg2rad(az)[:, None]
    cos_e = np.cos(np.deg2rad(elev_deg))
    x_km = rng_km[None, :] * cos_e * np.sin(az_rad)
    y_km = rng_km[None, :] * cos_e * np.cos(az_rad)

    site = radar.metadata.get("instrument_name", Path(path).name[:4])
    if isinstance(site, bytes):
        site = site.decode("utf-8", errors="ignore")
    ts = radar.time.get("units", "").replace("seconds since ", "")

    return DualPolSweep(
        site=str(site).strip(),
        timestamp=ts,
        elevation_deg=elev_deg,
        azimuth_deg=az,
        range_km=rng_km,
        x_km=x_km,
        y_km=y_km,
        reflectivity=refl,
        velocity=vel,
        zdr=zdr,
        rho_hv=rho,
        phi_dp=phi,
    )
