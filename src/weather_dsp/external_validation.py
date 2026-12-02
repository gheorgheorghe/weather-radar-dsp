"""External ground-truth validation fetchers: USGS USWTDB wind turbines & NOAA SPC storm reports."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import requests

USWTDB_API = "https://energy.usgs.gov/api/uswtdb/v1/turbines"
SPC_BASE = "https://www.spc.noaa.gov/climo/reports"

# Radar coordinates from NEXRAD Level-II volume headers
RADAR_SITES = {
    "KDDC": {"name": "Dodge City, KS", "lat": 37.760834, "lon": -99.968887, "alt_m": 813.0},
    "KFWS": {"name": "Dallas-Fort Worth, TX", "lat": 32.573002, "lon": -97.303146, "alt_m": 236.0},
}


def latlon_to_radar_km(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    """Local tangent-plane offset (x_east_km, y_north_km) from radar (lat0, lon0)."""
    y_km = (lat - lat0) * 111.132
    x_km = (lon - lon0) * 111.320 * math.cos(math.radians(lat0))
    return x_km, y_km


def radar_km_to_latlon(x_km, y_km, lat0: float, lon0: float):
    """Inverse local tangent-plane mapping from (x_east_km, y_north_km) to (lat, lon)."""
    lat = lat0 + y_km / 111.132
    lon = lon0 + x_km / (111.320 * math.cos(math.radians(lat0)))
    return lat, lon


def fetch_kddc_usgs_turbines(cache_path: Path, max_year: int = 2016, max_range_km: float = 100.0) -> list[dict]:
    """Fetch & cache real USGS USWTDB turbines standing within max_range_km of KDDC on or before max_year."""
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    site = RADAR_SITES["KDDC"]
    params = (
        "t_state=eq.KS"
        "&ylat=gte.36.8&ylat=lte.38.7"
        "&xlong=gte.-101.2&xlong=lte.-98.8"
        "&select=case_id,p_name,p_year,p_tnum,t_hh,t_rd,xlong,ylat"
    )
    resp = requests.get(f"{USWTDB_API}?{params}", timeout=25)
    resp.raise_for_status()
    raw = resp.json()

    out: list[dict] = []
    for t in raw:
        yr = t.get("p_year")
        if yr is None or int(yr) > max_year:
            continue
        lat, lon = float(t["ylat"]), float(t["xlong"])
        dx, dy = latlon_to_radar_km(lat, lon, site["lat"], site["lon"])
        r_km = math.hypot(dx, dy)
        if r_km <= max_range_km:
            out.append(
                {
                    "case_id": int(t["case_id"]),
                    "project": str(t.get("p_name") or "Unknown"),
                    "year": int(yr),
                    "hub_height_m": float(t["t_hh"]) if t.get("t_hh") is not None else None,
                    "rotor_diam_m": float(t["t_rd"]) if t.get("t_rd") is not None else None,
                    "lat": round(lat, 5),
                    "lon": round(lon, 5),
                    "x_km": round(dx, 2),
                    "y_km": round(dy, 2),
                    "range_km": round(r_km, 2),
                }
            )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def _fetch_spc_csv(yymmdd: str, kind: str) -> list[dict]:
    url = f"{SPC_BASE}/{yymmdd}_rpts_{kind}.csv"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    return list(csv.DictReader(io.StringIO(resp.text)))


def fetch_spc_reports_for_site(
    cache_path: Path,
    site_code: str,
    yymmdd_list: list[str],
    kinds: tuple[str, ...] = ("torn", "hail", "wind"),
    max_range_km: float = 120.0,
    hh_filter: set[str] | None = None,
) -> list[dict]:
    """Fetch & cache NOAA SPC storm reports within max_range_km of a radar site."""
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    site = RADAR_SITES[site_code]
    reports: list[dict] = []
    seen: set[tuple] = set()
    for yymmdd in yymmdd_list:
        for kind in kinds:
            for row in _fetch_spc_csv(yymmdd, kind):
                try:
                    lat = float(row["Lat"])
                    lon = float(row["Lon"])
                except (KeyError, TypeError, ValueError):
                    continue
                t_utc = str(row.get("Time", "")).zfill(4)
                if hh_filter is not None and t_utc[:2] not in hh_filter:
                    continue
                dx, dy = latlon_to_radar_km(lat, lon, site["lat"], site["lon"])
                r_km = math.hypot(dx, dy)
                if r_km > max_range_km:
                    continue
                mag = row.get("F_Scale") or row.get("Size") or row.get("Speed") or ""
                loc = str(row.get("Location", "")).strip()
                key = (kind, yymmdd, t_utc, round(lat, 3), round(lon, 3), mag)
                if key in seen:
                    continue
                seen.add(key)
                reports.append(
                    {
                        "kind": kind,
                        "spc_day": yymmdd,
                        "time_utc": f"{t_utc[:2]}:{t_utc[2:]}Z",
                        "magnitude": str(mag),
                        "location": loc,
                        "county": str(row.get("County", "")).strip(),
                        "state": str(row.get("State", "")).strip(),
                        "comments": str(row.get("Comments", "")).strip(),
                        "lat": round(lat, 4),
                        "lon": round(lon, 4),
                        "x_km": round(dx, 2),
                        "y_km": round(dy, 2),
                        "range_km": round(r_km, 2),
                    }
                )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(reports, indent=2) + "\n")
    return reports
