"""
src/preprocessing/fetch_pvgis.py
---------------------------------
Pull hourly historical irradiance + generation data from the PVGIS-5
API (re.jrc.ec.europa.eu), convert UTC -> IST, cache raw JSON, and
save a clean CSV.

API reference: https://re.jrc.ec.europa.eu/api/v5_2/#hrd

Usage (CLI):
    python src/preprocessing/fetch_pvgis.py \\
        --lat 18.52 --lon 73.86 \\
        --peakpower 100 --loss 14 --tilt 20 --azimuth 0 \\
        --startyear 2020 --endyear 2023 \\
        --output data/processed/pvgis_ist.csv \\
        --cache-dir data/raw/pvgis

Usage (import):
    from src.preprocessing.fetch_pvgis import fetch_pvgis
    df = fetch_pvgis(lat=18.52, lon=73.86, peakpower=100, loss=14,
                     tilt=20, azimuth=0, startyear=2020, endyear=2023)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import pytz
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.seed import set_seed

PVGIS_BASE_URL = "https://re.jrc.ec.europa.eu/api/v5_2/seriescalc"
UTC = pytz.utc
IST = pytz.timezone("Asia/Kolkata")

# PVGIS returns timestamps as strings like "20200101:0010" (YYYYMMDD:HHmm)
_PVGIS_TS_FORMAT = "%Y%m%d:%H%M"


def _parse_pvgis_timestamp(ts_str: str) -> pd.Timestamp:
    return pd.Timestamp.strptime(ts_str.strip(), _PVGIS_TS_FORMAT)


def _cache_path(cache_dir: Path, lat: float, lon: float, year: int) -> Path:
    return cache_dir / f"pvgis_{lat}_{lon}_{year}.json"


def _fetch_one_year(
    lat: float,
    lon: float,
    peakpower: float,
    loss: float,
    tilt: float,
    azimuth: float,
    year: int,
    cache_dir: Path,
) -> dict:
    """Fetch one year from PVGIS; return raw JSON dict (from cache if available)."""
    cp = _cache_path(cache_dir, lat, lon, year)
    if cp.exists():
        print(f"    [cache] {cp.name}")
        with open(cp) as f:
            return json.load(f)

    params = {
        "lat": lat,
        "lon": lon,
        "peakpower": peakpower,
        "loss": loss,
        "angle": tilt,
        "aspect": azimuth,
        "startyear": year,
        "endyear": year,
        "outputformat": "json",
        "pvcalculation": 1,
        "components": 1,       # include irradiance components
        "optimalangles": 0,
        "browser": 0,
    }

    print(f"    [API] Fetching year {year} ...")
    resp = requests.get(PVGIS_BASE_URL, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cp, "w") as f:
        json.dump(data, f)
    print(f"    [cache] Saved -> {cp.name}")

    # Be polite to the API
    time.sleep(1.0)
    return data


def _parse_pvgis_response(raw: dict) -> pd.DataFrame:
    """Parse a single-year PVGIS JSON response into a DataFrame."""
    hourly_data = raw["outputs"]["hourly"]
    records = []
    for row in hourly_data:
        ts = _parse_pvgis_timestamp(row["time"])
        records.append(
            {
                "timestamp_utc": ts,
                "P_kW": row.get("P", float("nan")) / 1000.0,   # W -> kW
                "G_i": row.get("G(i)", float("nan")),           # irradiance W/m²
                "T2m": row.get("T2m", float("nan")),            # ambient temp °C
                "WS10m": row.get("WS10m", float("nan")),        # wind speed m/s
            }
        )
    df = pd.DataFrame(records)
    return df


def fetch_pvgis(
    lat: float,
    lon: float,
    peakpower: float,
    loss: float,
    tilt: float,
    azimuth: float,
    startyear: int,
    endyear: int,
    output_path: Path = Path("data/processed/pvgis_ist.csv"),
    cache_dir: Path = Path("data/raw/pvgis"),
) -> pd.DataFrame:
    """
    Fetch hourly PVGIS data for a range of years, convert to IST, save CSV.

    Args:
        lat: Latitude of the site.
        lon: Longitude of the site.
        peakpower: Installed peak power in kWp.
        loss: System losses in percent (e.g. 14 for 14%).
        tilt: Panel tilt angle in degrees.
        azimuth: Panel azimuth (0 = South, -90 = East, 90 = West).
        startyear: First year to retrieve (inclusive).
        endyear: Last year to retrieve (inclusive).
        output_path: Where to save the final CSV.
        cache_dir: Directory for caching raw JSON responses.

    Returns:
        pd.DataFrame indexed by IST timestamp.
    """
    set_seed(42)
    cache_dir = Path(cache_dir)
    output_path = Path(output_path)

    print(
        f"[fetch_pvgis] lat={lat}, lon={lon}, peak={peakpower}kWp, "
        f"loss={loss}%, tilt={tilt}°, az={azimuth}°, "
        f"years={startyear}-{endyear}"
    )

    all_frames: list[pd.DataFrame] = []
    for year in range(startyear, endyear + 1):
        raw = _fetch_one_year(lat, lon, peakpower, loss, tilt, azimuth, year, cache_dir)
        df_year = _parse_pvgis_response(raw)
        all_frames.append(df_year)

    df = pd.concat(all_frames, ignore_index=True)

    # ------------------------------------------------------------------
    # UTC -> IST conversion (mandatory; assert it happened)
    # ------------------------------------------------------------------
    df["timestamp_utc"] = df["timestamp_utc"].dt.tz_localize(UTC)
    df["timestamp"] = df["timestamp_utc"].dt.tz_convert(IST)

    # Assert the conversion happened correctly
    sample_utc = df["timestamp_utc"].iloc[0]
    sample_ist = df["timestamp"].iloc[0]
    expected_offset = pd.Timedelta(hours=5, minutes=30)
    actual_offset = sample_ist.utcoffset()
    assert actual_offset == expected_offset, (
        f"IST conversion failed! Expected +05:30 offset, got {actual_offset}. "
        f"UTC sample: {sample_utc}, IST sample: {sample_ist}"
    )
    print(f"  [assert] UTC -> IST conversion verified [OK]  (offset = {actual_offset})")

    df = df.drop(columns=["timestamp_utc"])
    df = df.set_index("timestamp").sort_index()
    df.index.name = "timestamp"

    print(f"\n  Rows fetched    : {len(df):,}")
    print(f"  Date range      : {df.index.min()} -> {df.index.max()}")
    print(f"  P_kW  min/mean/max: {df['P_kW'].min():.2f} / {df['P_kW'].mean():.2f} / {df['P_kW'].max():.2f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)
    print(f"  Saved -> {output_path}")
    print("[fetch_pvgis] Done.\n")
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch hourly PVGIS data and convert to IST.")
    p.add_argument("--lat", type=float, default=18.52)
    p.add_argument("--lon", type=float, default=73.86)
    p.add_argument("--peakpower", type=float, default=100.0, help="Peak power in kWp")
    p.add_argument("--loss", type=float, default=14.0, help="System losses in percent")
    p.add_argument("--tilt", type=float, default=20.0, help="Panel tilt in degrees")
    p.add_argument("--azimuth", type=float, default=0.0, help="Panel azimuth (0=South)")
    p.add_argument("--startyear", type=int, default=2020)
    p.add_argument("--endyear", type=int, default=2023)
    p.add_argument("--output", default="data/processed/pvgis_ist.csv")
    p.add_argument("--cache-dir", default="data/raw/pvgis")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    fetch_pvgis(
        lat=args.lat,
        lon=args.lon,
        peakpower=args.peakpower,
        loss=args.loss,
        tilt=args.tilt,
        azimuth=args.azimuth,
        startyear=args.startyear,
        endyear=args.endyear,
        output_path=Path(args.output),
        cache_dir=Path(args.cache_dir),
    )


if __name__ == "__main__":
    main()
