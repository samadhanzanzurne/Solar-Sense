"""
src/preprocessing/load_plant_data.py
-------------------------------------
Load, validate, clean, and resample real plant generation data.

Key behaviours
--------------
- --inspect mode: prints columns/dtypes then exits (run first to confirm schema)
- Detects power (kW) vs energy (kWh) column by name heuristics
- Checks timestamp continuity; reports missing hours/days
- FLAGS (does not drop) negative generation and nonzero generation at night
- Resamples to hourly: interpolates short gaps (<= short_gap_hours),
  flags long gaps
- Saves plant_data_clean.csv + plant_data_quality_report.json

Usage examples
--------------
    # 1. Inspect schema first
    python src/preprocessing/load_plant_data.py --inspect

    # 2. Full clean run
    python src/preprocessing/load_plant_data.py \\
        --input  data/raw/plant_data.csv \\
        --output data/processed/plant_data_clean.csv \\
        --report data/processed/plant_data_quality_report.json \\
        --lat 18.52 --lon 73.86 \\
        --short-gap-hours 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytz

# ---------------------------------------------------------------------------
# Optional pvlib for sunrise/sunset (falls back to fixed 06:00-19:00 IST)
# ---------------------------------------------------------------------------
try:
    import pvlib

    _HAS_PVLIB = True
except ImportError:
    _HAS_PVLIB = False

# Add project root to path so src.utils imports work
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.seed import set_seed

IST = pytz.timezone("Asia/Kolkata")

# ---------------------------------------------------------------------------
# Heuristics: detect the main generation column
# ---------------------------------------------------------------------------
_POWER_KEYWORDS = ["ac_power", "dc_power", "power", "kw", "watt"]
_ENERGY_KEYWORDS = ["energy", "kwh", "generation", "yield", "output"]


def _detect_generation_column(df: pd.DataFrame) -> tuple[str, str]:
    """Return (col_name, unit) where unit is 'kW' or 'kWh'."""
    lower = {c: c.lower() for c in df.columns}
    for col, low in lower.items():
        if any(k in low for k in _POWER_KEYWORDS):
            return col, "kW"
    for col, low in lower.items():
        if any(k in low for k in _ENERGY_KEYWORDS):
            return col, "kWh"
    raise ValueError(
        "Cannot detect a generation column. "
        f"Columns found: {list(df.columns)}. "
        "Pass the column name manually via --gen-col."
    )


def _detect_timestamp_column(df: pd.DataFrame) -> str:
    """Return the name of the timestamp column."""
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in ["time", "date", "timestamp", "datetime"]):
            return col
    # Fallback: first object/datetime column
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    raise ValueError(f"Cannot detect a timestamp column. Columns: {list(df.columns)}")


# ---------------------------------------------------------------------------
# Sunrise / sunset helpers
# ---------------------------------------------------------------------------
def _get_daylight_mask(
    index: pd.DatetimeIndex,
    lat: float,
    lon: float,
) -> pd.Series:
    """Return boolean Series: True where the hour is within daylight."""
    if _HAS_PVLIB:
        loc = pvlib.location.Location(lat, lon, tz="Asia/Kolkata")
        times_utc = index.tz_convert("UTC")
        solar_pos = loc.get_solarposition(times_utc)
        return pd.Series(solar_pos["elevation"].values > 0, index=index)
    else:
        # Fixed fallback: 06:00-19:00 IST
        hours = index.hour
        return pd.Series((hours >= 6) & (hours < 19), index=index)


# ---------------------------------------------------------------------------
# Inspect mode
# ---------------------------------------------------------------------------
def inspect_schema(path: Path) -> None:
    print(f"\n{'='*60}")
    print(f"  INSPECT: {path}")
    print(f"{'='*60}")
    df = pd.read_csv(path, nrows=5)
    print(f"\n  Shape (first 5 rows): {df.shape}")
    print("\n  Column dtypes:")
    for col, dtype in df.dtypes.items():
        sample = df[col].iloc[0] if len(df) > 0 else "N/A"
        print(f"    {col:<35} {str(dtype):<12}  sample: {sample}")
    print("\n  First row:\n")
    print(df.iloc[0].to_string())
    print(f"\n{'='*60}\n")
    print("Share the above schema so we can confirm column names before cleaning.")


# ---------------------------------------------------------------------------
# Main cleaning pipeline
# ---------------------------------------------------------------------------
def load_and_clean(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    lat: float,
    lon: float,
    short_gap_hours: int = 3,
    gen_col: str | None = None,
    ts_col: str | None = None,
) -> pd.DataFrame:
    set_seed(42)
    report: dict = {}

    # ------------------------------------------------------------------
    # 1. Load
    # ------------------------------------------------------------------
    print(f"[load_plant_data] Reading {input_path} ...")
    df = pd.read_csv(input_path)
    report["raw_rows"] = len(df)
    print(f"  Raw rows: {len(df):,}  |  Columns: {list(df.columns)}")

    # ------------------------------------------------------------------
    # 2. Identify columns
    # ------------------------------------------------------------------
    ts_col = ts_col or _detect_timestamp_column(df)
    if gen_col:
        unit = "kWh" if any(k in gen_col.lower() for k in _ENERGY_KEYWORDS) else "kW"
    else:
        gen_col, unit = _detect_generation_column(df)

    report["timestamp_col"] = ts_col
    report["generation_col"] = gen_col
    report["detected_unit"] = unit
    print(f"  Timestamp col : '{ts_col}'")
    print(f"  Generation col: '{gen_col}'  (detected unit: {unit})")

    df[ts_col] = pd.to_datetime(df[ts_col], utc=False)

    # If timestamps have no timezone, assume they are already in IST
    if df[ts_col].dt.tz is None:
        df[ts_col] = df[ts_col].dt.tz_localize(IST, ambiguous="NaT", nonexistent="NaT")
    else:
        df[ts_col] = df[ts_col].dt.tz_convert(IST)

    df = df.dropna(subset=[ts_col])
    df = df.sort_values(ts_col).reset_index(drop=True)
    df = df.set_index(ts_col)
    df.index.name = "timestamp"

    report["date_range_raw"] = {
        "start": str(df.index.min()),
        "end": str(df.index.max()),
    }

    # ------------------------------------------------------------------
    # 4. Resample to hourly (sum for energy, mean for power)
    # ------------------------------------------------------------------
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if unit == "kWh":
        df_hourly = df[numeric_cols].resample("h").sum(min_count=1)
    else:
        df_hourly = df[numeric_cols].resample("h").mean()

    # ------------------------------------------------------------------
    # 5. Continuity check: build complete hourly index
    # ------------------------------------------------------------------
    full_index = pd.date_range(
        start=df_hourly.index.min(),
        end=df_hourly.index.max(),
        freq="h",
        tz=IST,
    )
    n_missing_hours = len(full_index) - len(df_hourly)
    df_hourly = df_hourly.reindex(full_index)
    df_hourly.index.name = "timestamp"

    # Identify gap lengths
    is_missing = df_hourly[gen_col].isna()
    gap_lengths: list[int] = []
    current_gap = 0
    for missing in is_missing:
        if missing:
            current_gap += 1
        else:
            if current_gap > 0:
                gap_lengths.append(current_gap)
            current_gap = 0
    if current_gap > 0:
        gap_lengths.append(current_gap)

    short_gaps = [g for g in gap_lengths if g <= short_gap_hours]
    long_gaps = [g for g in gap_lengths if g > short_gap_hours]

    report["missing_hours_total"] = int(is_missing.sum())
    report["missing_days_approx"] = round(int(is_missing.sum()) / 24, 1)
    report["short_gaps_count"] = len(short_gaps)
    report["long_gaps_count"] = len(long_gaps)
    report["short_gap_threshold_hours"] = short_gap_hours
    print(
        f"  Missing hours : {n_missing_hours:,}  |  "
        f"Short gaps (<={short_gap_hours}h): {len(short_gaps)}  |  "
        f"Long gaps (>{short_gap_hours}h): {len(long_gaps)}"
    )

    # ------------------------------------------------------------------
    # 6. Flag long gaps BEFORE interpolating
    # ------------------------------------------------------------------
    df_hourly["flag_long_gap"] = False
    in_gap = False
    gap_start = None
    for ts, missing in is_missing.items():
        if missing and not in_gap:
            in_gap = True
            gap_start = ts
        elif not missing and in_gap:
            gap_len = len(pd.date_range(gap_start, ts, freq="h")) - 1
            if gap_len > short_gap_hours:
                df_hourly.loc[gap_start:ts, "flag_long_gap"] = True
            in_gap = False
    # Trailing gap
    if in_gap:
        df_hourly.loc[gap_start:, "flag_long_gap"] = True

    # ------------------------------------------------------------------
    # 7. Interpolate short gaps only (time-based linear)
    # ------------------------------------------------------------------
    df_hourly[gen_col] = df_hourly[gen_col].interpolate(
        method="time", limit=short_gap_hours, limit_direction="forward"
    )

    # ------------------------------------------------------------------
    # 8. Flag negatives
    # ------------------------------------------------------------------
    df_hourly["flag_negative"] = df_hourly[gen_col] < 0
    n_negative = int(df_hourly["flag_negative"].sum())
    report["negative_generation_rows"] = n_negative
    print(f"  Negative generation rows flagged: {n_negative}")

    # ------------------------------------------------------------------
    # 9. Flag nonzero generation at night
    # ------------------------------------------------------------------
    daylight = _get_daylight_mask(df_hourly.index, lat, lon)
    df_hourly["flag_nighttime_nonzero"] = (~daylight) & (df_hourly[gen_col] > 0)
    n_nighttime = int(df_hourly["flag_nighttime_nonzero"].sum())
    report["nighttime_nonzero_rows"] = n_nighttime
    report["daylight_method"] = "pvlib solar elevation" if _HAS_PVLIB else "fixed 06:00-19:00 IST"
    print(f"  Night-time nonzero generation rows flagged: {n_nighttime}")

    # ------------------------------------------------------------------
    # 10. Save outputs
    # ------------------------------------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_hourly.to_csv(output_path)
    print(f"\n  Saved cleaned data -> {output_path}")

    report["output_rows"] = len(df_hourly)
    report["columns"] = list(df_hourly.columns)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  Saved quality report -> {report_path}")
    print(f"\n[load_plant_data] Done.\n")

    return df_hourly


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Load and clean real plant generation data.")
    p.add_argument("--input", default="data/raw/plant_data.csv")
    p.add_argument("--output", default="data/processed/plant_data_clean.csv")
    p.add_argument("--report", default="data/processed/plant_data_quality_report.json")
    p.add_argument("--inspect", action="store_true", help="Print schema and exit")
    p.add_argument("--lat", type=float, default=18.52, help="Plant latitude (for sunrise/sunset)")
    p.add_argument("--lon", type=float, default=73.86, help="Plant longitude")
    p.add_argument(
        "--short-gap-hours",
        type=int,
        default=3,
        help="Max gap length (hours) to interpolate; longer gaps are flagged",
    )
    p.add_argument("--gen-col", default=None, help="Force-specify the generation column name")
    p.add_argument("--ts-col", default=None, help="Force-specify the timestamp column name")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input)

    if args.inspect:
        inspect_schema(input_path)
        sys.exit(0)

    load_and_clean(
        input_path=input_path,
        output_path=Path(args.output),
        report_path=Path(args.report),
        lat=args.lat,
        lon=args.lon,
        short_gap_hours=args.short_gap_hours,
        gen_col=args.gen_col,
        ts_col=args.ts_col,
    )


if __name__ == "__main__":
    main()
