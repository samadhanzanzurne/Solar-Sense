"""
src/preprocessing/load_zenodo_data.py
---------------------------------------
Load the Zenodo India renewable energy dataset, convert capacity factor
(0-1) to estimated generation (kWh), standardize timestamps to IST,
and sanity-check magnitude against the real plant's expected range.

Assumes CSVs in /data/raw/zenodo/ contain at minimum:
    - A timestamp column (auto-detected)
    - A 'capacity_factor' column (or similar name)

Usage:
    python src/preprocessing/load_zenodo_data.py \\
        --rated-capacity 100 \\
        --raw-dir data/raw/zenodo \\
        --output data/processed/zenodo_generation.csv

    # Override column names if your file differs:
    python src/preprocessing/load_zenodo_data.py \\
        --rated-capacity 100 \\
        --cf-col cf --ts-col datetime
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytz

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.seed import set_seed

IST = pytz.timezone("Asia/Kolkata")

# Heuristics to detect the capacity-factor column
_CF_KEYWORDS = ["capacity_factor", "cf", "cap_factor", "capfactor", "plant_cf"]
# Heuristics to detect the timestamp column
_TS_KEYWORDS = ["time", "date", "timestamp", "datetime", "hour"]

# Sanity check bounds (as fraction of rated capacity, in kWh per hour)
# If mean generation is outside [SANITY_LOW, SANITY_HIGH] x rated_capacity
# we emit a warning - not an error.
_SANITY_LOW_FACTOR = 0.01    # < 1% capacity factor mean -> suspiciously low
_SANITY_HIGH_FACTOR = 1.05   # > 105% -> physically impossible (flag)


def _detect_col(df: pd.DataFrame, keywords: list[str], label: str) -> str:
    """Find the first column whose name matches any keyword (case-insensitive)."""
    for col in df.columns:
        low = col.lower().replace(" ", "_")
        if any(k in low for k in keywords):
            return col
    raise ValueError(
        f"Cannot auto-detect {label} column. "
        f"Columns available: {list(df.columns)}. "
        f"Pass it explicitly via CLI."
    )


def load_zenodo(
    raw_dir: Path,
    output_path: Path,
    rated_capacity_kw: float,
    cf_col: str | None = None,
    ts_col: str | None = None,
) -> pd.DataFrame:
    """
    Load Zenodo CSVs, compute generation, standardize to IST hourly.

    Args:
        raw_dir: Directory containing Zenodo CSV(s).
        output_path: Where to write zenodo_generation.csv.
        rated_capacity_kw: Plant rated capacity in kW (used as scalar).
        cf_col: Override for the capacity-factor column name.
        ts_col: Override for the timestamp column name.

    Returns:
        pd.DataFrame indexed by IST timestamp.
    """
    set_seed(42)

    csv_files = sorted(Path(raw_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    print(f"[load_zenodo] Found {len(csv_files)} CSV file(s) in {raw_dir}")

    frames: list[pd.DataFrame] = []
    for fp in csv_files:
        print(f"  Loading {fp.name} ...")
        df = pd.read_csv(fp)
        print(f"    Rows: {len(df):,}  |  Columns: {list(df.columns)}")

        # ---- Detect columns -----------------------------------------------
        _ts_col = ts_col or _detect_col(df, _TS_KEYWORDS, "timestamp")
        _cf_col = cf_col or _detect_col(df, _CF_KEYWORDS, "capacity factor")
        print(f"    Timestamp col : '{_ts_col}'")
        print(f"    Cap-factor col: '{_cf_col}'")

        df[_ts_col] = pd.to_datetime(df[_ts_col], utc=False)

        if df[_ts_col].dt.tz is None:
            # Zenodo India data is typically in IST already (no DST in India)
            df[_ts_col] = df[_ts_col].dt.tz_localize(IST, ambiguous="NaT", nonexistent="NaT")
            tz_assumed = "IST (localized)"
        else:
            df[_ts_col] = df[_ts_col].dt.tz_convert(IST)
            tz_assumed = f"converted from {df[_ts_col].dt.tz}"
        print(f"    Timezone      : {tz_assumed}")

        # ---- Validate capacity factor range --------------------------------
        cf = pd.to_numeric(df[_cf_col], errors="coerce")
        n_invalid = cf.isna().sum()
        n_out_of_range = ((cf < 0) | (cf > 1)).sum()
        if n_invalid > 0:
            warnings.warn(f"  [WARN] {n_invalid} non-numeric capacity-factor values -> NaN")
        if n_out_of_range > 0:
            warnings.warn(
                f"  [WARN] {n_out_of_range} capacity-factor values outside [0, 1]. "
                "Check units - dataset may use percent (0-100); dividing by 100."
            )
            if cf.max() > 1.5:
                cf = cf / 100.0
                print("    [auto-fix] Divided capacity factor by 100 (was in percent).")

        # ---- Convert capacity factor -> generation (kWh) -------------------
        # Assuming hourly data: generation_kWh = capacity_factor x rated_kW x 1h
        generation_kwh = cf * rated_capacity_kw
        df["generation_kwh"] = generation_kwh
        df["capacity_factor"] = cf
        df["source_file"] = fp.name

        # Keep only needed columns (plus any extra numeric columns)
        keep = [_ts_col, "capacity_factor", "generation_kwh", "source_file"]
        extra_numeric = [
            c for c in df.columns
            if c not in keep
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        df = df[keep + extra_numeric].copy()
        df = df.rename(columns={_ts_col: "timestamp"})
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("timestamp")
    combined = combined.set_index("timestamp")
    combined.index.name = "timestamp"

    # ---- Resample to hourly (in case data is sub-hourly) ------------------
    numeric_cols = combined.select_dtypes(include=[np.number]).columns
    combined = combined[numeric_cols].resample("h").mean()

    # ---- Sanity check against rated capacity ------------------------------
    mean_gen = combined["generation_kwh"].mean()
    mean_cf = combined["capacity_factor"].mean()

    print(f"\n  Sanity check (rated capacity = {rated_capacity_kw} kW):")
    print(f"    Mean generation : {mean_gen:.2f} kWh/h")
    print(f"    Mean cap factor : {mean_cf:.3f}  ({mean_cf*100:.1f}%)")

    if mean_cf < _SANITY_LOW_FACTOR:
        warnings.warn(
            f"  [SANITY WARN] Mean capacity factor {mean_cf:.4f} is suspiciously low "
            f"(< {_SANITY_LOW_FACTOR*100:.0f}%). Check the data or rated_capacity_kw."
        )
    if mean_cf > _SANITY_HIGH_FACTOR:
        warnings.warn(
            f"  [SANITY WARN] Mean capacity factor {mean_cf:.4f} exceeds 100% "
            f"- physically impossible. Check units."
        )

    typical_low_kwh = rated_capacity_kw * 0.05   # expect at least 5% CF on average
    typical_high_kwh = rated_capacity_kw * 0.80  # expect < 80% CF on average
    if mean_gen < typical_low_kwh:
        print(f"    [WARN] Mean gen {mean_gen:.1f} kWh/h is below expected minimum "
              f"({typical_low_kwh:.1f} kWh/h at 5% CF).")
    elif mean_gen > typical_high_kwh:
        print(f"    [WARN] Mean gen {mean_gen:.1f} kWh/h exceeds expected maximum "
              f"({typical_high_kwh:.1f} kWh/h at 80% CF) - verify rated_capacity_kw.")
    else:
        print(f"    [OK] Magnitude looks plausible.")

    # ---- Save -------------------------------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path)
    print(f"\n  Saved -> {output_path}")
    print(f"  Rows : {len(combined):,}  |  Date range: {combined.index.min()} -> {combined.index.max()}")
    print("[load_zenodo] Done.\n")
    return combined


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Load Zenodo India renewable dataset.")
    p.add_argument("--raw-dir", default="data/raw/zenodo")
    p.add_argument("--output", default="data/processed/zenodo_generation.csv")
    p.add_argument(
        "--rated-capacity",
        type=float,
        required=True,
        help="Plant rated capacity in kW (used to scale capacity factor -> kWh)",
    )
    p.add_argument("--cf-col", default=None, help="Override capacity-factor column name")
    p.add_argument("--ts-col", default=None, help="Override timestamp column name")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    load_zenodo(
        raw_dir=Path(args.raw_dir),
        output_path=Path(args.output),
        rated_capacity_kw=args.rated_capacity,
        cf_col=args.cf_col,
        ts_col=args.ts_col,
    )


if __name__ == "__main__":
    main()
