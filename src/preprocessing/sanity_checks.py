"""
src/preprocessing/sanity_checks.py
----------------------------------
Reusable data sanity and integrity checks for solar generation datasets.

Checks Implemented:
  1. check_no_negative_generation: Detects and optionally corrects negative generation (sensor offset).
  2. check_night_generation: Identifies non-zero generation during astronomical/clock night hours.
  3. check_units_and_scaling: Verifies physical range bounds (detects W vs kW vs normalized 0-1).
  4. check_timestamp_continuity: Detects duplicate, out-of-order, or missing hourly timestamps.
  5. run_all_sanity_checks: Composite audit suite returning pass/fail verdict and cleaned DataFrame.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def check_no_negative_generation(
    df: pd.DataFrame,
    col_name: str = "generation_norm",
    tolerance: float = -1e-4,
    fix: bool = False,
) -> Tuple[bool, Dict[str, Union[int, float]], pd.DataFrame]:
    """
    Check for negative generation values.

    Args:
        df: Input DataFrame.
        col_name: Name of the generation column.
        tolerance: Minimum value considered a genuine violation (avoids float precision noise).
        fix: If True, clips negative values to 0.0.

    Returns:
        (passed, stats_dict, modified_df)
    """
    out_df = df.copy()
    if col_name not in out_df.columns:
        return True, {"count": 0, "min_val": 0.0}, out_df

    neg_mask = out_df[col_name] < tolerance
    neg_count = int(neg_mask.sum())
    min_val = float(out_df[col_name].min()) if len(out_df) > 0 else 0.0

    passed = neg_count == 0
    stats = {
        "negative_count": neg_count,
        "negative_pct": round((neg_count / max(len(out_df), 1)) * 100.0, 3),
        "min_value": round(min_val, 6),
    }

    if fix and neg_count > 0:
        out_df[col_name] = out_df[col_name].clip(lower=0.0)

    return passed, stats, out_df


def check_night_generation(
    df: pd.DataFrame,
    col_name: str = "generation_norm",
    night_start_hour: int = 19,
    night_end_hour: int = 5,
    threshold: float = 0.01,
    fix: bool = False,
) -> Tuple[bool, Dict[str, Union[int, float]], pd.DataFrame]:
    """
    Check for non-zero generation during night hours (sensor drift / inverter idle power).

    Args:
        df: Input DataFrame with DatetimeIndex.
        col_name: Generation column name.
        night_start_hour: Hour starting night window (inclusive, e.g. 19 = 7 PM).
        night_end_hour: Hour ending night window (inclusive, e.g. 5 = 5 AM).
        threshold: Threshold above which generation is considered a violation.
        fix: If True, zeros out nighttime values.

    Returns:
        (passed, stats_dict, modified_df)
    """
    out_df = df.copy()
    if col_name not in out_df.columns or not isinstance(out_df.index, pd.DatetimeIndex):
        return True, {"night_violations": 0, "max_night_val": 0.0}, out_df

    hours = out_df.index.hour
    is_night = (hours >= night_start_hour) | (hours <= night_end_hour)
    night_violations_mask = is_night & (out_df[col_name] > threshold)

    violation_count = int(night_violations_mask.sum())
    max_night_val = (
        float(out_df.loc[is_night, col_name].max()) if np.any(is_night) else 0.0
    )

    passed = violation_count == 0
    stats = {
        "night_violation_count": violation_count,
        "night_violation_pct": round((violation_count / max(len(out_df), 1)) * 100.0, 3),
        "max_night_value": round(max_night_val, 6),
    }

    if fix and violation_count > 0:
        out_df.loc[is_night, col_name] = 0.0

    return passed, stats, out_df


def check_units_and_scaling(
    df: pd.DataFrame,
    col_name: str = "generation_norm",
    expected_type: str = "normalized",  # 'normalized' (0-1) or 'kw' (e.g. 0-5000)
    max_expected: float = 1.05,
) -> Tuple[bool, Dict[str, Union[float, str]]]:
    """
    Verify generation column conforms to expected scaling units (detects W vs kW vs 0-1).

    Args:
        df: Input DataFrame.
        col_name: Column name.
        expected_type: 'normalized' for capacity-scaled (0-1) or 'kw' for absolute power.
        max_expected: Max allowed ceiling (e.g. 1.05 allows slight clipping tolerance).

    Returns:
        (passed, stats_dict)
    """
    if col_name not in df.columns:
        return True, {"status": "Column not found"}

    max_val = float(df[col_name].max())
    min_val = float(df[col_name].min())
    p99_val = float(df[col_name].quantile(0.99))

    detected_unit = "unknown"
    passed = True

    if expected_type == "normalized":
        if max_val > 1.2:
            passed = False
            if max_val > 1000.0:
                detected_unit = "Raw Watts (W) or large plant kW"
            elif max_val > 10.0:
                detected_unit = "Real kW / kWh (Unnormalized)"
        else:
            detected_unit = "Normalized (0 - 1)"
    elif expected_type == "kw":
        if max_val <= 1.0:
            detected_unit = "Likely Normalized (0 - 1) instead of raw kW"
            passed = False
        else:
            detected_unit = "Physical Power (kW)"

    stats = {
        "min": round(min_val, 4),
        "max": round(max_val, 4),
        "p99": round(p99_val, 4),
        "detected_unit": detected_unit,
        "expected_unit": expected_type,
    }

    return passed, stats


def check_timestamp_continuity(
    df: pd.DataFrame,
    freq: str = "1h",
) -> Tuple[bool, Dict[str, Union[int, str]]]:
    """
    Check timestamp monotonicity, duplicate indices, and missing intervals.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        return False, {"error": "Index is not a DatetimeIndex"}

    is_monotonic = df.index.is_monotonic_increasing
    dup_count = int(df.index.duplicated().sum())

    # Detect gaps
    diffs = df.index.to_series().diff()
    expected_delta = pd.Timedelta(freq)
    large_gaps = int((diffs > expected_delta * 1.5).sum())

    passed = is_monotonic and (dup_count == 0) and (large_gaps == 0)
    stats = {
        "is_monotonic": is_monotonic,
        "duplicate_timestamps": dup_count,
        "gaps_greater_than_1_step": large_gaps,
        "total_timestamps": len(df),
    }

    return passed, stats


def run_all_sanity_checks(
    df: pd.DataFrame,
    gen_col: str = "generation_norm",
    source_label: str = "Dataset",
    fix: bool = False,
    verbose: bool = True,
) -> Tuple[bool, Dict, pd.DataFrame]:
    """
    Execute comprehensive sanity audit suite on a solar DataFrame.

    Returns:
        (all_passed, report_dict, cleaned_df)
    """
    cur_df = df.copy()

    # 1. Continuity
    pass_time, stats_time = check_timestamp_continuity(cur_df)

    # 2. Negative Generation
    pass_neg, stats_neg, cur_df = check_no_negative_generation(cur_df, col_name=gen_col, fix=fix)

    # 3. Night Generation
    pass_night, stats_night, cur_df = check_night_generation(cur_df, col_name=gen_col, fix=fix)

    # 4. Units & Scaling
    pass_units, stats_units = check_units_and_scaling(cur_df, col_name=gen_col)

    all_passed = pass_time and pass_neg and pass_night and pass_units

    report = {
        "source": source_label,
        "all_passed": all_passed,
        "timestamp_continuity": {"passed": pass_time, "stats": stats_time},
        "negative_check": {"passed": pass_neg, "stats": stats_neg},
        "night_check": {"passed": pass_night, "stats": stats_night},
        "units_check": {"passed": pass_units, "stats": stats_units},
    }

    if verbose:
        status_icon = "PASS" if all_passed else "WARN"
        neg_msg = "OK (0 found)" if pass_neg else f"FLAGGED ({stats_neg.get('negative_count')} rows, min={stats_neg.get('min_value')})"
        night_msg = "OK (0 found)" if pass_night else f"FLAGGED ({stats_night.get('night_violation_count')} rows > threshold)"
        units_msg = f"{'OK' if pass_units else 'MISMATCH'} (Detected: {stats_units.get('detected_unit')}, Range: [{stats_units.get('min')}, {stats_units.get('max')}])"
        time_msg = f"{'OK' if stats_time.get('is_monotonic') else 'FAIL'} | Duplicates: {stats_time.get('duplicate_timestamps', 0)} | Gaps: {stats_time.get('gaps_greater_than_1_step', 0)}"

        print(f"\n[sanity-check] {source_label} -> Overall Status: [{status_icon}]")
        print(f"  * Monotonic Timestamps  : {time_msg}")
        print(f"  * Negative Generation   : {neg_msg}")
        print(f"  * Night-time Generation : {night_msg}")
        print(f"  * Unit Scaling          : {units_msg}")

    return all_passed, report, cur_df


def main() -> None:
    # Ensure UTF-8 output on Windows
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

    p = argparse.ArgumentParser(
        description="Run reusable sanity checks on any SolarSense CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--csv", default="data/processed/plant_features.csv", help="Path to CSV file to audit")
    p.add_argument("--gen-col", default="generation_norm", help="Generation column name")
    p.add_argument("--fix", action="store_true", help="Automatically correct negative and nighttime anomalies")
    args = p.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    run_all_sanity_checks(df, gen_col=args.gen_col, source_label=csv_path.name, fix=args.fix, verbose=True)


if __name__ == "__main__":
    main()
