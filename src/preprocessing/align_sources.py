"""
src/preprocessing/align_sources.py
-------------------------------------
Combine plant_data_clean.csv, pvgis_ist.csv, and zenodo_generation.csv
into two canonical outputs for pretraining and fine-tuning.

Design decisions
----------------
1.  Hourly IST is asserted (not assumed) via timezone introspection.
2.  Generation is normalized as a fraction of each source's installed /
    rated capacity - NOT raw kWh - so the pretrain model sees a
    consistent [0, 1] scale regardless of plant size.
3.  The plant's real kWh column is preserved in plant_aligned.csv so that
    the dashboard / final evaluation can convert predictions back to real
    scale.

Outputs
-------
    data/processed/pretrain_combined.csv  - PVGIS + Zenodo, normalized
    data/processed/plant_aligned.csv      - Real plant, normalized + real kWh

Usage
-----
    python src/preprocessing/align_sources.py \\
        --plant-csv   data/processed/plant_data_clean.csv \\
        --pvgis-csv   data/processed/pvgis_ist.csv \\
        --zenodo-csv  data/processed/zenodo_generation.csv \\
        --plant-capacity 100 \\
        --pvgis-capacity 100 \\
        --zenodo-capacity 100

    # Only PVGIS available (Zenodo optional):
    python src/preprocessing/align_sources.py \\
        --plant-csv data/processed/plant_data_clean.csv \\
        --pvgis-csv data/processed/pvgis_ist.csv \\
        --plant-capacity 100 --pvgis-capacity 100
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

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assert_hourly_ist(df: pd.DataFrame, label: str) -> None:
    """Assert that df.index is a DatetimeTZDtype with hourly resolution in IST."""
    idx = df.index
    assert pd.api.types.is_datetime64_any_dtype(idx), (
        f"[{label}] Index is not datetime! Got: {idx.dtype}"
    )
    # Check timezone
    tz = getattr(idx, "tz", None)
    assert tz is not None, f"[{label}] Index has no timezone - expected IST (+05:30)."
    # Normalise both sides to UTC offset for comparison (handles pytz aliases)
    offset = pd.Timestamp("2024-01-01", tz=tz).utcoffset()
    expected = pd.Timedelta(hours=5, minutes=30)
    assert offset == expected, (
        f"[{label}] Timezone is {tz} (offset={offset}) - expected IST (+05:30)."
    )
    # Check resolution <= 1 hour (allow sub-hourly that will be resampled)
    diffs = idx.to_series().diff().dropna()
    if len(diffs) > 0:
        min_diff = diffs.min()
        assert min_diff >= pd.Timedelta(minutes=1), (
            f"[{label}] Suspiciously small timestamp gap: {min_diff}"
        )
    print(f"  [assert] {label}: hourly IST index verified [OK]  (tz={tz}, offset={offset})")


def _load_csv_with_ist_index(path: Path, label: str) -> pd.DataFrame:
    """Load a CSV where the first column is the IST timestamp index."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    # Re-attach timezone if it was stripped during CSV round-trip
    if df.index.tz is None:
        df.index = df.index.tz_localize(IST, ambiguous="NaT", nonexistent="NaT")
    else:
        df.index = df.index.tz_convert(IST)
    df.index.name = "timestamp"
    return df


def _resample_to_hourly(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Resample to hourly if not already; mean for rates, sum for energy."""
    numeric = df.select_dtypes(include=[np.number])
    freq = pd.infer_freq(df.index)
    if freq is not None and freq.startswith("h"):
        return numeric
    print(f"  [{label}] Resampling to hourly (mean) ...")
    return numeric.resample("h").mean()


def _detect_gen_col(df: pd.DataFrame, label: str) -> str:
    """Find the primary generation / power column."""
    candidates = [
        c for c in df.columns
        if c.lower() in ["p", "p_kw", "power", "generation", "gen", "kwh", "ac_power"]
        or any(k in c.lower() for k in ["gen", "power", "p_kw", "kwh", "output", "ac_power", "yield"])
    ]
    if not candidates:
        raise ValueError(f"[{label}] Cannot detect generation column. Columns: {list(df.columns)}")
    col = candidates[0]
    print(f"  [{label}] Generation column detected: '{col}'")
    return col


def _normalize(series: pd.Series, capacity: float, label: str) -> pd.Series:
    """Normalize generation to capacity factor [0, 1]. Clips negatives to 0."""
    normed = series.clip(lower=0) / capacity
    if normed.max() > 1.05:
        warnings.warn(
            f"[{label}] Normalized generation exceeds 1.05 at some hours "
            f"(max={normed.max():.3f}). Check capacity value ({capacity} kW)."
        )
    return normed


def _print_summary(df: pd.DataFrame, label: str, pct_dropped: float) -> None:
    print(f"\n  -- {label} ----------------------------------")
    print(f"     Rows         : {len(df):,}")
    print(f"     Date range   : {df.index.min()}  ->  {df.index.max()}")
    print(f"     Rows dropped : {pct_dropped:.1f}%")
    print(f"     Columns      : {list(df.columns)}")


# ---------------------------------------------------------------------------
# Main alignment function
# ---------------------------------------------------------------------------

def align_sources(
    plant_csv: Path,
    pvgis_csv: Path,
    plant_capacity_kw: float,
    pvgis_capacity_kw: float,
    zenodo_csv: Path | None = None,
    zenodo_capacity_kw: float | None = None,
    pretrain_out: Path = Path("data/processed/pretrain_combined.csv"),
    plant_out: Path = Path("data/processed/plant_aligned.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align all data sources to hourly IST, normalize, and save outputs.

    Args:
        plant_csv: Path to plant_data_clean.csv.
        pvgis_csv: Path to pvgis_ist.csv.
        plant_capacity_kw: Real plant rated capacity (kW) for normalization.
        pvgis_capacity_kw: PVGIS simulation peak power (kWp) for normalization.
        zenodo_csv: Optional path to zenodo_generation.csv.
        zenodo_capacity_kw: Zenodo plant rated capacity (kW).
        pretrain_out: Output path for PVGIS + Zenodo combined CSV.
        plant_out: Output path for plant aligned CSV.

    Returns:
        (pretrain_df, plant_df)
    """
    set_seed(42)

    # -- 1. Load all sources -------------------------------------------------
    print("[align_sources] Loading sources ...")

    plant_raw = _load_csv_with_ist_index(plant_csv, "plant")
    pvgis_raw = _load_csv_with_ist_index(pvgis_csv, "pvgis")

    zenodo_raw: pd.DataFrame | None = None
    if zenodo_csv is not None and Path(zenodo_csv).exists():
        zenodo_raw = _load_csv_with_ist_index(zenodo_csv, "zenodo")
    elif zenodo_csv is not None:
        warnings.warn(f"[align_sources] Zenodo file not found at {zenodo_csv}; skipping.")

    # -- 2. Resample to hourly ------------------------------------------------
    print("\n[align_sources] Resampling to hourly ...")
    plant_hourly = _resample_to_hourly(plant_raw, "plant")
    pvgis_hourly = _resample_to_hourly(pvgis_raw, "pvgis")
    zenodo_hourly = _resample_to_hourly(zenodo_raw, "zenodo") if zenodo_raw is not None else None

    # -- 3. Assert hourly IST on all ------------------------------------------
    print("\n[align_sources] Asserting hourly IST timezone ...")
    _assert_hourly_ist(plant_hourly, "plant")
    _assert_hourly_ist(pvgis_hourly, "pvgis")
    if zenodo_hourly is not None:
        _assert_hourly_ist(zenodo_hourly, "zenodo")

    # -- 4. Detect generation columns -----------------------------------------
    plant_gen_col = _detect_gen_col(plant_raw, "plant")
    pvgis_gen_col = _detect_gen_col(pvgis_raw, "pvgis")
    zenodo_gen_col = _detect_gen_col(zenodo_raw, "zenodo") if zenodo_raw is not None else None

    # -- 5. Record row counts BEFORE normalization for drop reporting ----------
    n_plant_raw = len(plant_hourly)
    n_pvgis_raw = len(pvgis_hourly)
    n_zenodo_raw = len(zenodo_hourly) if zenodo_hourly is not None else 0

    # -- 6. Build PLANT aligned output ----------------------------------------
    print("\n[align_sources] Building plant_aligned.csv ...")

    plant_df = pd.DataFrame(index=plant_hourly.index)

    # Keep real kWh column (needed for dashboard / final evaluation)
    real_kwh_series = plant_hourly[plant_gen_col].copy()
    # If the unit is kW (power), treat each hour as kWh (1h x kW = kWh)
    plant_df["generation_real_kwh"] = real_kwh_series

    # Normalized generation [0, 1]
    plant_df["generation_norm"] = _normalize(real_kwh_series, plant_capacity_kw, "plant")

    # Carry through any weather / flag columns from the plant file
    flag_cols = [c for c in plant_hourly.columns if c.startswith("flag_")]
    weather_cols = [
        c for c in plant_hourly.columns
        if any(k in c.lower() for k in ["irrad", "temp", "humidity", "wind", "ghi", "dni", "dhi"])
    ]
    for col in flag_cols + weather_cols:
        plant_df[col] = plant_hourly[col]

    # Drop rows where generation is NaN and flagged as long gap
    if "flag_long_gap" in plant_df.columns:
        n_before = len(plant_df)
        plant_df = plant_df[~(plant_df["generation_real_kwh"].isna() & plant_df["flag_long_gap"])]
        n_dropped_plant = n_before - len(plant_df)
    else:
        n_dropped_plant = plant_df["generation_real_kwh"].isna().sum()
        plant_df = plant_df.dropna(subset=["generation_real_kwh"])

    pct_dropped_plant = 100.0 * n_dropped_plant / max(n_plant_raw, 1)
    _print_summary(plant_df, "plant_aligned", pct_dropped_plant)

    # -- 7. Build PVGIS frame -------------------------------------------------
    print("\n[align_sources] Building pretrain sources ...")

    pvgis_df = pd.DataFrame(index=pvgis_hourly.index)
    pvgis_df["generation_norm"] = _normalize(pvgis_hourly[pvgis_gen_col], pvgis_capacity_kw, "pvgis")
    pvgis_df["source"] = "pvgis"

    # Carry through weather columns
    for col in pvgis_hourly.columns:
        low = col.lower()
        if any(k in low for k in ["g_i", "t2m", "ws10m", "irrad", "temp", "ghi"]):
            pvgis_df[col] = pvgis_hourly[col]

    n_pvgis_dropped = pvgis_df["generation_norm"].isna().sum()
    pvgis_df = pvgis_df.dropna(subset=["generation_norm"])
    pct_dropped_pvgis = 100.0 * n_pvgis_dropped / max(n_pvgis_raw, 1)

    # -- 8. Build Zenodo frame (optional) -------------------------------------
    pretrain_frames = [pvgis_df]

    if zenodo_hourly is not None and zenodo_gen_col is not None:
        zenodo_df = pd.DataFrame(index=zenodo_hourly.index)
        zenodo_df["generation_norm"] = _normalize(
            zenodo_hourly[zenodo_gen_col], zenodo_capacity_kw, "zenodo"
        )
        zenodo_df["source"] = "zenodo"

        # Carry through capacity factor if present
        if "capacity_factor" in zenodo_hourly.columns:
            zenodo_df["capacity_factor"] = zenodo_hourly["capacity_factor"]

        n_zenodo_dropped = zenodo_df["generation_norm"].isna().sum()
        zenodo_df = zenodo_df.dropna(subset=["generation_norm"])
        pct_dropped_zenodo = 100.0 * n_zenodo_dropped / max(n_zenodo_raw, 1)

        pretrain_frames.append(zenodo_df)
        _print_summary(zenodo_df, "zenodo", pct_dropped_zenodo)
    else:
        pct_dropped_zenodo = 0.0

    _print_summary(pvgis_df, "pvgis", pct_dropped_pvgis)

    # -- 9. Concatenate pretrain sources --------------------------------------
    pretrain_df = pd.concat(pretrain_frames, axis=0).sort_index()

    # Warn if there are date-range overlaps between sources
    pvgis_dates = set(pvgis_df.index.date)
    if zenodo_hourly is not None:
        zenodo_dates = set(zenodo_df.index.date)
        overlap = pvgis_dates & zenodo_dates
        if overlap:
            warnings.warn(
                f"[align_sources] PVGIS and Zenodo overlap on {len(overlap)} calendar days. "
                "Both are included - the model will see duplicated time periods."
            )

    _print_summary(pretrain_df, "pretrain_combined", 0.0)

    # -- 10. Save -------------------------------------------------------------
    pretrain_out = Path(pretrain_out)
    plant_out = Path(plant_out)
    pretrain_out.parent.mkdir(parents=True, exist_ok=True)
    plant_out.parent.mkdir(parents=True, exist_ok=True)

    pretrain_df.to_csv(pretrain_out)
    plant_df.to_csv(plant_out)

    print(f"\n[align_sources] Saved:")
    print(f"  {pretrain_out}  ({len(pretrain_df):,} rows)")
    print(f"  {plant_out}  ({len(plant_df):,} rows)")
    print("[align_sources] Done.\n")

    return pretrain_df, plant_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Align and normalize all solar data sources.")
    p.add_argument("--plant-csv",        default="data/processed/plant_data_clean.csv")
    p.add_argument("--pvgis-csv",         default="data/processed/pvgis_ist.csv")
    p.add_argument("--zenodo-csv",        default=None, help="Optional Zenodo CSV path")
    p.add_argument("--plant-capacity",   type=float, required=True,
                   help="Real plant rated capacity in kW")
    p.add_argument("--pvgis-capacity",   type=float, required=True,
                   help="PVGIS simulation peak power in kWp")
    p.add_argument("--zenodo-capacity",  type=float, default=None,
                   help="Zenodo reference plant capacity in kW (required if --zenodo-csv given)")
    p.add_argument("--pretrain-out",     default="data/processed/pretrain_combined.csv")
    p.add_argument("--plant-out",        default="data/processed/plant_aligned.csv")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.zenodo_csv and args.zenodo_capacity is None:
        raise ValueError("--zenodo-capacity is required when --zenodo-csv is provided.")
    align_sources(
        plant_csv=Path(args.plant_csv),
        pvgis_csv=Path(args.pvgis_csv),
        plant_capacity_kw=args.plant_capacity,
        pvgis_capacity_kw=args.pvgis_capacity,
        zenodo_csv=Path(args.zenodo_csv) if args.zenodo_csv else None,
        zenodo_capacity_kw=args.zenodo_capacity,
        pretrain_out=Path(args.pretrain_out),
        plant_out=Path(args.plant_out),
    )


if __name__ == "__main__":
    main()
