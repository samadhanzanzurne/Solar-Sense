"""
src/preprocessing/load_kaggle_data.py
---------------------------------------
# DEBUGGING USE ONLY - not part of final results.

Load the Kaggle "Solar Power Generation Data" dataset, join generation
and weather-sensor files on their shared timestamp, validate the join,
and save the merged result.

Expected input layout in /data/raw/kaggle/:
    Plant_1_Generation_Data.csv
    Plant_1_Weather_Sensor_Data.csv
    Plant_2_Generation_Data.csv      (optional)
    Plant_2_Weather_Sensor_Data.csv  (optional)

Usage:
    python src/preprocessing/load_kaggle_data.py
    python src/preprocessing/load_kaggle_data.py --raw-dir data/raw/kaggle --output data/processed/kaggle_merged.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.seed import set_seed

# Timestamp column name as used in the Kaggle dataset
_TS_COL = "DATE_TIME"
IST_TZ = "Asia/Kolkata"


def _find_plant_files(raw_dir: Path) -> list[tuple[Path, Path]]:
    """Return list of (generation_file, weather_file) pairs."""
    pairs: list[tuple[Path, Path]] = []
    gen_files = sorted(raw_dir.glob("*Generation_Data*"))
    for gen_file in gen_files:
        stem = gen_file.stem  # e.g. Plant_1_Generation_Data
        plant_id = stem.replace("_Generation_Data", "")
        weather_file = raw_dir / f"{plant_id}_Weather_Sensor_Data.csv"
        if weather_file.exists():
            pairs.append((gen_file, weather_file))
        else:
            print(f"  [WARN] No weather file found for {gen_file.name}; skipping plant.")
    return pairs


def _load_and_parse(path: Path, source_label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if _TS_COL not in df.columns:
        # Try case-insensitive match
        col_map = {c.upper(): c for c in df.columns}
        if _TS_COL.upper() in col_map:
            df = df.rename(columns={col_map[_TS_COL.upper()]: _TS_COL})
        else:
            raise ValueError(
                f"[{source_label}] Cannot find timestamp column '{_TS_COL}'. "
                f"Columns: {list(df.columns)}"
            )
    df[_TS_COL] = pd.to_datetime(df[_TS_COL], dayfirst=True)
    if df[_TS_COL].dt.tz is None:
        import pytz
        df[_TS_COL] = df[_TS_COL].dt.tz_localize(IST_TZ, ambiguous="NaT", nonexistent="NaT")
    return df


def load_kaggle(
    raw_dir: Path,
    output_path: Path,
) -> pd.DataFrame:
    set_seed(42)

    pairs = _find_plant_files(raw_dir)
    if not pairs:
        raise FileNotFoundError(
            f"No plant file pairs found in {raw_dir}. "
            "Expected: Plant_N_Generation_Data.csv + Plant_N_Weather_Sensor_Data.csv"
        )

    all_merged: list[pd.DataFrame] = []

    for gen_path, weather_path in pairs:
        plant_label = gen_path.stem.replace("_Generation_Data", "")
        print(f"\n  Processing {plant_label}...")

        gen_df = _load_and_parse(gen_path, f"{plant_label}/gen")
        weather_df = _load_and_parse(weather_path, f"{plant_label}/weather")

        print(f"    Generation rows : {len(gen_df):,}")
        print(f"    Weather rows    : {len(weather_df):,}")

        # -- Validate join: check for unmatched timestamps -----------------
        gen_ts = set(gen_df[_TS_COL])
        weather_ts = set(weather_df[_TS_COL])
        only_in_gen = gen_ts - weather_ts
        only_in_weather = weather_ts - gen_ts

        if only_in_gen:
            print(
                f"    [WARN] {len(only_in_gen)} timestamps in generation "
                f"but NOT in weather (will have NaN weather)."
            )
        if only_in_weather:
            print(
                f"    [WARN] {len(only_in_weather)} timestamps in weather "
                f"but NOT in generation (will be dropped from join)."
            )

        # -- Merge (left join: keep all generation rows) -------------------
        merged = pd.merge(gen_df, weather_df, on=_TS_COL, how="left", suffixes=("", "_weather"))
        merged["plant_id"] = plant_label
        merged = merged.sort_values(_TS_COL).reset_index(drop=True)

        # -- Post-join validation -------------------------------------------
        n_matched = merged[_TS_COL].notna().sum()
        pct_weather_filled = (
            100 * merged.drop(columns=[_TS_COL, "plant_id"]).notna().mean().mean()
        )
        print(f"    Merged rows     : {len(merged):,}")
        print(f"    Weather fill %  : {pct_weather_filled:.1f}%")

        all_merged.append(merged)

    combined = pd.concat(all_merged, ignore_index=True)
    combined = combined.set_index(_TS_COL)
    combined.index.name = "timestamp"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path)
    print(f"\n  Saved merged Kaggle data -> {output_path}")
    print(f"  Total rows: {len(combined):,}  |  Plants: {combined['plant_id'].nunique()}")
    return combined


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Load and merge Kaggle solar generation dataset.")
    p.add_argument("--raw-dir", default="data/raw/kaggle")
    p.add_argument("--output", default="data/processed/kaggle_merged.csv")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    load_kaggle(
        raw_dir=Path(args.raw_dir),
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
