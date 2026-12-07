"""
src/preprocessing/features.py
------------------------------
Build a rich feature set for solar generation forecasting.

Features added by build_features()
------------------------------------
Cyclical time encodings
    hour_sin, hour_cos          - hour-of-day (period 24)
    doy_sin, doy_cos            - day-of-year (period 365.25)

Weather passthrough (if columns present)
    irradiance                  - global irradiance W/m²  (G(i) / GHI / irrad...)
    ambient_temp                - ambient temperature °C  (T2m / temp_ambient...)
    module_temp                 - module temperature °C   (T_module / temp_module...)

Lag features
    gen_lag_1d                  - generation same hour yesterday
    gen_lag_7d                  - generation same hour last week

Rolling average
    gen_roll7d                  - 7-day (168-hour) rolling mean of generation

Missing value policy (NOT zero-fill - rationale below)
------------------------------------------------------
Lag and rolling features are undefined at the START of the series because
historical rows don't exist yet.  Zero-filling would be incorrect:
    - Zero generation is a real, meaningful value (e.g. midnight).
    - A lag of 0 would look like "the model predicts zero tomorrow because
      it generated zero today", which poisons early-epoch training.
We DROP those leading rows (default) OR flag them (--no-drop).
Number of rows dropped = max(24, 168) = 168 (first 7 days of each series).

For weather NaNs inside the series (sparse missing), they are left as-is.
The model training code is expected to handle NaNs in weather columns
(e.g. via masking, imputation, or a separate missing indicator).

Usage
-----
    python src/preprocessing/features.py \\
        --pretrain-csv data/processed/pretrain_combined.csv \\
        --plant-csv    data/processed/plant_aligned.csv

    # Keep leading NaN rows (flag instead of drop):
    python src/preprocessing/features.py --no-drop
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
# Column-name heuristics for weather passthrough
# ---------------------------------------------------------------------------
_IRRAD_KEYS   = ["g_i", "ghi", "irrad", "radiation", "g(i)", "global"]
_AMB_KEYS     = ["t2m", "ambient", "temp_amb", "air_temp", "temperature"]
_MOD_KEYS     = ["t_module", "module_temp", "cell_temp", "t_mod", "panel"]


def _find_col(df: pd.DataFrame, keywords: list[str]) -> str | None:
    """Return the first column name whose lowercased name contains any keyword."""
    for col in df.columns:
        low = col.lower().replace(" ", "_").replace("(", "").replace(")", "")
        if any(k.replace("(", "").replace(")", "") in low for k in keywords):
            return col
    return None


def _detect_gen_col(df: pd.DataFrame) -> str:
    """Detect the normalized generation column."""
    for candidate in ["generation_norm", "p_kw", "generation_kwh", "power", "ac_power"]:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Cannot detect generation column. Columns: {list(df.columns)}"
    )


# ---------------------------------------------------------------------------
# Core feature builder
# ---------------------------------------------------------------------------

def build_features(
    df: pd.DataFrame,
    label: str = "df",
    drop_leading_nans: bool = True,
    gen_col: str | None = None,
) -> pd.DataFrame:
    """
    Add cyclical, weather, lag, and rolling features to a solar DataFrame.

    The input df must:
      - Have a DatetimeTZDtype index (IST) at hourly resolution.
      - Contain a normalized generation column (auto-detected if not given).

    Args:
        df: Input DataFrame (plant_aligned or pretrain_combined).
        label: Human-readable label for log messages.
        drop_leading_nans: If True (default), drop the first 168 rows
            where lag/rolling features are undefined. If False, keep them
            and add a boolean 'flag_warmup' column instead.
        gen_col: Override auto-detected generation column name.

    Returns:
        pd.DataFrame with new feature columns appended.

    Missing-value policy
    --------------------
    Leading NaNs (lag / rolling warmup) are DROPPED by default because
    zero-filling is semantically wrong - zero is a real generation value -
    and training on fabricated lags would corrupt the model.
    168 rows = 7 days is the maximum lookback used.
    """
    set_seed(42)

    feat = df.copy()
    n_before = len(feat)

    # -- Validate index -------------------------------------------------------
    assert pd.api.types.is_datetime64_any_dtype(feat.index), (
        f"[{label}] Index must be datetime. Got: {feat.index.dtype}"
    )
    assert getattr(feat.index, "tz", None) is not None, (
        f"[{label}] Index has no timezone - expected IST."
    )

    # -- Detect generation column ---------------------------------------------
    _gen_col = gen_col or _detect_gen_col(feat)
    print(f"[features/{label}] Using generation column: '{_gen_col}'")

    # -- 1. Cyclical time encodings -------------------------------------------
    hour = feat.index.hour
    doy  = feat.index.dayofyear

    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    feat["doy_sin"]  = np.sin(2 * np.pi * doy  / 365.25)
    feat["doy_cos"]  = np.cos(2 * np.pi * doy  / 365.25)
    print(f"  Added: hour_sin, hour_cos, doy_sin, doy_cos")

    # -- 2. Weather passthrough -----------------------------------------------
    irrad_col = _find_col(feat, _IRRAD_KEYS)
    amb_col   = _find_col(feat, _AMB_KEYS)
    mod_col   = _find_col(feat, _MOD_KEYS)

    added_weather: list[str] = []
    to_drop = []
    if irrad_col:
        feat["irradiance"] = feat[irrad_col]
        added_weather.append("irradiance")
        if irrad_col != "irradiance":
            to_drop.append(irrad_col)
    else:
        warnings.warn(f"[features/{label}] No irradiance column found; skipping.")

    if amb_col:
        feat["ambient_temp"] = feat[amb_col]
        added_weather.append("ambient_temp")
        if amb_col != "ambient_temp":
            to_drop.append(amb_col)
    else:
        warnings.warn(f"[features/{label}] No ambient temperature column found; skipping.")

    if mod_col:
        feat["module_temp"] = feat[mod_col]
        added_weather.append("module_temp")
        if mod_col != "module_temp":
            to_drop.append(mod_col)

    if to_drop:
        feat = feat.drop(columns=to_drop)

    if added_weather:
        print(f"  Added weather: {added_weather}")
    else:
        print(f"  [WARN] No weather columns found - model will rely on time features + lags only.")

    # -- 3. Lag features ------------------------------------------------------
    # Same hour yesterday (24 steps back) and same hour last week (168 steps back)
    gen = feat[_gen_col]

    feat["gen_lag_1d"] = gen.shift(24)   # 24 hours = yesterday same hour
    feat["gen_lag_7d"] = gen.shift(168)  # 168 hours = last week same hour
    print(f"  Added: gen_lag_1d (shift=24h), gen_lag_7d (shift=168h)")

    # -- 4. 7-day rolling mean ------------------------------------------------
    # min_periods=1: allows partial window at the very start (after lag warmup
    # is handled), but the first 168 rows are dropped anyway if drop_leading_nans.
    feat["gen_roll7d"] = (
        gen.rolling(window=168, min_periods=1).mean()
    )
    print(f"  Added: gen_roll7d (rolling 168h mean)")

    # -- 5. Handle leading NaNs -----------------------------------------------
    # The 7d lag creates NaN for the first 168 rows - the dominant constraint.
    warmup_mask = feat["gen_lag_7d"].isna()
    n_warmup = int(warmup_mask.sum())

    if drop_leading_nans:
        feat = feat[~warmup_mask].copy()
        n_after = len(feat)
        pct_dropped = 100.0 * (n_before - n_after) / max(n_before, 1)
        print(
            f"  Dropped {n_warmup} leading warmup rows ({pct_dropped:.1f}%) - "
            f"lag/rolling features undefined before 168h of history."
        )
        print(
            f"  Rationale: zero-filling lags is semantically wrong "
            f"(zero is a real generation value). See module docstring."
        )
    else:
        feat["flag_warmup"] = warmup_mask.astype(int)
        print(
            f"  Flagged {n_warmup} leading warmup rows with flag_warmup=1 "
            f"(drop_leading_nans=False)."
        )

    # -- 6. Final report ------------------------------------------------------
    feat_cols = [
        c for c in feat.columns
        if c not in df.columns or c == _gen_col
    ]
    print(f"\n[features/{label}] Output: {len(feat):,} rows, {len(feat.columns)} columns")
    print(f"  New/modified columns: {feat_cols}")
    if len(feat) > 0:
        print(f"  Date range: {feat.index.min()} -> {feat.index.max()}")

    return feat


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build features for solar generation forecasting.")
    p.add_argument("--pretrain-csv", default="data/processed/pretrain_combined.csv")
    p.add_argument("--plant-csv",    default="data/processed/plant_aligned.csv")
    p.add_argument("--pretrain-out", default="data/processed/pretrain_features.csv")
    p.add_argument("--plant-out",    default="data/processed/plant_features.csv")
    p.add_argument(
        "--no-drop",
        action="store_true",
        help="Keep leading warmup rows and flag them instead of dropping",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    drop = not args.no_drop

    print("=" * 60)
    print("  SolarSense Feature Builder")
    print("=" * 60)

    # -- Pretrain dataset -----------------------------------------------------
    pretrain_path = Path(args.pretrain_csv)
    if pretrain_path.exists():
        print(f"\n[features] Loading pretrain data: {pretrain_path}")
        pretrain_df = pd.read_csv(pretrain_path, index_col=0, parse_dates=True)
        if pretrain_df.index.tz is None:
            pretrain_df.index = pretrain_df.index.tz_localize(IST, ambiguous="NaT", nonexistent="NaT")
        else:
            pretrain_df.index = pretrain_df.index.tz_convert(IST)

        pretrain_feat = build_features(pretrain_df, label="pretrain", drop_leading_nans=drop)
        out = Path(args.pretrain_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        pretrain_feat.to_csv(out)
        print(f"  Saved -> {out}\n")
    else:
        print(f"[features] Pretrain CSV not found at {pretrain_path}; skipping.")

    # -- Plant dataset --------------------------------------------------------
    plant_path = Path(args.plant_csv)
    if plant_path.exists():
        print(f"\n[features] Loading plant data: {plant_path}")
        plant_df = pd.read_csv(plant_path, index_col=0, parse_dates=True)
        if plant_df.index.tz is None:
            plant_df.index = plant_df.index.tz_localize(IST, ambiguous="NaT", nonexistent="NaT")
        else:
            plant_df.index = plant_df.index.tz_convert(IST)

        plant_feat = build_features(plant_df, label="plant", drop_leading_nans=drop)
        out = Path(args.plant_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        plant_feat.to_csv(out)
        print(f"  Saved -> {out}\n")
    else:
        print(f"[features] Plant CSV not found at {plant_path}; skipping.")

    print("[features] Done.")


if __name__ == "__main__":
    main()
