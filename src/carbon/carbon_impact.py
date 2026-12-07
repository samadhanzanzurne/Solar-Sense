"""
src/carbon/carbon_impact.py
---------------------------
Carbon offset and environmental impact calculation module for SolarSense.

Core Metrics:
  1. CO2 Avoided (Tonnes) = Generation (MWh) * CEA Grid Emission Factor
     Reference: Central Electricity Authority (CEA) of India, CO2 Baseline Database for the Indian Power Sector.
     Standard weighted average grid emission factor ~0.710 - 0.727 tCO2/MWh (default: 0.718).
  2. Indicative Carbon Value (INR) = CO2 Avoided (Tonnes) * Carbon Offset Price (INR/Tonne)
     IMPORTANT: Price per tonne must be supplied explicitly by the caller/operator based on current
     citable Voluntary Carbon Market (VCM) benchmarks (e.g., Gold Standard, Verra VCS, or Indian CCTS).
     Outputs are strictly 'indicative' and represent voluntary offset estimates, not certified tradeable credits.
  3. Coal Equivalent Avoided (Tonnes) = Generation (MWh) * Coal Burn Rate (Tonnes/MWh)
     Based on average Indian thermal power plant specific coal consumption (~0.55 - 0.65 t/MWh).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Standard CEA Grid Emission Factor (tCO2 / MWh)
DEFAULT_CEA_EMISSION_FACTOR = 0.718

# Specific coal consumption rate in thermal generation (Tonnes of coal / MWh)
DEFAULT_COAL_INTENSITY_FACTOR = 0.60


def co2_avoided_tonnes(
    generation_mwh: Union[float, np.ndarray, pd.Series],
    emission_factor: float = DEFAULT_CEA_EMISSION_FACTOR,
) -> Union[float, np.ndarray, pd.Series]:
    """
    Calculate avoided CO2 emissions in metric tonnes for a given solar generation in MWh.

    Formula:
        CO2 avoided (tCO2) = Generation (MWh) * Grid Emission Factor (tCO2 / MWh)

    Args:
        generation_mwh: Solar power generation in Megawatt-hours (MWh).
        emission_factor: Grid emission factor (tCO2/MWh). Defaults to 0.718 (India CEA baseline).

    Returns:
        Avoided CO2 emissions in metric tonnes.
    """
    if isinstance(generation_mwh, (pd.Series, np.ndarray)):
        return np.maximum(0.0, generation_mwh) * float(emission_factor)
    return max(0.0, float(generation_mwh)) * float(emission_factor)


def indicative_carbon_value_inr(
    co2_tonnes: Union[float, np.ndarray, pd.Series],
    price_per_tonne: float,
) -> Union[float, np.ndarray, pd.Series]:
    """
    Calculate indicative gross financial value in INR of the avoided CO2 emissions.

    IMPORTANT REGULATORY & VALUATION NOTICE:
    -----------------------------------------
    - `price_per_tonne` is a REQUIRED parameter and must be provided explicitly based on
      verified voluntary carbon market (VCM) benchmarks (e.g. Gold Standard, Verra VCS, or
      the Indian Carbon Credit Trading Scheme - CCTS).
    - The computed output is purely INDICATIVE and must NOT be cited as certified carbon credit
      proceeds or compliance-grade financial revenue without third-party MRV (Measurement,
      Reporting, and Verification).

    Args:
        co2_tonnes: Avoided CO2 in metric tonnes.
        price_per_tonne: Price per metric tonne of CO2 in INR (REQUIRED).

    Returns:
        Indicative offset value in Indian Rupees (INR).
    """
    if price_per_tonne is None or price_per_tonne < 0:
        raise ValueError("price_per_tonne is a required positive number (INR per tCO2).")

    if isinstance(co2_tonnes, (pd.Series, np.ndarray)):
        return np.maximum(0.0, co2_tonnes) * float(price_per_tonne)
    return max(0.0, float(co2_tonnes)) * float(price_per_tonne)


def coal_equivalent_tonnes(
    generation_mwh: Union[float, np.ndarray, pd.Series],
    coal_intensity_factor: float = DEFAULT_COAL_INTENSITY_FACTOR,
) -> Union[float, np.ndarray, pd.Series]:
    """
    Calculate the relatable coal equivalent not burned in thermal power generation.

    Args:
        generation_mwh: Solar power generation in MWh.
        coal_intensity_factor: Coal requirement in tonnes per MWh (~0.60 t/MWh).

    Returns:
        Equivalent thermal coal saved in metric tonnes.
    """
    if isinstance(generation_mwh, (pd.Series, np.ndarray)):
        return np.maximum(0.0, generation_mwh) * float(coal_intensity_factor)
    return max(0.0, float(generation_mwh)) * float(coal_intensity_factor)


def compute_carbon_summary(
    generation_kwh: Union[float, np.ndarray, pd.Series],
    price_per_tonne: float = 750.0,
    emission_factor: float = DEFAULT_CEA_EMISSION_FACTOR,
) -> Dict[str, float]:
    """Compute all carbon impact metrics from generation in kWh."""
    total_kwh = float(np.sum(generation_kwh))
    total_mwh = total_kwh / 1000.0

    co2_tonnes = float(co2_avoided_tonnes(total_mwh, emission_factor=emission_factor))
    val_inr = float(indicative_carbon_value_inr(co2_tonnes, price_per_tonne=price_per_tonne))
    coal_tonnes = float(coal_equivalent_tonnes(total_mwh))

    return {
        "generation_kwh": total_kwh,
        "generation_mwh": total_mwh,
        "emission_factor_tco2_per_mwh": emission_factor,
        "carbon_price_inr_per_tonne": price_per_tonne,
        "co2_avoided_tonnes": co2_tonnes,
        "indicative_carbon_value_inr": val_inr,
        "coal_equivalent_tonnes": coal_tonnes,
    }


def main() -> None:
    # Set UTF-8 output on Windows
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

    p = argparse.ArgumentParser(
        description="Compute carbon avoided and indicative financial impact for SolarSense.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--data",
        default="data/processed/plant_aligned.csv",
        help="Path to plant aligned dataset containing generation data",
    )
    p.add_argument(
        "--features-data",
        default="data/processed/plant_features.csv",
        help="Path to plant features CSV",
    )
    p.add_argument(
        "--price-per-tonne",
        type=float,
        default=750.0,
        help="Required/operator-specified voluntary carbon offset price in INR/tCO2",
    )
    p.add_argument(
        "--emission-factor",
        type=float,
        default=DEFAULT_CEA_EMISSION_FACTOR,
        help="Grid emission factor in tCO2/MWh",
    )
    p.add_argument(
        "--plant-capacity",
        type=float,
        default=100.0,
        help="Plant capacity in kW (used if converting normalized generation)",
    )
    args = p.parse_args()

    print("=" * 75)
    print("  SolarSense - Carbon & Environmental Impact Analysis")
    print("=" * 75)

    data_path = Path(args.data)
    feat_path = Path(args.features_data)

    gen_kwh_series = None
    if data_path.exists():
        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        if "generation_real_kwh" in df.columns:
            gen_kwh_series = df["generation_real_kwh"].dropna()
        elif "generation_norm" in df.columns:
            gen_kwh_series = df["generation_norm"].dropna() * args.plant_capacity
    elif feat_path.exists():
        df = pd.read_csv(feat_path, index_col=0, parse_dates=True)
        if "generation_real_kwh" in df.columns:
            gen_kwh_series = df["generation_real_kwh"].dropna()
        elif "generation_norm" in df.columns:
            gen_kwh_series = df["generation_norm"].dropna() * args.plant_capacity

    if gen_kwh_series is None or len(gen_kwh_series) == 0:
        print(f"WARNING: No generation data found at {data_path} or {feat_path}.")
        sys.exit(1)

    summary = compute_carbon_summary(
        gen_kwh_series,
        price_per_tonne=args.price_per_tonne,
        emission_factor=args.emission_factor,
    )

    print(f"  Total Clean Generation    : {summary['generation_kwh']:,.1f} kWh ({summary['generation_mwh']:,.2f} MWh)")
    print(f"  Grid Emission Factor      : {summary['emission_factor_tco2_per_mwh']:.3f} tCO2 / MWh (CEA Baseline)")
    print(f"  CO2 Avoided               : {summary['co2_avoided_tonnes']:,.2f} Tonnes CO2e")
    print(f"  Coal Equivalent Saved     : {summary['coal_equivalent_tonnes']:,.2f} Tonnes Thermal Coal")
    print(f"  Indicative Carbon Value   : INR {summary['indicative_carbon_value_inr']:,.2f} "
          f"(@ INR {summary['carbon_price_inr_per_tonne']:,.2f}/tCO2)")
    print("=" * 75)
    print("  * Note: Carbon value is strictly INDICATIVE based on voluntary offset assumptions.")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
