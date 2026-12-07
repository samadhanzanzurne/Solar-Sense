"""
run_pipeline.py
---------------
Master end-to-end execution runner for the SolarSense backend pipeline.

Pipeline Stages Executed in Order:
  1. Data Loading & Sanity Checks (load / validate plant & pretraining sources)
  2. Source Alignment (standardize resolution, IST timezone, capacity normalization)
  3. Feature Engineering (cyclical encodings, weather passthrough, lags, rolling stats)
  4. Pretraining (stacked 2-layer LSTM and XGBoost on combined PVGIS + Zenodo data)
  5. Fine-Tuning (domain adaptation of pretrained LSTM on local plant data)
  6. Baseline Training (from-scratch LSTM on local plant data with matching budget)
  7. Held-Out Evaluation (RMSE, MAE, MAPE, forecast skill score, headline improvement)
  8. Carbon & Environmental Impact (CO2 avoided, coal equivalent, indicative INR value)
  9. API JSON Exports (forecast.json, comparison.json, seasonal.json, carbon.json)
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


class PipelineStage:
    def __init__(self, name: str, command: List[str], description: str):
        self.name = name
        self.command = command
        self.description = description
        self.status = "PENDING"
        self.duration_sec = 0.0
        self.error_msg = ""


def ensure_demo_data_exists() -> None:
    """Ensure sample datasets are available so the pipeline runs out-of-the-box."""
    from src.utils.seed import set_seed
    import numpy as np
    import pandas as pd
    import pytz

    raw_dir = PROJECT_ROOT / "data" / "raw"
    plant_raw = raw_dir / "plant_data.csv"
    pvgis_raw = raw_dir / "pvgis" / "pvgis_ist.csv"
    zenodo_raw = raw_dir / "zenodo" / "zenodo_generation.csv"

    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "pvgis").mkdir(parents=True, exist_ok=True)
    (raw_dir / "zenodo").mkdir(parents=True, exist_ok=True)

    if not plant_raw.exists() or not pvgis_raw.exists() or not zenodo_raw.exists():
        print("[pipeline] Generating initial synthetic raw datasets for pipeline execution...")
        set_seed(42)
        ist = pytz.timezone("Asia/Kolkata")
        dates = pd.date_range("2023-01-01 00:00:00", "2023-12-31 23:00:00", freq="h", tz=ist)
        n = len(dates)
        hour = dates.hour
        doy = dates.dayofyear

        solar_elev = np.maximum(0, np.sin(np.pi * (hour - 6) / 12.0))
        season = 0.8 + 0.2 * np.sin(2 * np.pi * doy / 365.25)
        irrad = np.maximum(0, 1000.0 * (solar_elev ** 1.5) * season + np.random.normal(0, 15, n))
        temp = 22.0 + 10.0 * np.sin(np.pi * (hour - 8) / 12.0) + np.random.normal(0, 1.5, n)
        mod_temp = temp + 0.03 * irrad + np.random.normal(0, 1.0, n)
        gen_norm = np.clip((irrad / 1000.0) * (1.0 - 0.004 * np.maximum(0, mod_temp - 25.0)), 0.0, 1.0)

        # Plant data
        if not plant_raw.exists():
            plant_df = pd.DataFrame({
                "timestamp": dates,
                "power_kw": gen_norm * 100.0,
                "irradiance_wm2": irrad,
                "ambient_temp_c": temp,
                "module_temp_c": mod_temp,
            })
            plant_df.to_csv(plant_raw, index=False)

        # PVGIS data
        if not pvgis_raw.exists():
            pvgis_df = pd.DataFrame({
                "time": dates,
                "P": gen_norm * 1.0,  # 1 kWp system
                "G(i)": irrad,
                "T2m": temp,
            })
            pvgis_df.to_csv(pvgis_raw, index=False)

        # Zenodo data
        if not zenodo_raw.exists():
            zenodo_df = pd.DataFrame({
                "timestamp": dates,
                "generation_kw": gen_norm * 50.0,
                "ghi": irrad,
                "temp_ambient": temp,
            })
            zenodo_df.to_csv(zenodo_raw, index=False)

        print("[pipeline] Synthetic raw datasets prepared in data/raw/.\n")


def run_pipeline(
    quick: bool = False,
    epochs: int = 20,
    patience: int = 7,
    batch_size: int = 32,
    plant_capacity: float = 100.0,
) -> bool:
    """Execute all 9 pipeline stages sequentially."""
    ensure_demo_data_exists()

    epochs_lstm = 5 if quick else epochs
    xgb_trees = 30 if quick else 200

    stages: List[PipelineStage] = [
        # Stage 1: Load Plant Data
        PipelineStage(
            name="1. Load Plant Data",
            command=[sys.executable, "src/preprocessing/load_plant_data.py"],
            description="Inspect raw plant schema, detect units, clean continuity, and flag anomalies",
        ),
        # Stage 2: Align Sources
        PipelineStage(
            name="2. Align Sources",
            command=[
                sys.executable,
                "src/preprocessing/align_sources.py",
                "--pvgis-csv", "data/raw/pvgis/pvgis_ist.csv",
                "--plant-capacity", str(plant_capacity),
                "--pvgis-capacity", "1.0",
                "--zenodo-csv", "data/raw/zenodo/zenodo_generation.csv",
                "--zenodo-capacity", "50.0",
            ],
            description="Standardize hourly resolution, IST timezone, and capacity normalization (0-1)",
        ),
        # Stage 3: Feature Engineering
        PipelineStage(
            name="3. Feature Engineering",
            command=[sys.executable, "src/preprocessing/features.py"],
            description="Construct cyclical time encodings, weather passthrough, 1d/7d lags, and rolling averages",
        ),
        # Stage 4: Sanity Checks
        PipelineStage(
            name="4. Sanity Verification",
            command=[sys.executable, "src/preprocessing/sanity_checks.py", "--csv", "data/processed/plant_features.csv"],
            description="Audit non-negative values, zero night-time generation, and unit consistency",
        ),
        # Stage 5: Pretraining
        PipelineStage(
            name="5. Pretrain LSTM & XGB",
            command=[
                sys.executable,
                "src/pretrain/train_pretrain.py",
                "--epochs", str(epochs_lstm),
                "--xgb-n-estimators", str(xgb_trees),
                "--batch-size", str(batch_size * 2),
            ],
            description="Train 2-layer stacked LSTM and comparison XGBoost on public solar data",
        ),
        # Stage 6: Fine-Tuning
        PipelineStage(
            name="6. Fine-Tune SolarLSTM",
            command=[
                sys.executable,
                "src/finetune/finetune.py",
                "--epochs", str(epochs_lstm),
                "--patience", str(patience),
                "--lr", "1e-4",
                "--batch-size", str(batch_size),
                "--freeze-early-layers",
            ],
            description="Adapt pretrained weights on local plant data at 1/10th LR with early stopping",
        ),
        # Stage 7: Baseline Training
        PipelineStage(
            name="7. Train Baseline LSTM",
            command=[
                sys.executable,
                "src/finetune/train_baseline.py",
                "--epochs", str(epochs_lstm),
                "--patience", str(patience),
                "--lr", "1e-3",
                "--batch-size", str(batch_size),
            ],
            description="Train identical architecture from scratch on plant data to ensure fair parity",
        ),
        # Stage 8: Held-Out Evaluation
        PipelineStage(
            name="8. Evaluate Models",
            command=[
                sys.executable,
                "src/evaluate/evaluate.py",
                "--plant-capacity", str(plant_capacity),
            ],
            description="Benchmark RMSE, MAE, MAPE, and skill score on held-out test data",
        ),
        # Stage 9: Carbon Impact
        PipelineStage(
            name="9. Carbon Impact",
            command=[
                sys.executable,
                "src/carbon/carbon_impact.py",
                "--price-per-tonne", "750.0",
                "--plant-capacity", str(plant_capacity),
            ],
            description="Compute CEA baseline avoided CO2, coal equivalent, and indicative INR value",
        ),
        # Stage 10: API JSON Export
        PipelineStage(
            name="10. Export API JSON",
            command=[
                sys.executable,
                "src/export/export_json.py",
                "--plant-capacity", str(plant_capacity),
                "--carbon-price", "750.0",
            ],
            description="Export forecast, comparison, seasonal, and carbon JSON files for API/frontend",
        ),
    ]

    total_start_time = time.time()
    print("=" * 85)
    print("  SOLARSENSE - END-TO-END AUTOMATED PIPELINE EXECUTION")
    print(f"  Mode: {'QUICK SANITY RUN' if quick else 'FULL PRODUCTION RUN'} | Epochs: {epochs_lstm} | Plant Capacity: {plant_capacity} kW")
    print("=" * 85 + "\n")

    overall_success = True

    for idx, stage in enumerate(stages, 1):
        print(f"[{idx}/{len(stages)}] Starting: {stage.name} ...")
        print(f"       Description: {stage.description}")
        t0 = time.time()

        try:
            res = subprocess.run(
                stage.command,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            stage.duration_sec = time.time() - t0

            if res.returncode == 0:
                stage.status = "PASSED"
                print(f"       -> [PASSED] ({stage.duration_sec:.2f}s)")
            else:
                stage.status = "FAILED"
                overall_success = False
                stage.error_msg = res.stderr or res.stdout
                print(f"       -> [FAILED] ({stage.duration_sec:.2f}s)")
                print(f"       Error output:\n{stage.error_msg[-400:]}\n")
                break
        except Exception as e:
            stage.duration_sec = time.time() - t0
            stage.status = "ERROR"
            stage.error_msg = str(e)
            overall_success = False
            print(f"       -> [ERROR] ({stage.duration_sec:.2f}s): {e}\n")
            break

    total_duration = time.time() - total_start_time

    # -- Print Final Pipeline Summary Report ----------------------------------
    print("\n" + "=" * 85)
    print("  SOLARSENSE PIPELINE EXECUTION REPORT")
    print("=" * 85)
    print(f"{'Stage Name':<30} | {'Status':<10} | {'Time (s)':<10} | {'Description'}")
    print("-" * 85)
    for stage in stages:
        status_display = f"[{stage.status}]"
        print(f"{stage.name:<30} | {status_display:<10} | {stage.duration_sec:<10.2f} | {stage.description}")
    print("=" * 85)
    print(f"  Total Duration: {total_duration:.2f}s | Overall Verdict: {'SUCCESS (ALL PASSED)' if overall_success else 'FAILED'}")
    print("=" * 85 + "\n")

    return overall_success


def main() -> None:
    # Set UTF-8 output on Windows
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

    p = argparse.ArgumentParser(
        description="Run complete SolarSense ML pipeline end-to-end.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--quick", action="store_true", help="Run in fast mode with small epoch budget for quick smoke tests")
    p.add_argument("--epochs", type=int, default=20, help="Training epoch budget for LSTM models")
    p.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size")
    p.add_argument("--plant-capacity", type=float, default=100.0, help="Local plant rated capacity in kW")
    args = p.parse_args()

    success = run_pipeline(
        quick=args.quick,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        plant_capacity=args.plant_capacity,
    )

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
