<div align="center">
  <img src="solarsense/src/assets/logo.png" alt="SolarSense Logo" width="380" />

  <h3>Transfer-Learning Solar Power Forecasting, Operational Decision Support &amp; Carbon Analytics</h3>

  <p>
    An end-to-end machine learning pipeline, FastAPI REST backend, and interactive React + Three.js dashboard for solar photovoltaic (PV) generation forecasting and environmental impact tracking.
  </p>
</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [ML Pipeline & Model Details](#ml-pipeline--model-details)
- [Quick Start](#quick-start)
- [Running the ML Pipeline](#running-the-ml-pipeline)
- [API Reference](#api-reference)
- [Frontend Dashboard Modules](#frontend-dashboard-modules)
- [Configuration](#configuration)

---

## Overview

**SolarSense** addresses limited local solar plant history by pretraining a stacked LSTM (`SolarLSTM`) and an XGBoost reference model on public multi-source solar generation datasets (PVGIS and Zenodo), then fine-tuning the neural model on local plant telemetry. The trained outputs feed a FastAPI backend (`src/api/server.py`) and a modern React + Vite operations dashboard (`solarsense/`).

---

## Key Features

- **10-Stage Automated ML Pipeline (`run_pipeline.py`):** Data loading, sanity checks, timezone/capacity alignment, cyclical &amp; lag feature engineering, pretraining, fine-tuning, baseline comparison, held-out evaluation, carbon impact modeling, and JSON API export.
- **Transfer Learning (`SolarLSTM`):** 2-layer stacked LSTM (`hidden_size=128`, `dropout=0.3`) with input `LayerNorm` and optional early-layer freezing (`--freeze-early-layers`) for domain adaptation at 1/10th learning rate.
- **Decision-Support Telemetry:** Automated generation alerts (`normal` / `attention` / `alert`), data-backed AI telemetry insights, and day-level variance breakdowns comparing actuals, forecasts, rolling history, and aligned weather inputs.
- **Carbon &amp; Sustainability Ledger:** Calculates cumulative and daily avoided CO₂ emissions using the CEA baseline factor (`0.718 tCO₂/MWh`), coal-not-burned equivalence (`≈0.41 t coal / tCO₂`), and an interactive carbon price explorer (₹/tCO₂).
- **Interactive Web Dashboard (`solarsense/`):** Frosted-glass UI over a full-bleed solar landscape background, interactive 3D solar array (`@react-three/fiber` + `three`), live site irradiance/weather via Open-Meteo, Recharts visualizations, CSV exports, and a `Ctrl/⌘ + K` command palette.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Sources<br/>(Plant CSV, PVGIS, Zenodo)"] --> B["Preprocessing & Alignment<br/>(IST, Hourly, 0-1 Norm)"]
    B --> C["Feature Engineering<br/>(Cyclical Time, Weather, Lags)"]
    C --> D["Pretraining<br/>(SolarLSTM + XGBoost)"]
    D --> E["Fine-Tuning & Baseline<br/>(Local Plant Adaptation)"]
    E --> F["Evaluation & Carbon Impact<br/>(RMSE, MAE, MAPE, CO2)"]
    F --> G["API JSON Exports<br/>(data/processed/api_exports/)"]
    G --> H["FastAPI Server<br/>(http://127.0.0.1:8000)"]
    H --> I["React + Three.js Dashboard<br/>(http://127.0.0.1:5173)"]
```

---

## Project Structure

```text
SolarSense/
├── run_pipeline.py                 # End-to-end 10-stage ML & export runner
├── run_app.bat                     # Windows Batch launcher (FastAPI + Vite)
├── run_app.ps1                     # Windows PowerShell launcher (FastAPI + Vite)
├── setup_venv.ps1                  # Virtual environment & dependency setup script
├── requirements.txt                # Python dependencies (PyTorch, XGBoost, pvlib, etc.)
├── logo.png                        # Original SolarSense brand logo
├── bg image.jpg                    # Dashboard background image
│
├── src/
│   ├── config.py                   # Runtime alert threshold config
│   ├── check_gpu.py                # CUDA / PyTorch device check utility
│   ├── api/
│   │   └── server.py               # FastAPI REST API + static frontend server
│   ├── preprocessing/
│   │   ├── load_plant_data.py      # Plant schema inspection & cleaning
│   │   ├── fetch_pvgis.py          # PVGIS data retrieval utility
│   │   ├── load_kaggle_data.py     # Kaggle dataset loader
│   │   ├── load_zenodo_data.py     # Zenodo dataset loader
│   │   ├── align_sources.py        # Hourly IST alignment & capacity normalization
│   │   ├── features.py             # Cyclical, lag & rolling feature generation
│   │   └── sanity_checks.py        # Non-negativity, night-zero & unit audits
│   ├── pretrain/
│   │   └── train_pretrain.py       # Pretrain SolarLSTM & XGBoost on public data
│   ├── finetune/
│   │   ├── finetune.py             # Fine-tune pretrained SolarLSTM on local plant data
│   │   └── train_baseline.py       # From-scratch local LSTM baseline
│   ├── evaluate/
│   │   └── evaluate.py             # 4-model held-out evaluation & leaderboard
│   ├── carbon/
│   │   └── carbon_impact.py        # Avoided CO2 & indicative INR valuation
│   ├── export/
│   │   └── export_json.py          # Export JSON artifacts for FastAPI/frontend
│   └── utils/
│       ├── model.py                # SolarLSTM, sequence dataset & feature loaders
│       └── seed.py                 # Reproducibility seed helpers
│
├── models/                         # Saved metadata, training histories & XGBoost JSON
├── data/                           # Raw & processed datasets / API exports (gitignored)
└── solarsense/                     # React 19 + Vite 8 + Tailwind CSS v4 frontend
    ├── index.html
    ├── package.json
    ├── vite.config.js              # Dev server & /api proxy to localhost:8000
    ├── public/
    │   └── favicon.png
    └── src/
        ├── App.jsx                 # Shell, routing tabs & command palette
        ├── index.css               # Theme tokens, glass surfaces & background scrim
        ├── api/
        │   ├── client.js           # FastAPI client with offline fallback cache
        │   └── weather.js          # Open-Meteo live irradiance & sky conditions
        ├── hooks/
        │   ├── useCountUp.js       # Animated KPI counters
        │   └── useLiveConditions.js
        ├── components/
        │   ├── Header.jsx          # TopHeader, Sidebar (plant telemetry) & MobileTabs
        │   ├── SmartOverview.jsx   # Unified plant KPIs, AI summary & 3D SolarScene
        │   ├── SolarScene.jsx      # Interactive Three.js solar array render
        │   ├── LiveConditions.jsx  # Real-time site irradiance, temperature & cloud cover
        │   ├── AIInsights.jsx      # Forecast & generation summary statements
        │   ├── GenerationAlerts.jsx
        │   ├── GenerationDifferencePanel.jsx
        │   ├── CarbonPeriodAnalytics.jsx
        │   ├── CommandPalette.jsx  # Ctrl/Cmd+K quick navigation & CSV export
        │   ├── Icons.jsx           # Inline SVG icon library
        │   └── ui.jsx              # Shared Card, StatCard, Loading & EmptyState
        └── views/
            ├── ForecastView.jsx    # Hourly forecast chart, alerts & day breakdown
            ├── ComparisonView.jsx  # Baseline vs transfer model metrics & SkillRing
            ├── SeasonalView.jsx    # Monthly generation profile & peak highlight
            └── CarbonView.jsx      # Cumulative CO2 chart & live ₹/tCO2 slider
```

---

## ML Pipeline & Model Details

### Feature Set (`src/utils/model.py`)

The canonical feature order (`CANONICAL_FEATURE_ORDER`) used across sources is:
- **Weather / Irradiance:** `irradiance`, `ambient_temp`, `module_temp`
- **Cyclical Time:** `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`
- **Temporal Lags & Rolling:** `gen_lag_1d`, `gen_lag_7d`, `gen_roll7d`
- **Target:** `generation_norm` (capacity-normalized generation in `[0, 1]`)

### Pipeline Stages (`run_pipeline.py`)

When raw CSVs are absent in `data/raw/`, `ensure_demo_data_exists()` automatically generates synthetic hourly IST datasets (`plant_data.csv`, `pvgis/pvgis_ist.csv`, `zenodo/zenodo_generation.csv`) so the pipeline runs out of the box:

1. **Load Plant Data** (`src/preprocessing/load_plant_data.py`)
2. **Align Sources** (`src/preprocessing/align_sources.py`)
3. **Feature Engineering** (`src/preprocessing/features.py`)
4. **Sanity Verification** (`src/preprocessing/sanity_checks.py`)
5. **Pretrain LSTM & XGBoost** (`src/pretrain/train_pretrain.py`)
6. **Fine-Tune `SolarLSTM`** (`src/finetune/finetune.py`)
7. **Train Baseline LSTM** (`src/finetune/train_baseline.py`)
8. **Held-Out Evaluation** (`src/evaluate/evaluate.py`)
9. **Carbon Impact** (`src/carbon/carbon_impact.py`)
10. **Export API JSON** (`src/export/export_json.py`)

---

## Quick Start

### Prerequisites

- **Python:** 3.10+ (tested on Python 3.12)
- **Node.js & npm:** Node 18+ (for the Vite + React frontend)
- **FastAPI & Uvicorn:** Required to run `src/api/server.py`

### 1. Python Environment Setup

Using the included PowerShell helper (creates `.venv` and installs `requirements.txt` with PyTorch CUDA 12.1):

```powershell
.\setup_venv.ps1
```

Or manually:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
pip install fastapi uvicorn
```

### 2. Frontend Dependencies Setup

```powershell
cd solarsense
npm install
cd ..
```

### 3. Run the Application

**Option A — One-Click Launchers (Windows):**

```powershell
.\run_app.bat
# or
.\run_app.ps1
```

**Option B — Start Servers Manually:**

Terminal 1 (FastAPI Backend on port `8000`):
```powershell
python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 (React Frontend on port `5173`):
```powershell
cd solarsense
npm run dev -- --host 127.0.0.1 --port 5173
```

Open:
- **Dashboard:** http://127.0.0.1:5173/
- **Backend API:** http://127.0.0.1:8000
- **Interactive API Docs (Swagger):** http://127.0.0.1:8000/docs

> **Production Build:** Running `npm run build` inside `solarsense/` outputs static files to `solarsense/dist/`. When `dist/index.html` exists, `src/api/server.py` serves the built frontend directly at `http://127.0.0.1:8000/`.

---

## Running the ML Pipeline

Execute all 10 stages end-to-end to regenerate features, retrain models, and refresh exported JSON artifacts:

```powershell
# Full run (20 LSTM epochs, 200 XGBoost trees)
python run_pipeline.py

# Fast smoke test (5 LSTM epochs, 30 XGBoost trees)
python run_pipeline.py --quick

# Custom capacity and training budget
python run_pipeline.py --epochs 30 --patience 10 --batch-size 32 --plant-capacity 100.0
```

---

## API Reference

All endpoints are served from [src/api/server.py](src/api/server.py) and read exported artifacts from `data/processed/`:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/status` | Plant capacity (`kW`), test row count, evaluation date range, emission factor, and data quality audit |
| `GET` | `/api/forecast` | Hourly time-series (`timestamp`, `actual`, `baseline_pred`, `finetuned_pred`); supports `limit` &amp; `offset` |
| `GET` | `/api/insights` | Data-backed summary insights comparing forecast vs. observed output and available irradiance context |
| `GET` | `/api/generation-alerts` | Classifies latest day deviation as `normal`, `attention`, or `alert` (optional `threshold_pct` query param) |
| `GET` | `/api/generation-difference?date=YYYY-MM-DD` | Day-level comparison of actuals, forecast, prior-day history, and aligned weather inputs |
| `GET` | `/api/metrics` (alias `/api/comparison`) | Held-out `baseline` vs. `finetuned` metrics (`rmse`, `mae`, `mape`, `skill`) |
| `GET` | `/api/evaluation-leaderboard` | Full 4-model benchmark results from `evaluation_results.json` |
| `GET` | `/api/seasonal` | Monthly aggregated generation totals (`month`, `total_generation_kwh`) |
| `GET` | `/api/carbon` | Cumulative CO₂ avoided (tonnes) and indicative carbon value (₹) |
| `GET` | `/api/carbon-analysis` | Daily energy, CO₂ avoided, and indicative INR breakdown derived from cumulative exports |
| `POST` | `/api/recalculate-carbon` | Recalculates CO₂ &amp; value for custom `carbon_price_per_tonne` and `emission_factor` |

---

## Frontend Dashboard Modules

- **Operations Overview (`SmartOverview.jsx`):** Combines latest-day yield, fine-tuned forecast &amp; deviation percentage, model skill score, cumulative CO₂ avoided, an AI summary, and an interactive 3D solar array (`SolarScene.jsx`) with an hourly generation ticker.
- **Forecast (`ForecastView.jsx`):** Generation alert banner, interactive `ComposedChart` (`Actual`, `Fine-tuned`, `Baseline`, and 7-day rolling `Historical expected`) with `Latest day` / `7D` / `30D` / `Custom` date filters, CSV export, live Open-Meteo site conditions (`LiveConditions.jsx`), AI insights, and day-level variance breakdown.
- **Model Lab (`ComparisonView.jsx`):** Metric comparison table (`RMSE`, `MAE`, `MAPE`, `Forecast Skill Score`), selectable error bar chart, and animated `SkillRing` gauge.
- **Seasonal (`SeasonalView.jsx`):** Annual generation KPIs and interactive monthly bar chart highlighting the peak month with click-to-inspect monthly share and daily average.
- **Carbon Impact (`CarbonView.jsx`):** Live ₹/tCO₂ price explorer slider, coal-not-burned equivalence, period breakdown (`Day` / `Month` / `Year`) via `CarbonPeriodAnalytics.jsx`, and cumulative CO₂ area chart.
- **Command Palette (`CommandPalette.jsx`):** Press `Ctrl + K` (or `⌘ + K`) anywhere to jump between views or trigger forecast/seasonal CSV downloads.

---

## Configuration

- **`SOLARSENSE_GENERATION_ALERT_THRESHOLD_PCT`:** Environment variable controlling the percentage deviation threshold for `/api/generation-alerts` (defaults to `15.0` in [src/config.py](src/config.py)).
- **`VITE_API_BASE`:** Optional frontend environment variable overriding the FastAPI base URL (defaults to `http://localhost:8000` in [solarsense/src/api/client.js](solarsense/src/api/client.js); Vite dev server also proxies `/api` via [solarsense/vite.config.js](solarsense/vite.config.js)).
