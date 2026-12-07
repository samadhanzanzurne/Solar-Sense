"""
SolarSense REST API Server
===========================
FastAPI backend that exposes endpoints for:
- /api/status       : Plant capacity, test range, pipeline health
- /api/forecast     : Hourly predictions (actual, baseline_pred, finetuned_pred)
- /api/insights     : Data-backed forecast and generation summary statements
- /api/generation-alerts : Configurable normal/attention/alert classification
- /api/generation-difference : Day-level actual, forecast, history, and available inputs
- /api/metrics      : Model evaluation metrics (RMSE, MAE, MAPE, skill)
- /api/comparison   : Alias for /api/metrics
- /api/seasonal     : Monthly total generation profile
- /api/carbon       : Cumulative CO2 offset and indicative INR value
- /api/recalculate-carbon : Interactive carbon simulator

Also serves the built React frontend when accessing the root URL.
"""

import json
import csv
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from src.config import generation_alert_threshold_pct

# Paths to processed artifacts
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPORTS_DIR = PROJECT_ROOT / "data" / "processed" / "api_exports"
EVAL_PATH = PROJECT_ROOT / "data" / "processed" / "evaluation_results.json"
QUALITY_REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "plant_data_quality_report.json"
PLANT_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "plant_features.csv"
FRONTEND_DIST = PROJECT_ROOT / "solarsense" / "dist"

app = FastAPI(
    title="SolarSense API",
    description="Transfer Learning Solar Generation Forecasting & Carbon Analytics API",
    version="2.0.0",
)

# Enable CORS for frontend applications (e.g. Vite on http://localhost:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_json_file(file_path: Path, default: Any = None) -> Any:
    if not file_path.exists():
        if default is not None:
            return default
        raise HTTPException(
            status_code=404,
            detail=f"Artifact {file_path.name} not found. Please run the backend pipeline first.",
        )
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read {file_path.name}: {str(e)}")


def _number(value: Any) -> Optional[float]:
    """Return a finite numeric value, or None for missing/non-numeric values."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    if isinstance(value, Real) and not isinstance(value, bool):
        value = float(value)
        return value if value == value and abs(value) != float("inf") else None
    return None


def _load_explanatory_feature_rows() -> List[Dict[str, Any]]:
    """Load optional, timestamp-aligned plant features without making them required."""
    if not PLANT_FEATURES_PATH.exists():
        return []
    try:
        with open(PLANT_FEATURES_PATH, "r", encoding="utf-8", newline="") as feature_file:
            return list(csv.DictReader(feature_file))
    except OSError:
        return []


def build_data_insights(
    forecast_rows: List[Dict[str, Any]],
    explanatory_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Create conservative, traceable insights from exported forecast data.

    The export contains historical actuals and model predictions, but no aligned
    weather observations.  This function deliberately reports only generation
    and forecast relationships and never infers a physical cause.
    """
    rows = []
    for row in forecast_rows:
        timestamp = row.get("timestamp")
        actual = _number(row.get("actual"))
        predicted = _number(row.get("finetuned_pred"))
        if timestamp and actual is not None and predicted is not None:
            try:
                parsed = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
            except ValueError:
                continue
            rows.append((parsed, actual, max(0.0, predicted)))

    rows.sort(key=lambda item: item[0])
    explanatory_by_day: Dict[str, Dict[str, List[float]]] = {}
    explanatory_fields = set()
    for row in explanatory_rows or []:
        timestamp = row.get("timestamp")
        if not timestamp:
            continue
        try:
            day_key = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            continue
        for field in ("irradiance", "ambient_temp", "module_temp"):
            value = _number(row.get(field))
            if value is not None:
                explanatory_by_day.setdefault(day_key, {}).setdefault(field, []).append(value)
                explanatory_fields.add(field)
    if len(rows) < 2:
        return {
            "insights": [{
                "id": "insufficient-data",
                "level": "info",
                "title": "More forecast data is needed",
                "message": "At least two timestamped actual and fine-tuned forecast points are required to create a data-backed summary.",
            }],
            "data_coverage": {"forecast_points": len(rows), "explanatory_fields": sorted(explanatory_fields)},
            "cause_analysis_available": bool(explanatory_fields),
            "cause_analysis_note": "No aligned weather or operating-condition fields are available for this period." if not explanatory_fields else "Available weather signals are descriptive and do not establish a single cause.",
        }

    # Group by the local date already represented by the artifact timestamps.
    days: Dict[str, Dict[str, Any]] = {}
    for timestamp, actual, predicted in rows:
        key = timestamp.date().isoformat()
        bucket = days.setdefault(key, {"actual": 0.0, "predicted": 0.0, "points": 0})
        bucket["actual"] += actual
        bucket["predicted"] += predicted
        bucket["points"] += 1

    ordered_days = sorted(days)
    latest_day = ordered_days[-1]
    latest = days[latest_day]
    history_keys = ordered_days[max(0, len(ordered_days) - 8):-1]
    history_actual = [days[key]["actual"] for key in history_keys if days[key]["points"] > 0]
    history_predicted = [days[key]["predicted"] for key in history_keys if days[key]["points"] > 0]
    insights: List[Dict[str, str]] = []

    if history_actual:
        average_actual = sum(history_actual) / len(history_actual)
        delta_pct = ((latest["predicted"] - average_actual) / average_actual * 100.0) if average_actual else 0.0
        direction = "below" if delta_pct < 0 else "above"
        qualifier = "unusually " if abs(delta_pct) >= 15 else ""
        insights.append({
            "id": "forecast-vs-recent-average",
            "level": "warning" if abs(delta_pct) >= 15 else "info",
            "title": "Forecast compared with recent generation",
            "message": (
                f"For {latest_day}, the fine-tuned forecast totals {latest['predicted']:.1f} kWh, "
                f"{abs(delta_pct):.0f}% {qualifier}{direction} the preceding {len(history_actual)}-day actual average "
                f"of {average_actual:.1f} kWh."
            ),
        })

    if latest["predicted"] > 0:
        deviation_pct = (latest["actual"] - latest["predicted"]) / latest["predicted"] * 100.0
        direction = "higher" if deviation_pct >= 0 else "lower"
        insights.append({
            "id": "actual-vs-forecast",
            "level": "warning" if abs(deviation_pct) >= 15 else "info",
            "title": "Observed generation versus forecast",
            "message": (
                f"Observed generation on {latest_day} was {latest['actual']:.1f} kWh, "
                f"{abs(deviation_pct):.0f}% {direction} than the fine-tuned forecast of {latest['predicted']:.1f} kWh."
            ),
        })

        if abs(deviation_pct) >= 15:
            insights.append({
                "id": "cause-unknown",
                "level": "info",
                "title": "Cause cannot be determined from this dataset",
                "message": "Generation differs materially from the forecast, but the exported forecast data does not include aligned weather, irradiance, temperature, cloud, or operating-condition measurements to identify the cause.",
            })

    if history_predicted:
        prior_prediction = history_predicted[-1]
        if prior_prediction > 0:
            trend_pct = (latest["predicted"] - prior_prediction) / prior_prediction * 100.0
            if abs(trend_pct) >= 5:
                direction = "increase" if trend_pct > 0 else "decrease"
                insights.append({
                    "id": "forecast-trend",
                    "level": "info",
                    "title": "Forecast direction",
                    "message": f"The fine-tuned forecast for {latest_day} shows a {abs(trend_pct):.0f}% {direction} from the prior available day.",
                })

    # Irradiance is the only explanatory field used for a possible-generation
    # context statement. It is reported as a measured association, never as a
    # claimed causal explanation.
    latest_irradiance = explanatory_by_day.get(latest_day, {}).get("irradiance", [])
    historical_irradiance = [
        value
        for day_key in history_keys
        for value in explanatory_by_day.get(day_key, {}).get("irradiance", [])
    ]
    if latest_irradiance and historical_irradiance:
        latest_mean = sum(latest_irradiance) / len(latest_irradiance)
        history_mean = sum(historical_irradiance) / len(historical_irradiance)
        if history_mean > 0:
            irradiance_delta = (latest_mean - history_mean) / history_mean * 100.0
            if abs(irradiance_delta) >= 10:
                direction = "lower" if irradiance_delta < 0 else "higher"
                insights.append({
                    "id": "irradiance-context",
                    "level": "info",
                    "title": "Measured irradiance context",
                    "message": (
                        f"Mean measured irradiance on {latest_day} was {latest_mean:.0f} W/m², "
                        f"{abs(irradiance_delta):.0f}% {direction} than the prior available days. "
                        "This may be relevant to the generation difference, but it does not establish the exact cause."
                    ),
                })

    cause_analysis_available = bool(explanatory_fields)

    return {
        "insights": insights[:4],
        "data_coverage": {
            "forecast_points": len(rows),
            "period_start": rows[0][0].isoformat(),
            "period_end": rows[-1][0].isoformat(),
            "explanatory_fields": sorted(explanatory_fields),
        },
        "cause_analysis_available": cause_analysis_available,
        "cause_analysis_note": (
            "Available irradiance and temperature signals are descriptive and do not establish a single cause."
            if cause_analysis_available
            else "No aligned weather or operating-condition fields are available for this period, so causal explanations are not generated."
        ),
    }


def _daily_generation_totals(forecast_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Aggregate valid actual and fine-tuned forecast points into calendar days."""
    daily: Dict[str, Dict[str, float]] = {}
    for row in forecast_rows:
        actual = _number(row.get("actual"))
        predicted = _number(row.get("finetuned_pred"))
        timestamp = row.get("timestamp")
        if actual is None or predicted is None or not timestamp:
            continue
        try:
            day_key = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            continue
        bucket = daily.setdefault(day_key, {"actual": 0.0, "predicted": 0.0, "points": 0.0})
        bucket["actual"] += actual
        bucket["predicted"] += max(0.0, predicted)
        bucket["points"] += 1
    return daily


def _alert_category(deviation_pct: float, threshold_pct: float) -> str:
    """Classify an observed deviation using the configured significant threshold."""
    magnitude = abs(deviation_pct)
    if magnitude >= threshold_pct:
        return "alert"
    if magnitude >= threshold_pct / 2:
        return "attention"
    return "normal"


def build_generation_alert(forecast_rows: List[Dict[str, Any]], threshold_pct: float) -> Dict[str, Any]:
    """Produce a non-diagnostic generation alert for the newest available day."""
    daily = _daily_generation_totals(forecast_rows)
    days = sorted(daily)
    if not days:
        raise ValueError("No valid actual and fine-tuned forecast records are available.")

    selected_day = days[-1]
    current = daily[selected_day]
    prior_days = days[max(0, len(days) - 8):-1]
    recent_actuals = [daily[day]["actual"] for day in prior_days]
    recent_average = sum(recent_actuals) / len(recent_actuals) if recent_actuals else None
    actual_vs_predicted_pct = ((current["actual"] - current["predicted"]) / current["predicted"] * 100.0) if current["predicted"] else 0.0
    predicted_vs_recent_pct = (
        (current["predicted"] - recent_average) / recent_average * 100.0
        if recent_average not in (None, 0) else None
    )
    category = _alert_category(actual_vs_predicted_pct, threshold_pct)
    if predicted_vs_recent_pct is not None and _alert_category(predicted_vs_recent_pct, threshold_pct) == "alert":
        category = "alert"
    elif category == "normal" and predicted_vs_recent_pct is not None and _alert_category(predicted_vs_recent_pct, threshold_pct) == "attention":
        category = "attention"

    if category == "normal":
        message = "Generation is within the configured expected range."
    elif category == "attention":
        message = "Generation is moderately different from the forecast or recent expected level."
    else:
        message = "Generation is significantly different from the forecast or recent expected level. This is a generation alert, not an equipment-fault diagnosis."

    return {
        "category": category,
        "date": selected_day,
        "threshold_pct": threshold_pct,
        "actual_kwh": round(current["actual"], 2),
        "predicted_kwh": round(current["predicted"], 2),
        "recent_average_kwh": round(recent_average, 2) if recent_average is not None else None,
        "actual_vs_predicted_pct": round(actual_vs_predicted_pct, 2),
        "predicted_vs_recent_pct": round(predicted_vs_recent_pct, 2) if predicted_vs_recent_pct is not None else None,
        "message": message,
    }


def build_generation_difference(
    forecast_rows: List[Dict[str, Any]],
    selected_day: str,
    explanatory_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Return transparent, date-specific comparison values and available inputs."""
    daily = _daily_generation_totals(forecast_rows)
    if selected_day not in daily:
        raise ValueError("No generation and fine-tuned forecast data is available for the selected date.")
    days = sorted(daily)
    selected_index = days.index(selected_day)
    history_days = days[max(0, selected_index - 7):selected_index]
    current = daily[selected_day]
    historical_actual = [daily[day]["actual"] for day in history_days]
    historical_average = sum(historical_actual) / len(historical_actual) if historical_actual else None
    difference = current["actual"] - current["predicted"]
    deviation_pct = difference / current["predicted"] * 100.0 if current["predicted"] else None

    values_by_day: Dict[str, Dict[str, List[float]]] = {}
    field_metadata = {
        "irradiance": ("Solar irradiance", "W/m²"),
        "ambient_temp": ("Ambient temperature", "°C"),
        "module_temp": ("Module temperature", "°C"),
    }
    for row in explanatory_rows or []:
        try:
            day_key = datetime.fromisoformat(str(row.get("timestamp", "")).replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            continue
        for field in field_metadata:
            value = _number(row.get(field))
            if value is not None:
                values_by_day.setdefault(day_key, {}).setdefault(field, []).append(value)

    factors = []
    for field, (label, unit) in field_metadata.items():
        current_values = values_by_day.get(selected_day, {}).get(field, [])
        historic_values = [value for day in history_days for value in values_by_day.get(day, {}).get(field, [])]
        if not current_values:
            continue
        current_average = sum(current_values) / len(current_values)
        historical_field_average = sum(historic_values) / len(historic_values) if historic_values else None
        delta_pct = (
            (current_average - historical_field_average) / abs(historical_field_average) * 100.0
            if historical_field_average not in (None, 0) else None
        )
        relation = "similar to"
        if delta_pct is not None and delta_pct >= 5:
            relation = "higher than"
        elif delta_pct is not None and delta_pct <= -5:
            relation = "lower than"
        factors.append({
            "field": field,
            "label": label,
            "unit": unit,
            "current_average": round(current_average, 2),
            "historical_average": round(historical_field_average, 2) if historical_field_average is not None else None,
            "difference_pct": round(delta_pct, 2) if delta_pct is not None else None,
            "comparison": relation,
        })

    return {
        "date": selected_day,
        "actual_kwh": round(current["actual"], 2),
        "predicted_kwh": round(current["predicted"], 2),
        "difference_kwh": round(difference, 2),
        "deviation_pct": round(deviation_pct, 2) if deviation_pct is not None else None,
        "historical_average_kwh": round(historical_average, 2) if historical_average is not None else None,
        "historical_days": len(history_days),
        "factors": factors,
        "factor_note": "Available input variables are descriptive comparisons with prior days; they do not establish the exact cause of a generation difference.",
    }


def build_carbon_analysis(carbon_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Recover daily energy and impact values from the cumulative carbon export.

    The existing export is cumulative. Differences between adjacent records are
    therefore the actual daily values; energy is derived using the same CEA
    emission factor used by the pipeline, not a new estimate.
    """
    parsed_rows = []
    for row in carbon_rows:
        date = row.get("date")
        co2 = _number(row.get("cumulative_co2_tonnes"))
        value = _number(row.get("cumulative_value_inr"))
        if date and co2 is not None and value is not None:
            parsed_rows.append((str(date), max(0.0, co2), max(0.0, value)))
    parsed_rows.sort(key=lambda item: item[0])

    result = []
    previous_co2 = 0.0
    previous_value = 0.0
    emission_factor = 0.718
    for date, cumulative_co2, cumulative_value in parsed_rows:
        daily_co2 = max(0.0, cumulative_co2 - previous_co2)
        daily_value = max(0.0, cumulative_value - previous_value)
        daily_energy_kwh = daily_co2 / emission_factor * 1000.0
        result.append({
            "date": date,
            "energy_kwh": round(daily_energy_kwh, 3),
            "co2_avoided_tonnes": round(daily_co2, 4),
            "indicative_carbon_value_inr": round(daily_value, 2),
            "cumulative_energy_kwh": round(cumulative_co2 / emission_factor * 1000.0, 3),
            "cumulative_co2_tonnes": round(cumulative_co2, 4),
            "cumulative_value_inr": round(cumulative_value, 2),
        })
        previous_co2 = cumulative_co2
        previous_value = cumulative_value
    return result


@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    """Returns plant status, metadata, model performance, and timestamp."""
    eval_data = _load_json_file(EVAL_PATH, default={})
    report = _load_json_file(QUALITY_REPORT_PATH, default={})

    return {
        "status": "online",
        "plant_capacity_kw": eval_data.get("plant_capacity_kw", 100.0),
        "test_rows": eval_data.get("test_rows", 1718),
        "test_range": eval_data.get("test_range", ["2023-10-21", "2023-12-31"]),
        "rmse_improvement_pct": eval_data.get("rmse_improvement_pct", 0.0),
        "mae_improvement_pct": eval_data.get("mae_improvement_pct", 0.0),
        "emission_factor_tco2_per_mwh": 0.718,
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "quality_audit": {
            "missing_hours": report.get("missing_hours_total", 0),
            "negative_rows": report.get("negative_generation_rows", 0),
        },
    }


@app.get("/api/forecast")
def get_forecast(
    limit: Optional[int] = Query(None, description="Limit number of hourly points"),
    offset: int = Query(0, description="Offset for pagination"),
) -> List[Dict[str, Any]]:
    """
    Returns array of hourly forecast items:
    [{ "timestamp": "...", "actual": float, "baseline_pred": float, "finetuned_pred": float }]
    """
    forecast_file = EXPORTS_DIR / "forecast.json"
    data = _load_json_file(forecast_file)
    if not isinstance(data, list):
        raise HTTPException(status_code=500, detail="Invalid forecast.json format")

    if limit is not None:
        return data[offset : offset + limit]
    return data[offset:]


@app.get("/api/insights")
def get_insights() -> Dict[str, Any]:
    """Return conservative AI-style summary statements derived from forecast artifacts."""
    forecast_file = EXPORTS_DIR / "forecast.json"
    data = _load_json_file(forecast_file)
    if not isinstance(data, list):
        raise HTTPException(status_code=500, detail="Invalid forecast.json format")
    return build_data_insights(data, _load_explanatory_feature_rows())


@app.get("/api/generation-alerts")
def get_generation_alerts(
    threshold_pct: Optional[float] = Query(None, gt=0, description="Significant deviation threshold in percent"),
) -> Dict[str, Any]:
    """Classify the newest generation deviation as normal, attention, or alert."""
    data = _load_json_file(EXPORTS_DIR / "forecast.json")
    if not isinstance(data, list):
        raise HTTPException(status_code=500, detail="Invalid forecast.json format")
    try:
        return build_generation_alert(data, threshold_pct or generation_alert_threshold_pct())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/generation-difference")
def get_generation_difference(date: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$")) -> Dict[str, Any]:
    """Explain a selected day's actual-versus-forecast values using available inputs."""
    data = _load_json_file(EXPORTS_DIR / "forecast.json")
    if not isinstance(data, list):
        raise HTTPException(status_code=500, detail="Invalid forecast.json format")
    try:
        return build_generation_difference(data, date, _load_explanatory_feature_rows())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    """
    Returns comparative evaluation metrics:
    { "baseline": { "rmse": ..., "mae": ..., "mape": ..., "skill": ... },
      "finetuned": { "rmse": ..., "mae": ..., "mape": ..., "skill": ... } }
    """
    comp_file = EXPORTS_DIR / "comparison.json"
    return _load_json_file(comp_file)


@app.get("/api/comparison")
def get_comparison() -> Dict[str, Any]:
    """Alias for /api/metrics."""
    return get_metrics()


@app.get("/api/evaluation-leaderboard")
def get_evaluation_leaderboard() -> Dict[str, Any]:
    """Returns the full 4-model benchmark evaluation results."""
    return _load_json_file(EVAL_PATH)


@app.get("/api/seasonal")
def get_seasonal() -> List[Dict[str, Any]]:
    """
    Returns monthly generation profile:
    [{ "month": "Jan", "total_generation_kwh": ... }, ...]
    """
    seasonal_file = EXPORTS_DIR / "seasonal.json"
    return _load_json_file(seasonal_file)


@app.get("/api/carbon")
def get_carbon() -> List[Dict[str, Any]]:
    """
    Returns cumulative carbon avoidance and indicative INR value:
    [{ "date": "...", "cumulative_co2_tonnes": ..., "cumulative_value_inr": ... }, ...]
    """
    carbon_file = EXPORTS_DIR / "carbon.json"
    return _load_json_file(carbon_file)


@app.get("/api/carbon-analysis")
def get_carbon_analysis() -> List[Dict[str, Any]]:
    """Return daily energy, CO₂ avoidance, and indicative value for period analysis."""
    carbon_data = _load_json_file(EXPORTS_DIR / "carbon.json")
    if not isinstance(carbon_data, list):
        raise HTTPException(status_code=500, detail="Invalid carbon.json format")
    return build_carbon_analysis(carbon_data)


class CarbonRecalcRequest(BaseModel):
    carbon_price_per_tonne: float = 1500.0
    emission_factor: float = 0.718


@app.post("/api/recalculate-carbon")
def recalculate_carbon(req: CarbonRecalcRequest) -> List[Dict[str, Any]]:
    """Dynamically recalculates carbon data with custom carbon price or emission factor."""
    carbon_file = EXPORTS_DIR / "carbon.json"
    base_data = _load_json_file(carbon_file)
    if not isinstance(base_data, list):
        raise HTTPException(status_code=500, detail="Invalid carbon data")

    scaled_data = []
    base_factor = 0.718
    for item in base_data:
        base_co2 = item.get("cumulative_co2_tonnes", 0.0)
        co2_scaled = base_co2 * (req.emission_factor / base_factor)
        val_scaled = co2_scaled * req.carbon_price_per_tonne
        scaled_data.append({
            "date": item.get("date"),
            "cumulative_co2_tonnes": round(co2_scaled, 4),
            "cumulative_value_inr": round(val_scaled, 2),
        })
    return scaled_data


# Mount frontend dist files if built
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    if (FRONTEND_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        file_path = FRONTEND_DIST / full_path
        if file_path.exists() and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=True)
