// ─────────────────────────────────────────────────────────────
// SolarSense — ALL mock data lives here.
// Delete this file (and point src/api/client.js at fetch())
// when the Python REST backend is ready.
// Shapes match the future REST API 1:1.
// ─────────────────────────────────────────────────────────────

// 1. Forecast View
// GET /api/forecast → [{ timestamp, actual, baseline_pred, finetuned_pred }]
// 48 hourly points (2 days) with a realistic solar bell curve + noise.
function buildForecast() {
  const points = [];
  const start = new Date("2026-09-15T00:00:00");
  for (let i = 0; i < 48; i++) {
    const d = new Date(start.getTime() + i * 3600 * 1000);
    const hour = d.getHours();
    // Bell curve peaking at 13:00, zero at night
    const sun = Math.max(0, Math.sin(((hour - 6) / 12) * Math.PI));
    const actual = +(sun * 8.5 + (sun > 0 ? (Math.sin(i * 1.7) * 0.4 + (Math.random() - 0.5) * 0.5) : 0)).toFixed(2);
    const baseline_pred = +(Math.max(0, actual + (Math.random() - 0.4) * 0.9)).toFixed(2);
    const finetuned_pred = +(Math.max(0, actual + (Math.random() - 0.5) * 0.35)).toFixed(2);
    points.push({
      timestamp: d.toISOString().slice(0, 16),
      actual: +Math.max(0, actual).toFixed(2),
      baseline_pred,
      finetuned_pred,
    });
  }
  return points;
}

export const mockForecast = buildForecast();

// 2. Model Comparison View
// GET /api/metrics → { baseline: {rmse, mae, mape, skill}, finetuned: {...} }
// skill = Forecast Skill Score (0 = reference, higher = better)
export const mockModelComparison = {
  baseline: { rmse: 1.42, mae: 1.05, mape: 12.8, skill: 0.0 },
  finetuned: { rmse: 0.94, mae: 0.68, mape: 7.9, skill: 0.34 },
};

// 3. Seasonal Trend View
// GET /api/seasonal → [{ month, total_generation_kwh }]
export const mockSeasonal = [
  { month: "Jan", total_generation_kwh: 18240 },
  { month: "Feb", total_generation_kwh: 19870 },
  { month: "Mar", total_generation_kwh: 24560 },
  { month: "Apr", total_generation_kwh: 27890 },
  { month: "May", total_generation_kwh: 30120 },
  { month: "Jun", total_generation_kwh: 28740 },
  { month: "Jul", total_generation_kwh: 26480 },
  { month: "Aug", total_generation_kwh: 25930 },
  { month: "Sep", total_generation_kwh: 24110 },
  { month: "Oct", total_generation_kwh: 21870 },
  { month: "Nov", total_generation_kwh: 18450 },
  { month: "Dec", total_generation_kwh: 16980 },
];

// 4. Carbon Impact View
// GET /api/carbon → [{ date, cumulative_co2_tonnes, cumulative_value_inr }]
// Running totals over 30 days. ~0.82 kg CO2 per kWh (India grid factor).
function buildCarbon() {
  const rows = [];
  let co2 = 0;
  let value = 0;
  const start = new Date("2026-08-18");
  for (let i = 0; i < 30; i++) {
    const d = new Date(start.getTime() + i * 86400000);
    const dailyKwh = 780 + Math.sin(i * 0.5) * 60 + Math.random() * 40;
    co2 += (dailyKwh * 0.82) / 1000;
    value += (dailyKwh * 0.82 * 1.2 * 83) / 1000; // indicative ₹/tonne logic
    rows.push({
      date: d.toISOString().slice(0, 10),
      cumulative_co2_tonnes: +co2.toFixed(2),
      cumulative_value_inr: Math.round(value),
    });
  }
  return rows;
}

export const mockCarbon = buildCarbon();

export const mockLastUpdated = new Date().toISOString();
