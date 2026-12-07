// ─────────────────────────────────────────────────────────────
// SolarSense API layer — Live FastAPI Backend with Seamless Fallback
// Connects to Python FastAPI backend at http://localhost:8000
// ─────────────────────────────────────────────────────────────
import {
  mockCarbon,
  mockForecast,
  mockLastUpdated,
  mockModelComparison,
  mockSeasonal,
} from "../data/mockData";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

async function fetchWithFallback(endpoint, fallbackData) {
  try {
    const controller = new AbortController();
    const id = setTimeout(() => controller.abort(), 4000);
    const res = await fetch(`${API_BASE}${endpoint}`, { signal: controller.signal });
    clearTimeout(id);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.warn(`[SolarSense API] Failed to fetch ${endpoint} (${err.message}). Using local fallback cache.`);
    return fallbackData;
  }
}

export async function fetchStatus() {
  try {
    const controller = new AbortController();
    const id = setTimeout(() => controller.abort(), 4000);
    const res = await fetch(`${API_BASE}/api/status`, { signal: controller.signal });
    clearTimeout(id);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    return { ...data, connected: true };
  } catch {
    return {
      status: "fallback",
      connected: false,
      plant_capacity_kw: 100.0,
      test_rows: mockForecast.length,
      test_range: ["—", "—"],
      emission_factor_tco2_per_mwh: 0.718,
      last_updated: mockLastUpdated,
    };
  }
}

export async function fetchForecast() {
  return fetchWithFallback("/api/forecast", mockForecast);
}

export async function fetchModelComparison() {
  return fetchWithFallback("/api/metrics", mockModelComparison);
}

export async function fetchSeasonal() {
  return fetchWithFallback("/api/seasonal", mockSeasonal);
}

export async function fetchCarbon() {
  return fetchWithFallback("/api/carbon", mockCarbon);
}

export async function fetchCarbonAnalysis() {
  return fetchWithFallback("/api/carbon-analysis", null);
}

export async function fetchInsights() {
  return fetchWithFallback("/api/insights", null);
}

export async function fetchGenerationAlert() {
  return fetchWithFallback("/api/generation-alerts", null);
}

export async function fetchGenerationDifference(date) {
  return fetchWithFallback(`/api/generation-difference?date=${encodeURIComponent(date)}`, null);
}

export async function fetchLastUpdated() {
  try {
    const status = await fetchStatus();
    return status?.last_updated || mockLastUpdated;
  } catch {
    return mockLastUpdated;
  }
}

export { API_BASE };
