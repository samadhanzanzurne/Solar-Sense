// Keyless live weather/solar feed — Open-Meteo requires NO api key, NO signup.
// Isolated here (like src/api/client.js) so it can be swapped or extended.
export async function fetchCurrentConditions(lat, lon) {
  const url =
    `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}` +
    `&current=temperature_2m,cloud_cover,shortwave_radiation,is_day` +
    `&timezone=auto&forecast_days=1`;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 9000);
  try {
    const res = await fetch(url, { signal: ctrl.signal });
    if (!res.ok) throw new Error(`Weather service responded ${res.status}`);
    const json = await res.json();
    const c = json.current || {};
    return {
      temperatureC: c.temperature_2m,
      cloudPct: c.cloud_cover,
      ghi: c.shortwave_radiation, // Global Horizontal Irradiance, W/m²
      isDay: c.is_day === 1,
      time: c.time,
      source: "Open-Meteo",
    };
  } finally {
    clearTimeout(timer);
  }
}

// Human-friendly band for the current irradiance level.
export function ghiBand(ghi, isDay) {
  const v = ghi ?? 0;
  if (!isDay || v < 20) return { label: "Night / negligible", cls: "bg-slate-100 text-slate-500 border-slate-200" };
  if (v < 200) return { label: "Low sun", cls: "bg-sky-100/80 text-sky-700 border-sky-200" };
  if (v < 500) return { label: "Moderate", cls: "bg-lime-100/80 text-lime-700 border-lime-200" };
  if (v < 800) return { label: "Strong", cls: "bg-emerald-100/80 text-emerald-700 border-emerald-200" };
  return { label: "Peak sun", cls: "bg-amber-100/80 text-amber-700 border-amber-200" };
}
