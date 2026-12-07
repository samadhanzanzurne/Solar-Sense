import { PRESETS, useLiveConditions } from "../hooks/useLiveConditions";
import { ghiBand } from "../api/weather";
import {
  AlertTriangleIcon,
  MapPinIcon,
  RadarIcon,
  RefreshIcon,
  SunLogoIcon,
} from "./Icons";
import { Card } from "./ui";

export default function LiveConditions() {
  const {
    location,
    setLocation,
    useMyLocation,
    geoLoading,
    data,
    loading,
    error,
    refresh,
  } = useLiveConditions();

  const band = data ? ghiBand(data.ghi, data.isDay) : null;
  const inPresets = PRESETS.some((p) => p.id === location.id);

  const metrics = data
    ? [
        {
          label: "Solar irradiance",
          value: `${Math.round(data.ghi ?? 0)} W/m²`,
          extra: (
            <span
              className={`mt-1.5 inline-block rounded-full border px-2 py-0.5 text-[10px] font-bold ${band.cls}`}
            >
              {band.label}
            </span>
          ),
        },
        {
          label: "Ambient temp",
          value: `${(data.temperatureC ?? 0).toFixed(1)}°C`,
          extra: (
            <span className="mt-1.5 block text-[11px] text-slate-400">
              Site air temperature
            </span>
          ),
        },
        {
          label: "Cloud cover",
          value: `${Math.round(data.cloudPct ?? 0)}%`,
          extra: (
            <span className="mt-1.5 block text-[11px] text-slate-400">
              {(data.cloudPct ?? 0) > 60 ? "Expect output dips" : "Clear sky conditions"}
            </span>
          ),
        },
      ]
    : [];

  return (
    <Card
      icon={<RadarIcon className="h-4 w-4" />}
      title="Live Site Conditions"
      subtitle="Real-time irradiance & weather · Open-Meteo"
      className="h-full"
      action={
        <button
          onClick={refresh}
          title="Refresh live weather"
          aria-label="Refresh live weather"
          className="inline-flex h-8 w-8 items-center justify-center rounded-xl border border-slate-200/80 bg-white text-slate-600 transition hover:bg-slate-50 hover:text-slate-900 active:scale-95"
        >
          <RefreshIcon className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
        </button>
      }
    >
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <select
          value={inPresets ? location.id : "custom"}
          onChange={(e) => {
            const p = PRESETS.find((x) => x.id === e.target.value);
            if (p) setLocation(p);
          }}
          aria-label="Monitoring site"
          className="rounded-xl border border-slate-200/90 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 outline-none focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/15"
        >
          {!inPresets && (
            <option value="custom">
              {location.label} ({location.lat}, {location.lon})
            </option>
          )}
          {PRESETS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.label}
            </option>
          ))}
        </select>

        <button
          onClick={useMyLocation}
          disabled={geoLoading}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200/90 bg-white px-3 py-1.5 text-xs font-bold text-slate-600 transition hover:bg-slate-50 hover:text-slate-900 active:scale-95 disabled:opacity-60"
        >
          <MapPinIcon className="h-3.5 w-3.5 text-emerald-600" />
          {geoLoading ? "Locating…" : "My location"}
        </button>

        {data && (
          <span className="ml-auto inline-flex items-center gap-1.5 rounded-full border border-slate-200/80 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-600">
            <SunLogoIcon className={`h-3 w-3 ${data.isDay ? "text-amber-500" : "text-slate-400"}`} />
            {data.isDay ? "Daytime" : "Night"}
          </span>
        )}
      </div>

      {error && (
        <div className="mb-4 flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50/80 px-3.5 py-2.5">
          <AlertTriangleIcon className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
          <p className="text-xs leading-relaxed text-amber-900/85">
            {error}. {data ? "Showing last known readings." : "Model charts remain active below."}
          </p>
        </div>
      )}

      {loading && !data ? (
        <div className="flex items-center gap-2.5 py-6" role="status">
          <span className="h-4 w-4 animate-spin rounded-full border-2 border-emerald-600 border-t-transparent" />
          <span className="text-xs font-medium text-slate-500">Contacting live sky feed…</span>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {metrics.map((m) => (
            <div key={m.label} className="sub-tile px-3.5 py-3">
              <p className="text-[10px] font-bold uppercase tracking-[0.08em] text-slate-400">
                {m.label}
              </p>
              <p className="mt-1 font-display text-lg font-extrabold tracking-tight text-slate-900 tabular-nums">
                {m.value}
              </p>
              {m.extra}
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}
