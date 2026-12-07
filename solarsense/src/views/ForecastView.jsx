import { useEffect, useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchForecast } from "../api/client";
import { downloadCSV } from "../utils/download";
import LiveConditions from "../components/LiveConditions";
import AIInsights from "../components/AIInsights";
import GenerationAlerts from "../components/GenerationAlerts";
import GenerationDifferencePanel from "../components/GenerationDifferencePanel";
import {
  BarChartIcon,
  DownloadIcon,
  TargetIcon,
  TrendingUpIcon,
  ZapIcon,
} from "../components/Icons";
import { Card, EmptyState, Loading, StatCard, chartGrid, chartTick } from "../components/ui";

const SERIES = [
  { key: "actual", label: "Actual", color: "#0f172a" },
  { key: "finetuned_pred", label: "Fine-tuned pred.", color: "#059669" },
  { key: "baseline_pred", label: "Baseline pred.", color: "#94a3b8" },
  { key: "historical_expected", label: "Historical expected", color: "#6366f1" },
];

function formatTick(ts) {
  if (!ts) return "";
  const d = new Date(ts);
  return `${String(d.getDate()).padStart(2, "0")}/${String(d.getMonth() + 1).padStart(
    2,
    "0"
  )} ${String(d.getHours()).padStart(2, "0")}:00`;
}

function withHistoricalExpected(rows) {
  const recentByHour = Array.from({ length: 24 }, () => []);
  return (rows || []).map((row) => {
    const hour = Number(String(row.timestamp || "").slice(11, 13));
    const history = recentByHour[hour] || [];
    const historical_expected = history.length
      ? history.reduce((sum, value) => sum + value, 0) / history.length
      : null;
    if (Number.isFinite(row.actual)) {
      history.push(row.actual);
      if (history.length > 7) history.shift();
    }
    return { ...row, historical_expected };
  });
}

function ForecastTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  const difference = row.actual - row.finetuned_pred;
  const percentError = row.actual ? Math.abs(difference / row.actual) * 100 : null;

  return (
    <div className="rounded-xl border border-slate-200/90 bg-white/96 px-3.5 py-3 text-xs shadow-xl backdrop-blur">
      <p className="font-bold text-slate-900 border-b border-slate-100 pb-1.5 mb-2">
        {new Date(label).toLocaleString("en-IN", {
          day: "numeric",
          month: "short",
          hour: "2-digit",
          minute: "2-digit",
        })}
      </p>
      <div className="space-y-1 tabular-nums">
        <div className="flex items-center justify-between gap-4">
          <span className="flex items-center gap-1.5 text-slate-600">
            <span className="h-2 w-2 rounded-full bg-slate-900" /> Actual
          </span>
          <b className="font-mono text-slate-900">{row.actual.toFixed(2)} kWh</b>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="flex items-center gap-1.5 text-slate-600">
            <span className="h-2 w-2 rounded-full bg-emerald-600" /> Fine-tuned
          </span>
          <b className="font-mono text-emerald-700">{row.finetuned_pred.toFixed(2)} kWh</b>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="flex items-center gap-1.5 text-slate-600">
            <span className="h-2 w-2 rounded-full bg-slate-400" /> Baseline
          </span>
          <b className="font-mono text-slate-600">{row.baseline_pred.toFixed(2)} kWh</b>
        </div>
        {row.historical_expected != null && (
          <div className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-slate-600">
              <span className="h-2 w-2 rounded-full bg-indigo-500" /> Historical avg
            </span>
            <b className="font-mono text-indigo-600">
              {row.historical_expected.toFixed(2)} kWh
            </b>
          </div>
        )}
      </div>
      <div className="mt-2 pt-1.5 border-t border-slate-100 flex items-center justify-between gap-4 text-[11px] tabular-nums">
        <span className="text-slate-500">
          Diff:{" "}
          <b className={difference >= 0 ? "text-emerald-700" : "text-rose-600"}>
            {difference >= 0 ? "+" : ""}
            {difference.toFixed(2)} kWh
          </b>
        </span>
        <span className="text-slate-500">
          Err: <b className="text-slate-800">{percentError == null ? "—" : `${percentError.toFixed(1)}%`}</b>
        </span>
      </div>
    </div>
  );
}

export default function ForecastView() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [range, setRange] = useState("7d");
  const [customStart, setCustomStart] = useState("");
  const [customEnd, setCustomEnd] = useState("");
  const [hidden, setHidden] = useState({});

  useEffect(() => {
    let alive = true;
    fetchForecast()
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e.message || "Failed to load"))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, []);

  const enhanced = useMemo(() => withHistoricalExpected(data), [data]);
  const latestDate = data?.length ? String(data[data.length - 1].timestamp).slice(0, 10) : "";

  const filtered = useMemo(() => {
    if (!enhanced?.length) return enhanced;
    if (range === "latest") {
      return enhanced.filter((row) => String(row.timestamp).slice(0, 10) === latestDate);
    }
    if (range === "7d" || range === "30d") {
      const start = new Date(`${latestDate}T00:00:00`);
      start.setDate(start.getDate() - (range === "7d" ? 6 : 29));
      const startDate = start.toISOString().slice(0, 10);
      return enhanced.filter((row) => String(row.timestamp).slice(0, 10) >= startDate);
    }
    return enhanced.filter((row) => {
      const date = String(row.timestamp).slice(0, 10);
      return (!customStart || date >= customStart) && (!customEnd || date <= customEnd);
    });
  }, [enhanced, range, latestDate, customStart, customEnd]);

  const kpis = useMemo(() => {
    if (!filtered || !filtered.length) return null;
    const n = filtered.length;
    const avg = filtered.reduce((s, r) => s + r.actual, 0) / n;
    const mae = (key) => filtered.reduce((s, r) => s + Math.abs(r.actual - r[key]), 0) / n;
    return {
      avg: avg.toFixed(2),
      maeBase: mae("baseline_pred").toFixed(2),
      maeFine: mae("finetuned_pred").toFixed(2),
    };
  }, [filtered]);

  const toggleSeries = (key) => setHidden((h) => ({ ...h, [key]: !h[key] }));

  const exportCSV = () => {
    if (!filtered || !filtered.length) return;
    downloadCSV(
      `solarsense-forecast-${range}.csv`,
      ["timestamp", "actual_kwh", "baseline_pred_kwh", "finetuned_pred_kwh"],
      filtered.map((r) => [r.timestamp, r.actual, r.baseline_pred, r.finetuned_pred])
    );
  };

  return (
    <div className="space-y-6">
      <GenerationAlerts />

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="fade-up">
          <StatCard
            label="Avg generation"
            value={loading || !kpis ? "…" : `${kpis.avg} kWh`}
            sub={`Mean hourly output · ${range}`}
            icon={<ZapIcon className="h-4 w-4" />}
            tone="sky"
          />
        </div>
        <div className="fade-up fade-up-1">
          <StatCard
            label="Fine-tuned MAE"
            value={loading || !kpis ? "…" : `${kpis.maeFine} kWh`}
            sub="Mean absolute error · transfer model"
            icon={<TargetIcon className="h-4 w-4" />}
            tone="emerald"
          />
        </div>
        <div className="fade-up fade-up-2">
          <StatCard
            label="Baseline MAE"
            value={loading || !kpis ? "…" : `${kpis.maeBase} kWh`}
            sub="Mean absolute error · local reference"
            icon={<BarChartIcon className="h-4 w-4" />}
            tone="slate"
          />
        </div>
      </div>

      <Card
        icon={<TrendingUpIcon className="h-4 w-4" />}
        title="Hourly Generation Forecast"
        subtitle="Observed output vs baseline, fine-tuned transfer model, and 7-day rolling hour average"
        action={
          <div className="flex flex-wrap items-center gap-2">
            <div
              className="flex flex-wrap rounded-xl border border-slate-200/80 bg-slate-100/80 p-0.5"
              role="tablist"
              aria-label="Forecast period"
            >
              {[
                { id: "latest", label: "Latest day" },
                { id: "7d", label: "7D" },
                { id: "30d", label: "30D" },
                { id: "custom", label: "Custom" },
              ].map((r) => (
                <button
                  key={r.id}
                  role="tab"
                  aria-selected={range === r.id}
                  onClick={() => setRange(r.id)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-bold transition ${
                    range === r.id
                      ? "bg-white text-slate-900 shadow-xs"
                      : "text-slate-500 hover:text-slate-800"
                  }`}
                >
                  {r.label}
                </button>
              ))}
            </div>
            <button
              onClick={exportCSV}
              title="Download visible data as CSV"
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200/90 bg-white px-3 py-1.5 text-xs font-bold text-slate-700 transition hover:bg-slate-50 active:scale-95"
            >
              <DownloadIcon className="h-3.5 w-3.5 text-emerald-600" />
              CSV
            </button>
          </div>
        }
      >
        {range === "custom" && (
          <div className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200/70 bg-slate-50/70 px-3.5 py-2.5 text-xs text-slate-600">
            <label className="flex items-center gap-1.5 font-semibold">
              <span>From</span>
              <input
                type="date"
                value={customStart}
                max={latestDate}
                onChange={(e) => setCustomStart(e.target.value)}
                className="date-input"
              />
            </label>
            <label className="flex items-center gap-1.5 font-semibold">
              <span>To</span>
              <input
                type="date"
                value={customEnd}
                max={latestDate}
                onChange={(e) => setCustomEnd(e.target.value)}
                className="date-input"
              />
            </label>
          </div>
        )}

        {loading ? (
          <Loading label="Loading forecast…" />
        ) : error ? (
          <EmptyState title="Could not load forecast" hint={error} />
        ) : !filtered || filtered.length === 0 ? (
          <EmptyState title="No forecast data" hint="No forecast points returned for this period." />
        ) : (
          <>
            <div className="mb-4 flex flex-wrap gap-2" aria-label="Toggle series">
              {SERIES.map((s) => {
                const off = !!hidden[s.key];
                return (
                  <button
                    key={s.key}
                    onClick={() => toggleSeries(s.key)}
                    aria-pressed={!off}
                    title={off ? `Show ${s.label}` : `Hide ${s.label}`}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold transition active:scale-95 ${
                      off
                        ? "border-slate-200 bg-slate-100/60 text-slate-400"
                        : "border-slate-200/90 bg-white text-slate-700 shadow-2xs hover:border-slate-300"
                    }`}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ background: off ? "#cbd5e1" : s.color }}
                    />
                    {s.label}
                  </button>
                );
              })}
            </div>

            <div className="h-[340px] sm:h-[390px]">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={filtered} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
                  <defs>
                    <linearGradient id="actualAreaFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#10b981" stopOpacity={0.18} />
                      <stop offset="100%" stopColor="#10b981" stopOpacity={0.01} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke={chartGrid} vertical={false} />
                  <XAxis
                    dataKey="timestamp"
                    tickFormatter={formatTick}
                    minTickGap={48}
                    tick={chartTick}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    label={{
                      value: "kWh",
                      angle: -90,
                      position: "insideLeft",
                      fontSize: 11,
                      fill: "#64748b",
                    }}
                    tick={chartTick}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip content={<ForecastTooltip />} />
                  {!hidden.actual && (
                    <Area
                      type="monotone"
                      dataKey="actual"
                      name="Actual"
                      stroke="#0f172a"
                      strokeWidth={2.25}
                      fill="url(#actualAreaFill)"
                      dot={false}
                      activeDot={{ r: 4, fill: "#0f172a" }}
                    />
                  )}
                  {!hidden.baseline_pred && (
                    <Line
                      type="monotone"
                      dataKey="baseline_pred"
                      name="Baseline pred."
                      stroke="#94a3b8"
                      strokeWidth={1.8}
                      strokeDasharray="5 4"
                      dot={false}
                    />
                  )}
                  {!hidden.finetuned_pred && (
                    <Line
                      type="monotone"
                      dataKey="finetuned_pred"
                      name="Fine-tuned pred."
                      stroke="#059669"
                      strokeWidth={2.6}
                      dot={false}
                      activeDot={{ r: 4, fill: "#059669" }}
                    />
                  )}
                  {!hidden.historical_expected && (
                    <Line
                      type="monotone"
                      dataKey="historical_expected"
                      name="Historical expected"
                      stroke="#6366f1"
                      strokeWidth={1.8}
                      strokeDasharray="3 4"
                      dot={false}
                      connectNulls
                    />
                  )}
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </>
        )}
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        <LiveConditions />
        <AIInsights />
      </div>

      <GenerationDifferencePanel forecastRows={data} />
    </div>
  );
}
