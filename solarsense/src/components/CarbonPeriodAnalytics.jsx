import { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchCarbonAnalysis } from "../api/client";
import { GlobeIcon } from "./Icons";
import { Card, EmptyState, Loading, chartGrid, chartTick, glassTooltipStyle } from "./ui";

function aggregate(rows, mode) {
  const groups = new Map();
  rows.forEach((r) => {
    const period =
      mode === "month"
        ? r.date.slice(0, 7)
        : mode === "year"
          ? r.date.slice(0, 4)
          : r.date;
    const v = groups.get(period) || {
      period,
      energy_kwh: 0,
      co2_avoided_tonnes: 0,
      indicative_carbon_value_inr: 0,
    };
    v.energy_kwh += r.energy_kwh;
    v.co2_avoided_tonnes += r.co2_avoided_tonnes;
    v.indicative_carbon_value_inr += r.indicative_carbon_value_inr;
    groups.set(period, v);
  });
  return [...groups.values()];
}

export default function CarbonPeriodAnalytics() {
  const [data, setData] = useState(null);
  const [mode, setMode] = useState("day");
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");

  useEffect(() => {
    fetchCarbonAnalysis()
      .then(setData)
      .catch(() => setData([]));
  }, []);

  const rows = useMemo(
    () =>
      aggregate(
        (data || []).filter((r) => (!start || r.date >= start) && (!end || r.date <= end)),
        mode
      ),
    [data, mode, start, end]
  );

  const totals = rows.reduce(
    (a, r) => ({
      energy: a.energy + r.energy_kwh,
      co2: a.co2 + r.co2_avoided_tonnes,
      value: a.value + r.indicative_carbon_value_inr,
    }),
    { energy: 0, co2: 0, value: 0 }
  );

  return (
    <Card
      icon={<GlobeIcon className="h-4 w-4" />}
      title="Period Carbon Breakdown"
      subtitle="Aggregate avoided emissions by day, month, or year (indicative estimate, not a certified credit)."
      action={
        <div className="flex rounded-xl border border-slate-200/80 bg-slate-100/80 p-0.5">
          {[
            ["day", "Day"],
            ["month", "Month"],
            ["year", "Year"],
          ].map(([id, label]) => (
            <button
              key={id}
              onClick={() => setMode(id)}
              className={`rounded-lg px-3 py-1 text-xs font-bold transition ${
                mode === id
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      }
    >
      {!data ? (
        <Loading label="Loading carbon period data…" />
      ) : !data.length ? (
        <EmptyState title="Carbon period data unavailable" />
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-1.5 text-xs font-semibold text-slate-500">
              <span>From</span>
              <input
                type="date"
                value={start}
                onChange={(e) => setStart(e.target.value)}
                className="date-input"
              />
            </label>
            <label className="flex items-center gap-1.5 text-xs font-semibold text-slate-500">
              <span>To</span>
              <input
                type="date"
                value={end}
                onChange={(e) => setEnd(e.target.value)}
                className="date-input"
              />
            </label>
            {(start || end) && (
              <button
                onClick={() => {
                  setStart("");
                  setEnd("");
                }}
                className="text-xs font-bold text-emerald-700 hover:underline"
              >
                Reset range
              </button>
            )}
          </div>

          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            <Metric label="Energy generated" value={`${(totals.energy / 1000).toFixed(2)} MWh`} />
            <Metric label="Estimated CO₂ avoided" value={`${totals.co2.toFixed(2)} tCO₂`} />
            <Metric
              label="Indicative estimate"
              value={`₹${Math.round(totals.value).toLocaleString("en-IN")}`}
            />
          </div>

          <div className="mt-5 h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={rows} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
                <defs>
                  <linearGradient id="co2PeriodFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#10b981" stopOpacity={0.35} />
                    <stop offset="100%" stopColor="#10b981" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke={chartGrid} strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="period" tick={chartTick} axisLine={false} tickLine={false} minTickGap={24} />
                <YAxis tick={chartTick} axisLine={false} tickLine={false} />
                <Tooltip
                  formatter={(v) => [`${Number(v).toFixed(3)} tCO₂`, "CO₂ avoided"]}
                  contentStyle={glassTooltipStyle}
                />
                <Area
                  type="monotone"
                  dataKey="co2_avoided_tonnes"
                  stroke="#059669"
                  strokeWidth={2.5}
                  fill="url(#co2PeriodFill)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </>
      )}
    </Card>
  );
}

function Metric({ label, value }) {
  return (
    <div className="sub-tile p-3.5">
      <p className="text-[10px] font-bold uppercase tracking-[0.08em] text-slate-400">{label}</p>
      <p className="mt-1 font-display text-lg font-extrabold text-slate-900 tabular-nums">
        {value}
      </p>
    </div>
  );
}
