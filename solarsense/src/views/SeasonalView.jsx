import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchSeasonal } from "../api/client";
import { downloadCSV } from "../utils/download";
import { CalendarIcon, DownloadIcon, FlameIcon, ZapIcon } from "../components/Icons";
import {
  Card,
  EmptyState,
  Loading,
  StatCard,
  chartGrid,
  chartTick,
  glassTooltipStyle,
} from "../components/ui";

export default function SeasonalView() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    let alive = true;
    fetchSeasonal()
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e.message || "Failed to load"))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, []);

  const total = (data || []).reduce((s, r) => s + (r.total_generation_kwh || 0), 0);
  const peak = (data || []).reduce(
    (m, r) => (r.total_generation_kwh > (m?.total_generation_kwh || 0) ? r : m),
    null
  );
  const peakMonth = peak?.month;
  const effective = selected || peakMonth;
  const sel = (data || []).find((r) => r.month === effective);
  const share = sel && total ? ((sel.total_generation_kwh / total) * 100).toFixed(1) : null;
  const dailyAvg = sel ? Math.round(sel.total_generation_kwh / 30).toLocaleString("en-IN") : null;

  const onBarClick = (d, i) => {
    const m = d?.payload?.month ?? d?.month ?? data?.[i]?.month;
    if (!m) return;
    setSelected((s) => (s === m ? null : m));
  };

  const exportCSV = () => {
    if (!data || !data.length) return;
    downloadCSV(
      "solarsense-seasonal.csv",
      ["month", "total_generation_kwh"],
      data.map((r) => [r.month, r.total_generation_kwh])
    );
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div className="fade-up">
          <StatCard
            label="Annual generation"
            value={loading ? "…" : `${total.toLocaleString("en-IN")} kWh`}
            sub="Sum of monthly totals"
            icon={<ZapIcon className="h-4 w-4" />}
            tone="emerald"
          />
        </div>
        <div className="fade-up fade-up-1">
          <StatCard
            label="Peak month"
            value={loading || !peak ? "…" : peak.month}
            sub={peak ? `${peak.total_generation_kwh.toLocaleString("en-IN")} kWh generated` : ""}
            icon={<FlameIcon className="h-4 w-4" />}
            tone="gold"
          />
        </div>
      </div>

      <Card
        icon={<CalendarIcon className="h-4 w-4" />}
        title="Monthly Generation Profile"
        subtitle="Click any bar to inspect monthly share and daily average · Amber indicates peak month"
        action={
          <button
            onClick={exportCSV}
            title="Download monthly data as CSV"
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200/90 bg-white px-3 py-1.5 text-xs font-bold text-slate-700 transition hover:bg-slate-50 active:scale-95"
          >
            <DownloadIcon className="h-3.5 w-3.5 text-emerald-600" />
            CSV
          </button>
        }
      >
        {loading ? (
          <Loading label="Loading seasonal data…" />
        ) : error ? (
          <EmptyState title="Could not load seasonal data" hint={error} />
        ) : !data || data.length === 0 ? (
          <EmptyState title="No seasonal data" hint="No monthly aggregates returned." />
        ) : (
          <div>
            <div className="h-[340px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
                  <defs>
                    <linearGradient id="seasonalFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#34d399" />
                      <stop offset="100%" stopColor="#059669" />
                    </linearGradient>
                    <linearGradient id="seasonalPeak" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#fbbf24" />
                      <stop offset="100%" stopColor="#d97706" />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke={chartGrid} vertical={false} />
                  <XAxis dataKey="month" tick={chartTick} axisLine={false} tickLine={false} />
                  <YAxis
                    tick={chartTick}
                    axisLine={false}
                    tickLine={false}
                    tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`}
                  />
                  <Tooltip
                    formatter={(v) => [`${Number(v).toLocaleString("en-IN")} kWh`, "Generation"]}
                    contentStyle={glassTooltipStyle}
                    cursor={{ fill: "rgba(16,185,129,0.06)" }}
                  />
                  <Bar
                    dataKey="total_generation_kwh"
                    name="Generation"
                    radius={[8, 8, 3, 3]}
                    onClick={onBarClick}
                    style={{ cursor: "pointer" }}
                  >
                    {data.map((row) => (
                      <Cell
                        key={row.month}
                        fill={row.month === peakMonth ? "url(#seasonalPeak)" : "url(#seasonalFill)"}
                        fillOpacity={row.month === effective ? 1 : 0.45}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            {sel && (
              <div className="mt-5 grid grid-cols-3 gap-3 fade-up" aria-live="polite">
                <div className="sub-tile px-3.5 py-3 text-center">
                  <p className="font-display text-lg font-extrabold text-slate-900">{sel.month}</p>
                  <p className="text-[10px] font-bold uppercase tracking-[0.08em] text-slate-400">
                    Selected month
                  </p>
                </div>
                <div className="sub-tile px-3.5 py-3 text-center">
                  <p className="font-display text-lg font-extrabold tabular-nums text-emerald-700">
                    {share}%
                  </p>
                  <p className="text-[10px] font-bold uppercase tracking-[0.08em] text-slate-400">
                    Share of annual
                  </p>
                </div>
                <div className="sub-tile px-3.5 py-3 text-center">
                  <p className="font-display text-lg font-extrabold tabular-nums text-slate-900">
                    {dailyAvg}
                  </p>
                  <p className="text-[10px] font-bold uppercase tracking-[0.08em] text-slate-400">
                    kWh / day avg
                  </p>
                </div>
              </div>
            )}
          </div>
        )}
      </Card>
    </div>
  );
}
