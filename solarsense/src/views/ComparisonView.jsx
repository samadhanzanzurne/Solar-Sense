import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchModelComparison } from "../api/client";
import { AwardIcon, BarChartIcon, ScaleIcon } from "../components/Icons";
import {
  Card,
  EmptyState,
  Loading,
  chartGrid,
  chartTick,
  glassTooltipStyle,
} from "../components/ui";

const ROWS = [
  { key: "rmse", label: "RMSE", unit: "kWh", lowerBetter: true },
  { key: "mae", label: "MAE", unit: "kWh", lowerBetter: true },
  { key: "mape", label: "MAPE", unit: "%", lowerBetter: true },
  { key: "skill", label: "Forecast Skill Score", unit: "", lowerBetter: false },
];

const METRICS = [
  { key: "rmse", label: "RMSE" },
  { key: "mae", label: "MAE" },
  { key: "mape", label: "MAPE" },
];

function pctImprovement(baseline, finetuned, lowerBetter) {
  if (lowerBetter) return ((baseline - finetuned) / Math.abs(baseline)) * 100;
  return baseline === 0 ? finetuned * 100 : ((finetuned - baseline) / Math.abs(baseline)) * 100;
}

function SkillRing({ value }) {
  const [on, setOn] = useState(false);
  useEffect(() => {
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      setOn(true);
      return;
    }
    const id = requestAnimationFrame(() => requestAnimationFrame(() => setOn(true)));
    return () => cancelAnimationFrame(id);
  }, []);

  const R = 44;
  const C = 2 * Math.PI * R;
  const clamped = Math.max(0, Math.min(100, value));
  const offset = C * (1 - (on ? clamped : 0) / 100);

  return (
    <div className="relative mx-auto h-36 w-36">
      <svg viewBox="0 0 120 120" className="h-full w-full -rotate-90">
        <defs>
          <linearGradient id="skillGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#10b981" />
            <stop offset="100%" stopColor="#0d9488" />
          </linearGradient>
        </defs>
        <circle cx="60" cy="60" r={R} fill="none" stroke="rgba(15,23,42,0.08)" strokeWidth="11" />
        <circle
          cx="60"
          cy="60"
          r={R}
          fill="none"
          stroke="url(#skillGrad)"
          strokeWidth="11"
          strokeLinecap="round"
          strokeDasharray={C}
          strokeDashoffset={offset}
          style={{ transition: "stroke-dashoffset 1.3s cubic-bezier(0.22,0.8,0.35,1)" }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="font-display text-2xl font-extrabold tabular-nums text-slate-900">
          {value.toFixed(0)}%
        </span>
        <span className="text-[10px] font-bold uppercase tracking-[0.14em] text-slate-400">
          skill
        </span>
      </div>
    </div>
  );
}

export default function ComparisonView() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [picked, setPicked] = useState(["rmse", "mae"]);

  useEffect(() => {
    let alive = true;
    fetchModelComparison()
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e.message || "Failed to load"))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, []);

  const toggleMetric = (key) =>
    setPicked((p) => (p.includes(key) ? p.filter((k) => k !== key) : [...p, key]));

  const barData = useMemo(() => {
    if (!data) return [];
    return METRICS.filter((m) => picked.includes(m.key)).map((m) => ({
      metric: m.label,
      "Local Model": data.baseline[m.key],
      SolarSense: data.finetuned[m.key],
    }));
  }, [data, picked]);

  const rmseGain = data ? pctImprovement(data.baseline.rmse, data.finetuned.rmse, true) : 0;
  const maeGain = data ? pctImprovement(data.baseline.mae, data.finetuned.mae, true) : 0;
  const skillPct = data ? data.finetuned.skill * 100 : 0;
  const transferImprovesRmse = rmseGain > 0;

  return (
    <div className="grid gap-6 xl:grid-cols-[1fr_310px] items-start">
      <div className="space-y-6 min-w-0">
        <Card
          icon={<ScaleIcon className="h-4 w-4" />}
          title="Benchmark Metrics"
          subtitle="Local-data-only baseline vs SolarSense fine-tuned transfer model. Lower error is better."
          action={
            data ? (
              <span
                className={`inline-flex items-center rounded-full border px-3 py-1 text-[11px] font-bold ${
                  transferImprovesRmse
                    ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                    : "border-amber-200 bg-amber-50 text-amber-700"
                }`}
              >
                {transferImprovesRmse
                  ? "Transfer model improves RMSE"
                  : "Baseline currently has lower RMSE"}
              </span>
            ) : null
          }
        >
          {loading ? (
            <Loading label="Loading model metrics…" />
          ) : error ? (
            <EmptyState title="Could not load metrics" hint={error} />
          ) : !data ? (
            <EmptyState title="No metrics available" />
          ) : (
            <div className="overflow-x-auto -mx-1 px-1">
              <table className="w-full text-sm min-w-[520px]">
                <thead>
                  <tr className="text-left border-b border-slate-200/80">
                    <th className="py-2.5 pr-4 text-[11px] font-bold uppercase tracking-[0.08em] text-slate-400">
                      Metric
                    </th>
                    <th className="py-2.5 pr-4 text-[11px] font-bold uppercase tracking-[0.08em] text-slate-400 text-right">
                      Local model
                    </th>
                    <th className="py-2.5 pr-4 text-[11px] font-bold uppercase tracking-[0.08em] text-slate-400 text-right">
                      SolarSense
                    </th>
                    <th className="py-2.5 text-[11px] font-bold uppercase tracking-[0.08em] text-slate-400 text-right">
                      Transfer delta
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {ROWS.map((r) => {
                    const b = data.baseline[r.key];
                    const f = data.finetuned[r.key];
                    const pct = pctImprovement(b, f, r.lowerBetter);
                    const good = pct > 0;
                    return (
                      <tr
                        key={r.key}
                        className="border-b border-slate-100 last:border-0 hover:bg-slate-50/70 transition"
                      >
                        <td className="py-3.5 pr-4 font-bold text-slate-800">
                          {r.label}{" "}
                          {r.unit && <span className="text-slate-400 font-medium">({r.unit})</span>}
                        </td>
                        <td className="py-3.5 pr-4 text-right font-mono text-xs sm:text-sm tabular-nums text-slate-500">
                          {b}
                        </td>
                        <td className="py-3.5 pr-4 text-right font-mono text-xs sm:text-sm tabular-nums font-bold text-slate-900">
                          {f}
                        </td>
                        <td className="py-3.5 text-right">
                          <span
                            className={`inline-block px-2.5 py-0.5 rounded-full text-xs font-bold tabular-nums border ${
                              good
                                ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                                : "bg-rose-50 text-rose-600 border-rose-200"
                            }`}
                          >
                            {good ? "↓" : "↑"} {Math.abs(pct).toFixed(1)}%
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <Card
          icon={<BarChartIcon className="h-4 w-4" />}
          title="Error Metric Comparison"
          subtitle="Select error metrics to chart — lower bars indicate stronger accuracy"
          action={
            <div className="flex flex-wrap gap-1.5" aria-label="Choose metrics">
              {METRICS.map((m) => {
                const on = picked.includes(m.key);
                return (
                  <button
                    key={m.key}
                    onClick={() => toggleMetric(m.key)}
                    aria-pressed={on}
                    className={`rounded-lg px-2.5 py-1 text-xs font-bold border transition active:scale-95 ${
                      on
                        ? "bg-slate-900 text-white border-slate-900"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>
          }
        >
          {loading ? (
            <Loading label="Loading chart…" />
          ) : !barData.length ? (
            <EmptyState
              title="No metrics selected"
              hint="Toggle RMSE, MAE or MAPE above to chart them."
            />
          ) : (
            <div className="h-[290px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={barData} margin={{ top: 8, right: 12, bottom: 8, left: 0 }} barGap={8}>
                  <defs>
                    <linearGradient id="barBase" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#cbd5e1" />
                      <stop offset="100%" stopColor="#94a3b8" />
                    </linearGradient>
                    <linearGradient id="barFine" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#10b981" />
                      <stop offset="100%" stopColor="#0d9488" />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke={chartGrid} vertical={false} />
                  <XAxis
                    dataKey="metric"
                    tick={{ fontSize: 12, fontWeight: 600, fill: "#475569" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis tick={chartTick} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={glassTooltipStyle} cursor={{ fill: "rgba(16,185,129,0.06)" }} />
                  <Legend />
                  <Bar dataKey="Local Model" fill="url(#barBase)" radius={[8, 8, 3, 3]} />
                  <Bar dataKey="SolarSense" fill="url(#barFine)" radius={[8, 8, 3, 3]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
      </div>

      <div className="fade-up fade-up-1 min-w-0">
        <Card
          icon={<AwardIcon className="h-4 w-4" />}
          title="Transfer Summary"
          subtitle="Fine-tuned model vs local baseline"
        >
          {loading ? (
            <Loading label="Scoring…" />
          ) : error || !data ? (
            <EmptyState title="No score yet" />
          ) : (
            <>
              <SkillRing value={skillPct} />
              <div className="mt-5 space-y-2.5">
                {[
                  { label: "RMSE gain", pct: rmseGain },
                  { label: "MAE gain", pct: maeGain },
                ].map((g) => (
                  <div
                    key={g.label}
                    className="sub-tile flex items-center justify-between px-3.5 py-2.5"
                  >
                    <span className="text-xs font-bold text-slate-600">{g.label}</span>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-xs font-extrabold tabular-nums ${
                        g.pct > 0
                          ? "bg-emerald-50 border-emerald-200 text-emerald-700"
                          : "bg-rose-50 border-rose-200 text-rose-700"
                      }`}
                    >
                      {g.pct > 0 ? "↓" : "↑"} {Math.abs(g.pct).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
              <p className="mt-4 text-[11px] leading-relaxed text-slate-400">
                Error gains are computed from the held-out evaluation split. A negative gain means
                the baseline achieved lower error on this artifact.
              </p>
            </>
          )}
        </Card>
      </div>
    </div>
  );
}
