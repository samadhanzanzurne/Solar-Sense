import { Suspense, lazy, useEffect, useState } from "react";
import {
  fetchCarbon,
  fetchForecast,
  fetchGenerationAlert,
  fetchInsights,
  fetchModelComparison,
} from "../api/client";
import { useCountUp, useInView } from "../hooks/useCountUp";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  LeafIcon,
  SparklesIcon,
  TargetIcon,
  TrendingUpIcon,
  ZapIcon,
} from "./Icons";
import { SceneBoundary, SceneFallback } from "./SceneFallback";
import Tilt from "./Tilt";
import { EmptyState, Loading } from "./ui";

const SolarScene = lazy(() => import("./SolarScene"));

const STATUS_BADGE = {
  normal: {
    label: "Within Expected Range",
    cls: "bg-emerald-500/10 text-emerald-700 border-emerald-500/25",
    Icon: CheckCircleIcon,
  },
  attention: {
    label: "Moderate Deviation",
    cls: "bg-amber-500/10 text-amber-700 border-amber-500/25",
    Icon: AlertTriangleIcon,
  },
  alert: {
    label: "Significant Deviation",
    cls: "bg-rose-500/10 text-rose-700 border-rose-500/25",
    Icon: AlertTriangleIcon,
  },
};

function hourLabel(ts) {
  const d = new Date(ts);
  return `${String(d.getHours()).padStart(2, "0")}:00`;
}

function Counter({ value, decimals = 0, suffix = "" }) {
  const v = useCountUp(value ?? 0, { decimals, start: value != null });
  if (value == null) return <span>…</span>;
  return (
    <span className="tabular-nums">
      {v.toLocaleString("en-IN", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      })}
      {suffix}
    </span>
  );
}

export default function SmartOverview({ onSelect }) {
  const [state, setState] = useState(null);
  const [ticker, setTicker] = useState([]);
  const [error, setError] = useState("");
  const { ref: sceneRef, inView: sceneVisible } = useInView({ threshold: 0.1 });

  useEffect(() => {
    let alive = true;
    Promise.all([
      fetchForecast(),
      fetchGenerationAlert(),
      fetchInsights(),
      fetchCarbon(),
      fetchModelComparison(),
    ])
      .then(([forecast, alert, insights, carbon, metrics]) => {
        if (!alive) return;
        if (!forecast?.length) throw new Error("Overview data is unavailable");

        const date = String(forecast.at(-1).timestamp).slice(0, 10);
        const dayRows = forecast.filter((r) => String(r.timestamp).slice(0, 10) === date);
        const actual = dayRows.reduce((s, r) => s + (r.actual || 0), 0);
        const predicted = dayRows.reduce((s, r) => s + (r.finetuned_pred || 0), 0);
        const totalCo2 = carbon?.length ? carbon[carbon.length - 1].cumulative_co2_tonnes : 0;
        const skill = metrics?.finetuned?.skill != null ? metrics.finetuned.skill * 100 : null;

        setState({
          date,
          actual,
          predicted,
          totalCo2,
          skill,
          alert,
          summary: insights?.insights?.[0]?.message || null,
        });
        setTicker(forecast.filter((_, i) => i % 3 === 0));
      })
      .catch((e) => alive && setError(e.message || "Unable to load overview"));

    return () => {
      alive = false;
    };
  }, []);

  const badge = state?.alert ? STATUS_BADGE[state.alert.category] || STATUS_BADGE.normal : null;
  const BadgeIcon = badge?.Icon;
  const deltaPct =
    state && state.predicted > 0
      ? ((state.actual - state.predicted) / state.predicted) * 100
      : null;

  return (
    <section className="glass-card overflow-hidden fade-up">
      <div className="grid gap-6 p-5 sm:p-7 lg:grid-cols-[1.25fr_0.95fr] items-stretch">
        {/* Left: Telemetry summary + 4 KPI tiles */}
        <div className="flex flex-col justify-between gap-5">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="chip">
                <SparklesIcon className="h-3.5 w-3.5" />
                Plant Operations
              </span>
              {state?.date && (
                <span className="rounded-full border border-slate-200/80 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-600 tabular-nums">
                  Latest day: {state.date}
                </span>
              )}
              {badge && BadgeIcon && (
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-bold ${badge.cls}`}
                >
                  <BadgeIcon className="h-3.5 w-3.5" />
                  {badge.label}
                </span>
              )}
            </div>

            <h1 className="mt-3.5 font-display text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 leading-tight">
              Clean power,{" "}
              <span className="text-gradient-solar">forecasted with precision.</span>
            </h1>

            {state?.summary ? (
              <p className="mt-2.5 text-[13px] leading-relaxed text-slate-600 max-w-xl">
                {state.summary}
              </p>
            ) : (
              <p className="mt-2.5 text-[13px] leading-relaxed text-slate-500 max-w-xl">
                Real-time telemetry, transfer-learning generation forecasts, seasonal trends, and
                carbon impact in one operational workspace.
              </p>
            )}
          </div>

          {!state && !error ? (
            <Loading label="Loading plant telemetry…" />
          ) : error ? (
            <EmptyState
              title="Overview unavailable"
              hint="Start the FastAPI server to inspect live plant telemetry."
            />
          ) : (
            <div className="grid grid-cols-2 gap-3">
              <div className="sub-tile p-3.5">
                <div className="flex items-center justify-between text-slate-400">
                  <span className="text-[10px] font-bold uppercase tracking-[0.08em]">
                    Latest Day Yield
                  </span>
                  <ZapIcon className="h-3.5 w-3.5 text-sky-600" />
                </div>
                <p className="mt-1.5 font-display text-xl font-extrabold text-slate-900">
                  <Counter value={state.actual} decimals={1} suffix=" kWh" />
                </p>
                <p className="mt-0.5 text-[11px] text-slate-500">Observed output</p>
              </div>

              <div className="sub-tile p-3.5">
                <div className="flex items-center justify-between text-slate-400">
                  <span className="text-[10px] font-bold uppercase tracking-[0.08em]">
                    Fine-Tuned Pred.
                  </span>
                  <TrendingUpIcon className="h-3.5 w-3.5 text-emerald-600" />
                </div>
                <div className="mt-1.5 flex items-baseline gap-2 flex-wrap">
                  <p className="font-display text-xl font-extrabold text-slate-900">
                    <Counter value={state.predicted} decimals={1} suffix=" kWh" />
                  </p>
                  {deltaPct != null && (
                    <span
                      className={`text-[11px] font-bold tabular-nums ${
                        Math.abs(deltaPct) >= 15 ? "text-amber-600" : "text-emerald-600"
                      }`}
                    >
                      ({deltaPct >= 0 ? "+" : ""}
                      {deltaPct.toFixed(1)}%)
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-[11px] text-slate-500">Transfer model</p>
              </div>

              <div className="sub-tile p-3.5">
                <div className="flex items-center justify-between text-slate-400">
                  <span className="text-[10px] font-bold uppercase tracking-[0.08em]">
                    Model Skill
                  </span>
                  <TargetIcon className="h-3.5 w-3.5 text-amber-600" />
                </div>
                <p className="mt-1.5 font-display text-xl font-extrabold text-slate-900">
                  {state.skill != null ? <Counter value={state.skill} suffix="%" /> : "—"}
                </p>
                <p className="mt-0.5 text-[11px] text-slate-500">Held-out skill score</p>
              </div>

              <div className="sub-tile p-3.5">
                <div className="flex items-center justify-between text-slate-400">
                  <span className="text-[10px] font-bold uppercase tracking-[0.08em]">
                    CO₂ Avoided
                  </span>
                  <LeafIcon className="h-3.5 w-3.5 text-emerald-600" />
                </div>
                <p className="mt-1.5 font-display text-xl font-extrabold text-slate-900">
                  <Counter value={state.totalCo2} decimals={1} suffix=" t" />
                </p>
                <p className="mt-0.5 text-[11px] text-slate-500">Cumulative offset</p>
              </div>
            </div>
          )}

          {onSelect && (
            <div className="flex flex-wrap gap-2 pt-0.5">
              <button
                onClick={() => onSelect("forecast")}
                className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-4 py-2 text-xs font-bold text-white shadow-sm transition hover:bg-slate-800 active:scale-97"
              >
                <TrendingUpIcon className="h-3.5 w-3.5 text-emerald-400" />
                Inspect Forecast
              </button>
              <button
                onClick={() => onSelect("comparison")}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-bold text-slate-700 transition hover:bg-slate-50 active:scale-97"
              >
                Model Benchmark
              </button>
            </div>
          )}
        </div>

        {/* Right: Interactive 3D Solar Array */}
        <Tilt max={5} className="flex flex-col">
          <div
            ref={sceneRef}
            className="relative flex-1 min-h-[250px] lg:min-h-[300px] overflow-hidden rounded-2xl border border-slate-200/80 bg-gradient-to-b from-emerald-100/70 via-teal-50/70 to-amber-50/60 shadow-inner"
          >
            {sceneVisible ? (
              <SceneBoundary>
                <Suspense fallback={<SceneFallback />}>
                  <SolarScene />
                </Suspense>
              </SceneBoundary>
            ) : (
              <SceneFallback />
            )}
            <span className="pointer-events-none absolute left-3 top-3 rounded-full border border-white/80 bg-white/85 px-2.5 py-1 text-[11px] font-bold text-slate-700 shadow-xs backdrop-blur">
              3D Array · Live Render
            </span>
            <span className="pointer-events-none absolute right-3 bottom-3 rounded-full border border-white/80 bg-white/85 px-2.5 py-1 text-[11px] font-semibold text-slate-500 shadow-xs backdrop-blur">
              Drag to orbit
            </span>
          </div>
        </Tilt>
      </div>

      {/* Subtle animated telemetry ticker */}
      {ticker.length > 0 && (
        <div className="border-t border-slate-200/60 bg-slate-50/75">
          <div className="marquee relative overflow-hidden" aria-hidden="true">
            <div className="marquee-track flex w-max items-center gap-8 px-4 py-2.5 text-[11px] font-semibold text-slate-500">
              {[...ticker, ...ticker].map((p, i) => (
                <span key={i} className="flex items-center gap-2 whitespace-nowrap">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                  <span className="font-mono text-slate-400">{hourLabel(p.timestamp)}</span>
                  <span className="font-mono font-bold text-slate-800 tabular-nums">
                    {p.actual.toFixed(1)} kWh
                  </span>
                </span>
              ))}
            </div>
            <div className="pointer-events-none absolute inset-y-0 left-0 w-14 bg-gradient-to-r from-slate-50 to-transparent" />
            <div className="pointer-events-none absolute inset-y-0 right-0 w-14 bg-gradient-to-l from-slate-50 to-transparent" />
          </div>
        </div>
      )}
    </section>
  );
}
