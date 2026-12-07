import { Suspense, lazy, useEffect, useState } from "react";
import { fetchCarbon, fetchForecast, fetchModelComparison } from "../api/client";
import { useCountUp, useInView } from "../hooks/useCountUp";
import { SceneBoundary, SceneFallback } from "./SceneFallback";
import Tilt from "./Tilt";

// three.js chunk loads on demand — never blocks first paint.
const SolarScene = lazy(() => import("./SolarScene"));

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

export default function Hero({ onSelect }) {
  const [stats, setStats] = useState(null);
  const [ticker, setTicker] = useState([]);
  const { ref: sceneRef, inView: sceneVisible } = useInView({ threshold: 0.1 });

  useEffect(() => {
    let alive = true;
    Promise.all([fetchForecast(), fetchCarbon(), fetchModelComparison()])
      .then(([forecast, carbon, metrics]) => {
        if (!alive) return;
        setStats({
          yield: forecast.reduce((s, r) => s + r.actual, 0),
          co2: carbon.length ? carbon[carbon.length - 1].cumulative_co2_tonnes : 0,
          skill: metrics.finetuned.skill * 100,
        });
        setTicker(forecast.filter((_, i) => i % 3 === 0));
      })
      .catch(() => alive && setStats({ yield: 0, co2: 0, skill: 0 }));
    return () => {
      alive = false;
    };
  }, []);

  const kpis = [
    { label: "2-day yield", sub: "actual generation", render: <Counter value={stats?.yield} suffix=" kWh" /> },
    { label: "CO₂ avoided", sub: "running total", render: <Counter value={stats?.co2} decimals={1} suffix=" t" /> },
    { label: "Model skill", sub: "fine-tuned score", render: <Counter value={stats?.skill} suffix="%" /> },
  ];

  return (
    <section className="glass-card overflow-hidden fade-up">
      <div className="grid items-center gap-8 p-6 sm:p-10 lg:grid-cols-[1.02fr_0.98fr]">
        {/* Copy + KPIs */}
        <div>
          <div className="flex flex-wrap gap-2">
            <span className="chip">
              <span className="relative flex h-2 w-2">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-70" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-500" />
              </span>
              Live · mock API
            </span>
            <span className="chip">🌿 100% renewable focus</span>
          </div>

          <h1 className="mt-5 text-3xl sm:text-[40px] font-extrabold tracking-tight leading-[1.08] text-slate-900">
            Clean power,
            <br />
            <span className="text-gradient-solar">predicted beautifully.</span>
          </h1>
          <p className="mt-4 max-w-md text-sm sm:text-[15px] leading-relaxed text-slate-500">
            Baseline vs fine-tuned generation forecasts, seasonal trends and carbon
            impact — one glass dashboard for your green-energy fleet.
          </p>

          <div className="mt-6 flex flex-wrap gap-2.5">
            <button
              onClick={() => onSelect("forecast")}
              className="btn-shine rounded-2xl bg-gradient-to-r from-emerald-500 to-teal-600 px-5 py-2.5 text-sm font-bold text-white shadow-lg shadow-emerald-500/40 transition-all hover:-translate-y-0.5 hover:shadow-xl hover:shadow-emerald-500/50 active:translate-y-0 active:scale-95"
            >
              View live forecast ⚡
            </button>
            <button
              onClick={() => onSelect("comparison")}
              className="rounded-2xl border border-white/70 bg-white/60 px-5 py-2.5 text-sm font-bold text-slate-700 backdrop-blur transition-all hover:-translate-y-0.5 hover:bg-white/90 hover:shadow-lg active:translate-y-0 active:scale-95"
            >
              Compare models
            </button>
          </div>

          <div className="mt-8 grid grid-cols-3 gap-3 max-w-md">
            {kpis.map((k, i) => (
              <div
                key={k.label}
                className={`fade-up fade-up-${i} rounded-2xl border border-white/70 bg-white/50 px-4 py-3 backdrop-blur transition-transform hover:-translate-y-0.5`}
              >
                <p className="text-base sm:text-xl font-extrabold tracking-tight text-slate-900">{k.render}</p>
                <p className="mt-1 text-[10px] font-bold uppercase tracking-[0.08em] text-slate-400">{k.label}</p>
              </div>
            ))}
          </div>
        </div>

        {/* 3D visual — mounts only when scrolled into view */}
        <Tilt max={7} className="animate-floaty">
          <div
            ref={sceneRef}
            className="relative h-[260px] sm:h-[300px] lg:h-[330px] overflow-hidden rounded-[20px] border border-white/70 bg-gradient-to-b from-emerald-200/60 via-lime-100/60 to-teal-100/70 shadow-[inset_0_2px_12px_rgba(255,255,255,0.8)]"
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
            <span className="chip pointer-events-none absolute left-3 top-3 !bg-white/70">3D · live render</span>
            <span className="chip pointer-events-none absolute bottom-3 right-3 !bg-white/70">drag to orbit 🖱️</span>
          </div>
        </Tilt>
      </div>

      {/* Energy-flow divider + live generation ticker */}
      <div className="energy-line mx-6 sm:mx-10" aria-hidden="true" />
      {ticker.length > 0 && (
        <div className="marquee relative overflow-hidden bg-white/40 backdrop-blur-xl" aria-hidden="true">
          <div className="marquee-track flex w-max items-center gap-8 px-4 py-3 text-xs font-semibold text-slate-500">
            {[...ticker, ...ticker].map((p, i) => (
              <span key={i} className="flex items-center gap-2 whitespace-nowrap">
                <span className="h-1.5 w-1.5 rounded-full bg-gradient-to-br from-emerald-400 to-teal-600" />
                {hourLabel(p.timestamp)} ·
                <span className="text-slate-800 tabular-nums">{p.actual.toFixed(1)} kWh</span>
              </span>
            ))}
          </div>
          <div className="pointer-events-none absolute inset-y-0 left-0 w-16 bg-gradient-to-r from-white/80 to-transparent" />
          <div className="pointer-events-none absolute inset-y-0 right-0 w-16 bg-gradient-to-l from-white/80 to-transparent" />
        </div>
      )}
    </section>
  );
}
