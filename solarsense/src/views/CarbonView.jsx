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
import { fetchCarbon } from "../api/client";
import CarbonPeriodAnalytics from "../components/CarbonPeriodAnalytics";
import {
  AlertTriangleIcon,
  CoinsIcon,
  FactoryIcon,
  LeafIcon,
  SlidersIcon,
} from "../components/Icons";
import {
  Card,
  EmptyState,
  Loading,
  StatCard,
  chartGrid,
  chartTick,
  glassTooltipStyle,
} from "../components/ui";

// Indicative conversion: 1 tonne CO₂ ≈ 0.41 tonnes of coal not burned (approx.)
const COAL_FACTOR = 0.41;

export default function CarbonView() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [rate, setRate] = useState(null); // ₹ per tonne of CO₂

  useEffect(() => {
    let alive = true;
    fetchCarbon()
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e.message || "Failed to load"))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, []);

  const latest = useMemo(() => (data && data.length ? data[data.length - 1] : null), [data]);

  useEffect(() => {
    if (latest && rate == null && latest.cumulative_co2_tonnes > 0) {
      setRate(Math.max(50, Math.round(latest.cumulative_value_inr / latest.cumulative_co2_tonnes)));
    }
  }, [latest, rate]);

  const pricedValue =
    latest && rate != null ? Math.round(latest.cumulative_co2_tonnes * rate) : null;
  const coalEq = latest ? (latest.cumulative_co2_tonnes * COAL_FACTOR).toFixed(1) : "—";

  return (
    <div className="space-y-6">
      <div className="glass-card flex flex-wrap items-center gap-x-4 gap-y-3 px-5 py-4 fade-up">
        <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-500/20 bg-emerald-500/10 text-emerald-700">
          <SlidersIcon className="h-4 w-4" />
        </div>
        <div className="min-w-[180px]">
          <p className="text-sm font-bold text-slate-900">Carbon Price Explorer</p>
          <p className="text-xs text-slate-500">Adjust indicative ₹/tCO₂ rate live</p>
        </div>
        <input
          type="range"
          min={50}
          max={15000}
          step={50}
          value={rate ?? 100}
          disabled={rate == null}
          onChange={(e) => setRate(Number(e.target.value))}
          aria-label="Carbon price in rupees per tonne"
          className="min-w-[160px] flex-1 accent-emerald-600 disabled:opacity-40 cursor-pointer"
        />
        <span className="chip font-mono tabular-nums">
          ₹{(rate ?? 0).toLocaleString("en-IN")}/t
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="fade-up">
          <StatCard
            label="CO₂ avoided (cumulative)"
            value={loading ? "…" : latest ? `${latest.cumulative_co2_tonnes.toFixed(1)} t` : "—"}
            sub="Running total over test horizon"
            icon={<LeafIcon className="h-4 w-4" />}
            tone="emerald"
          />
        </div>
        <div className="fade-up fade-up-1">
          <StatCard
            label="Indicative Carbon Value"
            value={
              loading || pricedValue == null ? "…" : `₹${pricedValue.toLocaleString("en-IN")}`
            }
            sub="Indicative — not a certified credit"
            icon={<CoinsIcon className="h-4 w-4" />}
            tone="gold"
          />
        </div>
        <div className="fade-up fade-up-2">
          <StatCard
            label="Coal not burned (equiv.)"
            value={loading ? "…" : `${coalEq} t`}
            sub="Approx. 0.41 t coal per tCO₂"
            icon={<FactoryIcon className="h-4 w-4" />}
            tone="slate"
          />
        </div>
      </div>

      <CarbonPeriodAnalytics />

      <Card
        icon={<LeafIcon className="h-4 w-4" />}
        title="Cumulative CO₂ Avoided"
        subtitle="Running emissions offset over time (tonnes CO₂)"
      >
        {loading ? (
          <Loading label="Loading carbon data…" />
        ) : error ? (
          <EmptyState title="Could not load carbon data" hint={error} />
        ) : !data || data.length === 0 ? (
          <EmptyState title="No carbon data" />
        ) : (
          <>
            <div className="h-[320px]">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={data} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
                  <defs>
                    <linearGradient id="co2fill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#10b981" stopOpacity={0.35} />
                      <stop offset="100%" stopColor="#10b981" stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke={chartGrid} vertical={false} />
                  <XAxis
                    dataKey="date"
                    minTickGap={40}
                    tick={chartTick}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    tick={chartTick}
                    axisLine={false}
                    tickLine={false}
                    label={{
                      value: "tonnes",
                      angle: -90,
                      position: "insideLeft",
                      fontSize: 11,
                      fill: "#64748b",
                    }}
                  />
                  <Tooltip
                    formatter={(v, name) =>
                      name === "cumulative_co2_tonnes"
                        ? [`${v} t`, "CO₂ avoided"]
                        : [`₹${Number(v).toLocaleString("en-IN")}`, "Indicative value"]
                    }
                    contentStyle={glassTooltipStyle}
                  />
                  <Area
                    type="monotone"
                    dataKey="cumulative_co2_tonnes"
                    name="cumulative_co2_tonnes"
                    stroke="#059669"
                    strokeWidth={2.5}
                    fill="url(#co2fill)"
                    strokeLinecap="round"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>

            <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-amber-200/80 bg-amber-50/75 px-4 py-3">
              <AlertTriangleIcon className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
              <p className="text-xs leading-relaxed text-amber-950/85">
                Carbon value shown is{" "}
                <span className="font-bold">indicative — not a certified credit value</span>
                {rate != null && (
                  <>
                    {" "}
                    · priced live at{" "}
                    <span className="font-mono font-bold tabular-nums">
                      ₹{rate.toLocaleString("en-IN")}/t
                    </span>
                  </>
                )}
                . Coal equivalence uses an approximate factor (≈0.41 t coal / t CO₂).
              </p>
            </div>
          </>
        )}
      </Card>
    </div>
  );
}
