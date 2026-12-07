import { useEffect, useMemo, useState } from "react";
import { fetchGenerationDifference } from "../api/client";
import { HelpCircleIcon } from "./Icons";
import { Card, EmptyState, Loading } from "./ui";

function datesFromRows(rows) {
  return [
    ...new Set((rows || []).map((row) => String(row.timestamp || "").slice(0, 10)).filter(Boolean)),
  ]
    .sort()
    .reverse();
}

export default function GenerationDifferencePanel({ forecastRows }) {
  const dates = useMemo(() => datesFromRows(forecastRows), [forecastRows]);
  const [selectedDate, setSelectedDate] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (dates.length && !dates.includes(selectedDate)) setSelectedDate(dates[0]);
  }, [dates, selectedDate]);

  useEffect(() => {
    if (!selectedDate) return;
    let alive = true;
    setResult(null);
    setError("");
    fetchGenerationDifference(selectedDate)
      .then((data) => {
        if (!data) throw new Error("Difference analysis is unavailable");
        if (alive) setResult(data);
      })
      .catch((err) => alive && setError(err.message || "Unable to load the selected period"));
    return () => {
      alive = false;
    };
  }, [selectedDate]);

  return (
    <Card
      icon={<HelpCircleIcon className="h-4 w-4" />}
      title="Day-Level Variance Breakdown"
      subtitle="Compare actual daily output against the fine-tuned forecast, recent baseline, and aligned weather inputs."
      action={
        <select
          value={selectedDate}
          onChange={(event) => setSelectedDate(event.target.value)}
          aria-label="Select generation date"
          className="rounded-xl border border-slate-200/90 bg-white px-3 py-1.5 text-xs font-bold text-slate-700 outline-none focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/15"
        >
          {dates.map((date) => (
            <option key={date} value={date}>
              {date}
            </option>
          ))}
        </select>
      }
    >
      {!dates.length ? (
        <EmptyState
          title="No selectable periods"
          hint="Generation and forecast timestamps are required."
        />
      ) : !result && !error ? (
        <Loading label="Comparing the selected day…" />
      ) : error ? (
        <EmptyState title="Difference analysis unavailable" hint={error} />
      ) : (
        <div className="space-y-4">
          <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Value
              label="Actual generation"
              value={`${result.actual_kwh.toLocaleString("en-IN")} kWh`}
            />
            <Value
              label="Fine-tuned forecast"
              value={`${result.predicted_kwh.toLocaleString("en-IN")} kWh`}
            />
            <Value
              label="Net difference"
              value={`${result.difference_kwh >= 0 ? "+" : ""}${result.difference_kwh.toLocaleString(
                "en-IN"
              )} kWh`}
              highlight={result.difference_kwh >= 0 ? "positive" : "negative"}
            />
            <Value
              label="Deviation"
              value={
                result.deviation_pct == null
                  ? "—"
                  : `${result.deviation_pct >= 0 ? "+" : ""}${result.deviation_pct}%`
              }
              highlight={
                result.deviation_pct == null
                  ? undefined
                  : Math.abs(result.deviation_pct) >= 15
                    ? "warn"
                    : "positive"
              }
            />
          </dl>

          <div className="rounded-xl border border-slate-200/70 bg-slate-50/80 px-4 py-2.5 text-xs text-slate-600">
            <span className="font-bold text-slate-700">Historical reference: </span>
            {result.historical_average_kwh == null
              ? "No earlier available days."
              : `${result.historical_average_kwh.toLocaleString(
                  "en-IN"
                )} kWh average across the prior ${result.historical_days} available day${
                  result.historical_days === 1 ? "" : "s"
                }.`}
          </div>

          <div>
            <h3 className="text-xs font-extrabold uppercase tracking-[0.08em] text-slate-500">
              Aligned Model Inputs
            </h3>
            {!result.factors?.length ? (
              <p className="mt-2 text-xs text-slate-500">
                No aligned irradiance or temperature values are available for this day.
              </p>
            ) : (
              <ul className="mt-2.5 grid gap-3 sm:grid-cols-3">
                {result.factors.map((factor) => (
                  <li
                    key={factor.field}
                    className="rounded-xl border border-emerald-200/60 bg-emerald-50/45 px-3.5 py-3 text-xs text-slate-700"
                  >
                    <span className="block font-bold text-slate-800">{factor.label}</span>
                    <span className="mt-1 block font-display text-base font-extrabold text-slate-900 tabular-nums">
                      {factor.current_average} {factor.unit}
                    </span>
                    <span className="mt-1 block text-[11px] text-slate-500">
                      {factor.historical_average == null
                        ? "No historical comparison"
                        : `${factor.comparison} recent avg (${factor.historical_average} ${factor.unit})`}
                    </span>
                  </li>
                ))}
              </ul>
            )}
            <p className="mt-3 text-[11px] leading-relaxed text-slate-400">{result.factor_note}</p>
          </div>
        </div>
      )}
    </Card>
  );
}

function Value({ label, value, highlight }) {
  const color =
    highlight === "positive"
      ? "text-emerald-700"
      : highlight === "negative"
        ? "text-rose-600"
        : highlight === "warn"
          ? "text-amber-600"
          : "text-slate-900";

  return (
    <div className="sub-tile px-3.5 py-3">
      <dt className="text-[10px] font-bold uppercase tracking-[0.08em] text-slate-400">{label}</dt>
      <dd className={`mt-1 font-display text-base font-extrabold tabular-nums ${color}`}>
        {value}
      </dd>
    </div>
  );
}
