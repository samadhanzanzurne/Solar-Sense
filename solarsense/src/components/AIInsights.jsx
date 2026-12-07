import { useEffect, useState } from "react";
import { fetchInsights } from "../api/client";
import { SparklesIcon } from "./Icons";
import { Card, EmptyState, Loading } from "./ui";

const LEVEL_STYLE = {
  warning: "border-amber-200/90 bg-amber-50/75 text-amber-950",
  info: "border-emerald-200/70 bg-emerald-50/55 text-slate-800",
};

export default function AIInsights() {
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    fetchInsights()
      .then((data) => {
        if (!data) throw new Error("Insights service is unavailable");
        if (alive) setResult(data);
      })
      .catch((err) => alive && setError(err.message || "Unable to generate insights"));
    return () => {
      alive = false;
    };
  }, []);

  return (
    <Card
      icon={<SparklesIcon className="h-4 w-4" />}
      title="AI Telemetry Insights"
      subtitle="Data-backed observations from observed output and fine-tuned forecasts"
      className="h-full"
    >
      {!result && !error ? (
        <Loading label="Analyzing available forecast data…" />
      ) : error ? (
        <EmptyState
          title="Insights unavailable"
          hint="Start the FastAPI service to generate summaries from exported forecasts."
        />
      ) : !result.insights?.length ? (
        <EmptyState
          title="No insights yet"
          hint="More timestamped actual and forecast data is needed."
        />
      ) : (
        <div className="space-y-2.5">
          {result.insights.map((insight) => (
            <article
              key={insight.id}
              className={`rounded-xl border px-3.5 py-3 ${
                LEVEL_STYLE[insight.level] || LEVEL_STYLE.info
              }`}
            >
              <div className="flex items-center gap-2">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    insight.level === "warning" ? "bg-amber-500" : "bg-emerald-500"
                  }`}
                />
                <h3 className="text-xs font-extrabold">{insight.title}</h3>
              </div>
              <p className="mt-1 text-xs leading-relaxed opacity-85">{insight.message}</p>
            </article>
          ))}
          {!result.cause_analysis_available && (
            <p className="pt-1 text-[11px] leading-relaxed text-slate-400">
              {result.cause_analysis_note}
            </p>
          )}
        </div>
      )}
    </Card>
  );
}
