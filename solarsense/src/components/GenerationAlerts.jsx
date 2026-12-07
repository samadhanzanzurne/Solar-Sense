import { useEffect, useState } from "react";
import { fetchGenerationAlert } from "../api/client";
import { AlertTriangleIcon, CheckCircleIcon } from "./Icons";

const TONE = {
  normal: {
    wrap: "border-emerald-200/90 bg-emerald-50/75 text-emerald-950",
    badge: "bg-emerald-600 text-white",
    Icon: CheckCircleIcon,
    label: "Normal",
  },
  attention: {
    wrap: "border-amber-200/90 bg-amber-50/80 text-amber-950",
    badge: "bg-amber-500 text-white",
    Icon: AlertTriangleIcon,
    label: "Attention",
  },
  alert: {
    wrap: "border-rose-200/90 bg-rose-50/80 text-rose-950",
    badge: "bg-rose-600 text-white",
    Icon: AlertTriangleIcon,
    label: "Alert",
  },
};

export default function GenerationAlerts() {
  const [alert, setAlert] = useState(null);

  useEffect(() => {
    let alive = true;
    fetchGenerationAlert()
      .then((data) => alive && data && setAlert(data))
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  if (!alert) return null;
  const deviation = alert.actual_vs_predicted_pct;
  const style = TONE[alert.category] || TONE.normal;
  const StatusIcon = style.Icon;

  return (
    <section
      className={`rounded-2xl border px-5 py-4 shadow-xs fade-up ${style.wrap}`}
      aria-live="polite"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <span
            className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${style.badge}`}
          >
            <StatusIcon className="h-4 w-4" />
          </span>
          <div>
            <p className="text-[11px] font-extrabold uppercase tracking-[0.11em]">
              Generation Status · {style.label} ({alert.date})
            </p>
            <p className="mt-0.5 text-xs sm:text-[13px] font-semibold leading-snug">
              {alert.message}
            </p>
          </div>
        </div>
        <span className="rounded-full border border-current/15 bg-white/75 px-3 py-1 text-[11px] font-bold tabular-nums">
          Threshold: ±{alert.threshold_pct}%
        </span>
      </div>

      <dl className="mt-3.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <Metric label="Actual" value={`${alert.actual_kwh.toLocaleString("en-IN")} kWh`} />
        <Metric label="Fine-tuned forecast" value={`${alert.predicted_kwh.toLocaleString("en-IN")} kWh`} />
        <Metric
          label="Forecast deviation"
          value={`${deviation >= 0 ? "+" : ""}${deviation}%`}
        />
        <Metric
          label="Recent daily avg"
          value={
            alert.recent_average_kwh == null
              ? "—"
              : `${alert.recent_average_kwh.toLocaleString("en-IN")} kWh`
          }
        />
      </dl>
    </section>
  );
}

function Metric({ label, value }) {
  return (
    <div className="rounded-xl border border-current/10 bg-white/60 px-3 py-2">
      <dt className="text-[10px] font-bold uppercase tracking-[0.08em] opacity-65">{label}</dt>
      <dd className="mt-0.5 font-mono text-xs sm:text-sm font-bold tabular-nums">{value}</dd>
    </div>
  );
}
