import { LeafIcon } from "./Icons";

// Shared chart theming so every view stays consistent.
export const glassTooltipStyle = {
  borderRadius: 14,
  border: "1px solid rgba(15, 23, 42, 0.08)",
  background: "rgba(255, 255, 255, 0.96)",
  backdropFilter: "blur(12px)",
  boxShadow: "0 12px 32px -8px rgba(15, 23, 42, 0.14)",
  fontSize: 12,
  padding: "10px 14px",
};

export const chartGrid = "#e6ede8";
export const chartTick = { fontSize: 11, fill: "#64748b", fontWeight: 500 };

const ICON_BADGES = {
  amber: "bg-lime-500/12 text-lime-700 border-lime-500/20",
  gold: "bg-amber-500/12 text-amber-700 border-amber-500/20",
  emerald: "bg-emerald-500/12 text-emerald-700 border-emerald-500/20",
  sky: "bg-sky-500/12 text-sky-700 border-sky-500/20",
  rose: "bg-rose-500/12 text-rose-700 border-rose-500/20",
  slate: "bg-slate-500/10 text-slate-700 border-slate-500/15",
};

const GLOW_TONES = {
  amber: "from-lime-300/30 to-transparent",
  gold: "from-amber-300/35 to-transparent",
  emerald: "from-emerald-300/35 to-transparent",
  sky: "from-sky-300/35 to-transparent",
  rose: "from-rose-300/35 to-transparent",
  slate: "from-slate-300/25 to-transparent",
};

export function Card({ title, subtitle, icon, action, children, hover = true, className = "" }) {
  return (
    <section className={`glass-card ${hover ? "hoverable" : ""} p-5 sm:p-6 ${className}`}>
      {(title || action) && (
        <div className="flex flex-wrap items-start justify-between gap-4 mb-5">
          <div className="flex items-start gap-3 min-w-0">
            {icon && (
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-emerald-500/20 bg-emerald-500/10 text-emerald-700">
                {icon}
              </div>
            )}
            <div className="min-w-0">
              {title && (
                <h2 className="text-[15px] sm:text-base font-bold tracking-tight text-slate-900">
                  {title}
                </h2>
              )}
              {subtitle && <p className="text-xs text-slate-500 mt-0.5 leading-relaxed">{subtitle}</p>}
            </div>
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function StatCard({ label, value, sub, icon, tone = "emerald", badge }) {
  const badgeCls = ICON_BADGES[tone] || ICON_BADGES.emerald;
  const glowCls = GLOW_TONES[tone] || GLOW_TONES.emerald;

  return (
    <div className="glass-card hoverable p-5 relative overflow-hidden">
      <div
        className={`pointer-events-none absolute -right-8 -top-8 h-24 w-24 rounded-full bg-gradient-to-br blur-2xl ${glowCls}`}
      />
      <div className="relative flex items-center justify-between gap-2">
        <p className="text-[11px] font-bold uppercase tracking-[0.08em] text-slate-500">{label}</p>
        {icon && (
          <div className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border ${badgeCls}`}>
            {icon}
          </div>
        )}
      </div>
      <div className="relative mt-3 flex items-baseline gap-2 flex-wrap">
        <p className="font-display text-2xl sm:text-[26px] leading-none font-extrabold tracking-tight text-slate-900 tabular-nums">
          {value}
        </p>
        {badge}
      </div>
      {sub && <p className="relative mt-2 text-xs text-slate-500 truncate">{sub}</p>}
    </div>
  );
}

export function Loading({ label = "Loading data…" }) {
  return (
    <div className="py-6" role="status" aria-label={label}>
      <div className="flex items-center gap-2.5">
        <span className="h-4 w-4 animate-spin rounded-full border-2 border-emerald-600 border-t-transparent" />
        <span className="text-xs font-semibold text-slate-500">{label}</span>
      </div>
      <div className="mt-4 space-y-2.5">
        <div className="skeleton h-8" />
        <div className="skeleton h-8 w-11/12" />
        <div className="skeleton h-8 w-9/12" />
      </div>
    </div>
  );
}

export function EmptyState({
  title = "No data available",
  hint = "Once the backend is connected, data will appear here.",
}) {
  return (
    <div className="flex flex-col items-center justify-center py-12 px-6 text-center rounded-2xl border border-dashed border-slate-300/80 bg-slate-50/60">
      <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-emerald-500/10 border border-emerald-500/20 text-emerald-700">
        <LeafIcon className="h-5 w-5" />
      </div>
      <p className="mt-3.5 text-sm font-bold text-slate-900">{title}</p>
      <p className="mt-1 max-w-sm text-xs text-slate-500 leading-relaxed">{hint}</p>
    </div>
  );
}
