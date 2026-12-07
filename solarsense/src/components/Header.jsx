import solarSenseLogo from "../assets/logo.png";
import {
  CalendarIcon,
  CpuIcon,
  LeafIcon,
  ScaleIcon,
  SearchIcon,
  TrendingUpIcon,
} from "./Icons";

const NAV = [
  {
    id: "forecast",
    label: "Forecast",
    desc: "Hourly predictions & alerts",
    Icon: TrendingUpIcon,
  },
  {
    id: "comparison",
    label: "Model Lab",
    desc: "Transfer-learning metrics",
    Icon: ScaleIcon,
  },
  {
    id: "seasonal",
    label: "Seasonal",
    desc: "Monthly yield profile",
    Icon: CalendarIcon,
  },
  {
    id: "carbon",
    label: "Carbon Impact",
    desc: "CO₂ offset & valuation",
    Icon: LeafIcon,
  },
];

export function Sidebar({ active, onSelect, apiStatus }) {
  const connected = apiStatus?.connected;
  const capacity = apiStatus?.plant_capacity_kw;
  const range = apiStatus?.test_range;

  return (
    <aside className="hidden lg:block w-64 shrink-0 sticky top-20 self-start space-y-4">
      <div className="glass-card p-2.5 flex flex-col gap-1">
        <p className="px-3 pt-1.5 pb-2 text-[10px] font-bold uppercase tracking-[0.12em] text-slate-400">
          Workspace
        </p>
        {NAV.map((item) => {
          const isActive = active === item.id;
          const NavIcon = item.Icon;
          return (
            <button
              key={item.id}
              onClick={() => onSelect(item.id)}
              className={`group relative flex items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-all duration-150 ${
                isActive
                  ? "bg-slate-900 text-white shadow-md shadow-slate-900/15"
                  : "text-slate-600 hover:bg-slate-900/[0.04] hover:text-slate-900"
              }`}
            >
              <span
                className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg transition ${
                  isActive
                    ? "bg-emerald-500 text-white"
                    : "bg-slate-100 text-slate-600 group-hover:bg-emerald-500/10 group-hover:text-emerald-700"
                }`}
              >
                <NavIcon className="h-4 w-4" />
              </span>
              <span className="min-w-0">
                <span
                  className={`block truncate text-[13px] font-bold ${
                    isActive ? "text-white" : "text-slate-800"
                  }`}
                >
                  {item.label}
                </span>
                <span
                  className={`block truncate text-[11px] ${
                    isActive ? "text-slate-300" : "text-slate-400"
                  }`}
                >
                  {item.desc}
                </span>
              </span>
            </button>
          );
        })}
      </div>

      {/* Plant & API telemetry card */}
      <div className="glass-card p-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="relative flex h-2 w-2">
              {connected && (
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
              )}
              <span
                className={`relative inline-flex h-2 w-2 rounded-full ${
                  connected ? "bg-emerald-500" : "bg-amber-500"
                }`}
              />
            </span>
            <p className="text-xs font-bold text-slate-800">
              {connected ? "FastAPI Connected" : "Local Cache"}
            </p>
          </div>
          <CpuIcon className="h-3.5 w-3.5 text-slate-400" />
        </div>

        <dl className="mt-3 space-y-2 border-t border-slate-200/70 pt-3 text-[11px]">
          <div className="flex items-center justify-between">
            <dt className="text-slate-400 font-medium">Plant capacity</dt>
            <dd className="font-mono font-semibold text-slate-700">
              {capacity ? `${capacity} kW` : "—"}
            </dd>
          </div>
          <div className="flex items-center justify-between">
            <dt className="text-slate-400 font-medium">Eval window</dt>
            <dd className="font-mono font-semibold text-slate-700">
              {range && range[0] !== "—" ? `${range[0].slice(5)} → ${range[1].slice(5)}` : "—"}
            </dd>
          </div>
          <div className="flex items-center justify-between">
            <dt className="text-slate-400 font-medium">Grid factor</dt>
            <dd className="font-mono font-semibold text-slate-700">
              {apiStatus?.emission_factor_tco2_per_mwh ?? 0.718} t/MWh
            </dd>
          </div>
        </dl>
      </div>
    </aside>
  );
}

export function MobileTabs({ active, onSelect }) {
  return (
    <div className="lg:hidden -mx-4 px-4 sm:mx-0 sm:px-0 overflow-x-auto">
      <div className="flex gap-2 min-w-max pb-1">
        {NAV.map((item) => {
          const isActive = active === item.id;
          const NavIcon = item.Icon;
          return (
            <button
              key={item.id}
              onClick={() => onSelect(item.id)}
              className={`inline-flex items-center gap-2 rounded-full px-3.5 py-2 text-xs font-bold whitespace-nowrap transition-all border active:scale-95 ${
                isActive
                  ? "bg-slate-900 text-white border-slate-900 shadow-md shadow-slate-900/15"
                  : "bg-white/80 text-slate-600 border-slate-200/80 hover:bg-white"
              }`}
            >
              <NavIcon className="h-3.5 w-3.5" />
              {item.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function TopHeader({ lastUpdated, apiStatus, onOpenPalette }) {
  const connected = apiStatus?.connected;
  const formatted = lastUpdated
    ? new Date(lastUpdated).toLocaleString("en-IN", {
        day: "numeric",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "—";

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/70 bg-white/75 backdrop-blur-xl">
      <div className="mx-auto max-w-[1400px] px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <img
            src={solarSenseLogo}
            alt="SolarSense"
            className="h-9 sm:h-10 w-auto object-contain shrink-0 select-none"
          />
          <div className="hidden sm:flex items-center gap-2 border-l border-slate-200/90 pl-3">
            <span className="inline-flex items-center rounded-md bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-bold text-emerald-700 border border-emerald-500/20">
              v2.0
            </span>
            <p className="hidden md:block text-[11px] font-medium text-slate-500 whitespace-nowrap">
              Transfer-learning solar intelligence
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          {onOpenPalette && (
            <button
              onClick={onOpenPalette}
              title="Command palette (Ctrl+K)"
              className="hidden sm:inline-flex items-center gap-2.5 rounded-xl border border-slate-200/80 bg-white/80 px-3 py-1.5 text-xs font-medium text-slate-500 shadow-xs transition hover:border-slate-300 hover:text-slate-800 active:scale-98"
            >
              <SearchIcon className="h-3.5 w-3.5 text-slate-400" />
              <span>Quick jump…</span>
              <kbd className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-bold text-slate-500">
                ⌘K
              </kbd>
            </button>
          )}

          <span
            className={`hidden md:inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold ${
              connected
                ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                : "border-amber-200 bg-amber-50 text-amber-700"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                connected ? "bg-emerald-500" : "bg-amber-500"
              }`}
            />
            {connected ? "API Live" : "Cache Mode"}
          </span>

          <div className="text-right rounded-xl border border-slate-200/80 bg-white/80 px-3 py-1">
            <p className="text-[9px] font-bold uppercase tracking-[0.08em] text-slate-400 leading-tight">
              Synced
            </p>
            <p className="text-xs font-bold text-slate-700 tabular-nums leading-tight">
              {formatted}
            </p>
          </div>
        </div>
      </div>
    </header>
  );
}
