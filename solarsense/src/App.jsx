import { useCallback, useEffect, useState } from "react";
import { MobileTabs, Sidebar, TopHeader } from "./components/Header";
import SmartOverview from "./components/SmartOverview";
import CommandPalette from "./components/CommandPalette";
import CarbonView from "./views/CarbonView";
import ComparisonView from "./views/ComparisonView";
import ForecastView from "./views/ForecastView";
import SeasonalView from "./views/SeasonalView";
import { fetchForecast, fetchSeasonal, fetchStatus } from "./api/client";
import { downloadCSV } from "./utils/download";
import bgImage from "./assets/bg-image.jpg";

const TITLES = {
  forecast: {
    overline: "Live Telemetry & Forecast",
    title: "Generation Forecast",
    desc: "Hourly observed generation compared against baseline and fine-tuned transfer predictions.",
  },
  comparison: {
    overline: "Model Lab",
    title: "Model Performance",
    desc: "Held-out evaluation metrics comparing the local-only baseline and SolarSense transfer model.",
  },
  seasonal: {
    overline: "Annual Profile",
    title: "Seasonal Trend",
    desc: "Monthly cumulative solar generation and peak yield distribution across the year.",
  },
  carbon: {
    overline: "Sustainability Ledger",
    title: "Carbon Impact",
    desc: "Estimated CO₂ emissions avoided, coal equivalence, and interactive indicative valuation.",
  },
};

export default function App() {
  const [active, setActive] = useState("forecast");
  const [apiStatus, setApiStatus] = useState(null);
  const [paletteOpen, setPaletteOpen] = useState(false);

  useEffect(() => {
    fetchStatus().then(setApiStatus).catch(() => {});
  }, []);

  // Ctrl/⌘+K toggles the command palette.
  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const exportCSV = useCallback(async (kind) => {
    if (kind === "seasonal") {
      const rows = await fetchSeasonal();
      downloadCSV(
        "solarsense-seasonal.csv",
        ["month", "total_generation_kwh"],
        rows.map((r) => [r.month, r.total_generation_kwh])
      );
    } else {
      const rows = await fetchForecast();
      downloadCSV(
        "solarsense-forecast.csv",
        ["timestamp", "actual_kwh", "baseline_pred_kwh", "finetuned_pred_kwh"],
        rows.map((r) => [r.timestamp, r.actual, r.baseline_pred, r.finetuned_pred])
      );
    }
  }, []);

  const meta = TITLES[active];

  return (
    <div className="min-h-screen text-slate-900 relative flex flex-col">
      <div
        className="aurora"
        style={{ backgroundImage: `url(${bgImage})` }}
        aria-hidden="true"
      />

      <TopHeader
        lastUpdated={apiStatus?.last_updated}
        apiStatus={apiStatus}
        onOpenPalette={() => setPaletteOpen(true)}
      />

      <div className="mx-auto w-full max-w-[1400px] flex-1 flex gap-6 lg:gap-7 px-4 sm:px-6 lg:px-8 py-6 items-start">
        <Sidebar active={active} onSelect={setActive} apiStatus={apiStatus} />

        <main className="flex-1 min-w-0 space-y-7">
          <SmartOverview onSelect={setActive} />

          <MobileTabs active={active} onSelect={setActive} />

          {/* Active module */}
          <div className="fade-up" key={active}>
            <div className="mb-5 flex flex-wrap items-end justify-between gap-3 rounded-2xl border border-white/80 bg-white/70 px-5 py-4 backdrop-blur-md shadow-xs">
              <div>
                <p className="text-[11px] font-bold uppercase tracking-[0.12em] text-emerald-700">
                  {meta.overline}
                </p>
                <h2 className="mt-1 font-display text-xl sm:text-2xl font-extrabold tracking-tight text-slate-900">
                  {meta.title}
                </h2>
                <p className="text-xs sm:text-[13px] text-slate-600 mt-1">{meta.desc}</p>
              </div>
            </div>

            {active === "forecast" && <ForecastView />}
            {active === "comparison" && <ComparisonView />}
            {active === "seasonal" && <SeasonalView />}
            {active === "carbon" && <CarbonView />}
          </div>

          <footer className="mt-10 rounded-2xl border border-white/75 bg-white/65 px-5 py-3.5 backdrop-blur-md flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <p>
              <span className="font-bold text-slate-800">SolarSense Operations</span> · Transfer
              Learning Solar Forecasting
            </p>
            <p className="font-mono text-[11px] text-slate-700">
              {apiStatus?.connected ? "Connected to FastAPI (:8000)" : "Offline cache fallback"}
            </p>
          </footer>
        </main>
      </div>

      {paletteOpen && (
        <CommandPalette
          onClose={() => setPaletteOpen(false)}
          onSelect={setActive}
          onExport={exportCSV}
        />
      )}
    </div>
  );
}
