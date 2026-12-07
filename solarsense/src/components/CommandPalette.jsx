import { useEffect, useMemo, useRef, useState } from "react";
import {
  CalendarIcon,
  DownloadIcon,
  LeafIcon,
  ScaleIcon,
  SearchIcon,
  TrendingUpIcon,
} from "./Icons";

export default function CommandPalette({ onClose, onSelect, onExport }) {
  const [q, setQ] = useState("");
  const [hi, setHi] = useState(0);
  const inputRef = useRef(null);

  const actions = useMemo(
    () => [
      {
        id: "forecast",
        Icon: TrendingUpIcon,
        label: "Go to Forecast",
        hint: "Hourly predictions & alerts",
        run: () => onSelect("forecast"),
      },
      {
        id: "comparison",
        Icon: ScaleIcon,
        label: "Go to Model Lab",
        hint: "Transfer-learning metrics",
        run: () => onSelect("comparison"),
      },
      {
        id: "seasonal",
        Icon: CalendarIcon,
        label: "Go to Seasonal Trend",
        hint: "Monthly generation profile",
        run: () => onSelect("seasonal"),
      },
      {
        id: "carbon",
        Icon: LeafIcon,
        label: "Go to Carbon Impact",
        hint: "CO₂ offset & valuation",
        run: () => onSelect("carbon"),
      },
      {
        id: "csv-f",
        Icon: DownloadIcon,
        label: "Download Forecast CSV",
        hint: "Export hourly series",
        run: () => onExport("forecast"),
      },
      {
        id: "csv-s",
        Icon: DownloadIcon,
        label: "Download Seasonal CSV",
        hint: "Export monthly totals",
        run: () => onExport("seasonal"),
      },
    ],
    [onSelect, onExport]
  );

  const filtered = actions.filter((a) =>
    (a.label + " " + a.hint).toLowerCase().includes(q.toLowerCase())
  );

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  useEffect(() => {
    setHi(0);
  }, [q]);

  const choose = (a) => {
    a.run();
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/35 backdrop-blur-sm p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
    >
      <div
        className="glass-card mx-auto mt-20 sm:mt-28 max-w-lg overflow-hidden !rounded-2xl fade-up"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 border-b border-slate-200/70 px-4 py-3.5">
          <SearchIcon className="h-4 w-4 text-slate-400 shrink-0" />
          <input
            ref={inputRef}
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setHi((h) => Math.min(h + 1, Math.max(0, filtered.length - 1)));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setHi((h) => Math.max(h - 1, 0));
              } else if (e.key === "Enter" && filtered[hi]) {
                choose(filtered[hi]);
              } else if (e.key === "Escape") {
                onClose();
              }
            }}
            placeholder="Search views or export datasets…"
            className="w-full bg-transparent text-sm font-medium text-slate-800 placeholder:text-slate-400 focus:outline-none"
          />
          <kbd className="rounded-md border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-bold text-slate-500">
            ESC
          </kbd>
        </div>

        <div className="max-h-72 overflow-y-auto p-2">
          {filtered.length === 0 && (
            <p className="px-4 py-6 text-center text-xs font-medium text-slate-400">
              No matching commands
            </p>
          )}
          {filtered.map((a, i) => {
            const ActionIcon = a.Icon;
            return (
              <button
                key={a.id}
                onMouseEnter={() => setHi(i)}
                onClick={() => choose(a)}
                className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-left transition ${
                  i === hi
                    ? "bg-emerald-500/12 text-emerald-900"
                    : "text-slate-600 hover:bg-slate-100/70"
                }`}
              >
                <span
                  className={`flex h-7 w-7 items-center justify-center rounded-lg ${
                    i === hi ? "bg-emerald-600 text-white" : "bg-slate-100 text-slate-500"
                  }`}
                >
                  <ActionIcon className="h-3.5 w-3.5" />
                </span>
                <span className="text-xs font-bold">{a.label}</span>
                <span className="ml-auto text-[11px] font-medium text-slate-400">{a.hint}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-4 border-t border-slate-200/70 bg-slate-50/70 px-4 py-2 text-[11px] text-slate-400">
          <span>↑↓ Navigate</span>
          <span>↵ Select</span>
          <span className="ml-auto font-mono">Ctrl/⌘ + K</span>
        </div>
      </div>
    </div>
  );
}
