import { Component } from "react";

// Catches WebGL / three.js failures and swaps in the CSS scene.
export class SceneBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? <SceneFallback /> : this.props.children;
  }
}

// Pure-CSS animated solar farm — Suspense fallback, error fallback,
// and reduced-motion stand-in. Zero WebGL required.
export function SceneFallback() {
  const cells = Array.from({ length: 8 });
  return (
    <div className="relative h-full w-full overflow-hidden" aria-hidden="true">
      <div className="absolute inset-0 bg-gradient-to-b from-sky-200 via-amber-100 to-emerald-100" />
      {/* sun + rotating rays */}
      <div className="absolute left-1/2 top-[32%] -translate-x-1/2 -translate-y-1/2">
        <div className="sun-rays h-44 w-44 rounded-full" />
        <div className="absolute inset-0 m-auto h-16 w-16 rounded-full bg-gradient-to-br from-yellow-200 via-amber-400 to-orange-500 shadow-[0_0_55px_rgba(251,191,36,0.85)]" />
      </div>
      {/* drifting clouds */}
      <div className="cloud cloud-a absolute left-[8%] top-[14%] h-7 w-24 rounded-full bg-white/85 blur-[3px]" />
      <div className="cloud cloud-b absolute right-[10%] top-[26%] h-5 w-16 rounded-full bg-white/80 blur-[3px]" />
      {/* panel rows */}
      <div className="absolute bottom-[24%] left-1/2 grid -translate-x-1/2 grid-cols-4 gap-1.5">
        {cells.map((_, i) => (
          <div
            key={i}
            className="h-6 w-10 rounded-[5px] border border-sky-200/70 bg-gradient-to-br from-sky-900 via-sky-700 to-sky-500 shadow-md"
          />
        ))}
      </div>
      {/* ground */}
      <div className="absolute -bottom-10 left-1/2 h-28 w-[130%] -translate-x-1/2 rounded-[50%] bg-gradient-to-b from-emerald-200 to-emerald-300/70" />
    </div>
  );
}
