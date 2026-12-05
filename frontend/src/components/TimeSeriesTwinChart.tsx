import React, { useMemo } from "react";
import { Activity, CheckCircle2, AlertOctagon } from "lucide-react";
import type { DatasetBundle, SimulationResult } from "../types";

interface Props {
  bundle: DatasetBundle;
  simulation: SimulationResult | null;
  loading: boolean;
}

export const TimeSeriesTwinChart: React.FC<Props> = ({ bundle, simulation, loading }) => {
  const chart = useMemo(() => {
    if (!simulation || simulation.trajectory.length === 0) return null;
    const pts = simulation.trajectory;
    const target = simulation.target_variable;

    const allVals: number[] = [simulation.target_threshold];
    for (const p of pts) {
      allVals.push(
        p.observed_baseline[target] ?? 0,
        p.counterfactual[target] ?? 0,
        p.lower_bound[target] ?? 0,
        p.upper_bound[target] ?? 0
      );
    }
    const rawMin = Math.min(...allVals);
    const rawMax = Math.max(...allVals);
    const pad = Math.max(0.05, (rawMax - rawMin) * 0.12);
    const yMin = rawMin - pad;
    const yMax = rawMax + pad;

    const width = 760;
    const height = 270;
    const pl = 54;
    const pr = 20;
    const pt = 20;
    const pb = 34;
    const iw = width - pl - pr;
    const ih = height - pt - pb;

    const xAt = (i: number) => pl + (i / Math.max(1, pts.length - 1)) * iw;
    const yAt = (v: number) => pt + ih - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ih;

    const baseLine = pts
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xAt(i).toFixed(1)} ${yAt(p.observed_baseline[target]).toFixed(1)}`)
      .join(" ");
    const cfLine = pts
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xAt(i).toFixed(1)} ${yAt(p.counterfactual[target]).toFixed(1)}`)
      .join(" ");

    const upperPts = pts.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.upper_bound[target]).toFixed(1)}`);
    const lowerPts = [...pts]
      .reverse()
      .map((p, i) => `${xAt(pts.length - 1 - i).toFixed(1)},${yAt(p.lower_bound[target]).toFixed(1)}`);
    const bandPolygon = [...upperPts, ...lowerPts].join(" ");

    const threshY = yAt(simulation.target_threshold);

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => {
      const val = yMin + f * (yMax - yMin);
      return { val, y: yAt(val) };
    });

    return {
      width,
      height,
      pl,
      pr,
      pt,
      pb,
      pts,
      xAt,
      yAt,
      baseLine,
      cfLine,
      bandPolygon,
      threshY,
      yTicks,
      target,
    };
  }, [simulation]);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Activity className="h-4 w-4 text-emerald-400" />
            Counterfactual Trajectory Simulator (do-Calculus Rollout)
          </h2>
          <p className="text-xs text-slate-400">
            Observed baseline vs. intervened counterfactual with 80% conformal uncertainty band
          </p>
        </div>

        {simulation && (
          <div className="flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                simulation.target_satisfied
                  ? "border border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : "border border-rose-500/40 bg-rose-500/15 text-rose-300"
              }`}
            >
              {simulation.target_satisfied ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : (
                <AlertOctagon className="h-3.5 w-3.5" />
              )}
              {simulation.target_satisfied ? "SLA / Safety Satisfied" : "Threshold Breached"}
            </span>
          </div>
        )}
      </div>

      {loading && !simulation ? (
        <div className="flex h-[270px] items-center justify-center rounded-lg border border-slate-800 bg-slate-950 text-xs text-slate-400">
          Running structural counterfactual rollout...
        </div>
      ) : chart && simulation ? (
        <>
          <div className="overflow-hidden rounded-lg border border-slate-800/80 bg-slate-950/90 p-2">
            <svg viewBox={`0 0 ${chart.width} ${chart.height}`} className="h-[260px] w-full">
              {/* Grid lines */}
              {chart.yTicks.map((tk, i) => (
                <g key={i}>
                  <line
                    x1={chart.pl}
                    x2={chart.width - chart.pr}
                    y1={tk.y}
                    y2={tk.y}
                    stroke="#1e293b"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={chart.pl - 8}
                    y={tk.y + 3}
                    textAnchor="end"
                    className="fill-slate-400 font-mono text-[10px]"
                  >
                    {tk.val >= 100 ? tk.val.toFixed(0) : tk.val.toFixed(2)}
                  </text>
                </g>
              ))}

              {/* Target threshold line */}
              <line
                x1={chart.pl}
                x2={chart.width - chart.pr}
                y1={chart.threshY}
                y2={chart.threshY}
                stroke="#f59e0b"
                strokeWidth={1.5}
                strokeDasharray="6 4"
              />
              <rect
                x={chart.pl + 6}
                y={Math.max(4, chart.threshY - 19)}
                width={126}
                height={16}
                rx={4}
                fill="rgba(15, 23, 42, 0.88)"
                stroke="rgba(245, 158, 11, 0.45)"
              />
              <text
                x={chart.pl + 12}
                y={Math.max(15, chart.threshY - 8)}
                textAnchor="start"
                className="fill-amber-300 font-mono text-[10px] font-semibold"
              >
                Target {bundle.target_direction} {simulation.target_threshold}
              </text>

              {/* 80% Uncertainty Band */}
              <polygon points={chart.bandPolygon} fill="rgba(34, 211, 238, 0.16)" />

              {/* Observed Baseline */}
              <path d={chart.baseLine} fill="none" stroke="#fb7185" strokeWidth={2} strokeDasharray="5 3" />

              {/* Counterfactual */}
              <path d={chart.cfLine} fill="none" stroke="#22d3ee" strokeWidth={2.8} />

              {/* X-axis step labels */}
              {chart.pts
                .filter((_, idx) => idx % 3 === 0 || idx === chart.pts.length - 1)
                .map((p) => {
                  const origIdx = chart.pts.indexOf(p);
                  return (
                    <text
                      key={p.step}
                      x={chart.xAt(origIdx)}
                      y={chart.height - 10}
                      textAnchor="middle"
                      className="fill-slate-400 font-mono text-[10px]"
                    >
                      t={p.step}
                    </text>
                  );
                })}
            </svg>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-4 text-slate-300">
              <span className="flex items-center gap-1.5">
                <span className="h-0.5 w-4 border-t-2 border-dashed border-rose-400" /> Observed Baseline (
                <strong className="font-mono text-rose-300">{simulation.baseline_terminal_target.toFixed(2)}</strong>)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-0.5 w-4 bg-cyan-400" /> Counterfactual do(X) (
                <strong className="font-mono text-cyan-300">{simulation.counterfactual_terminal_target.toFixed(2)}</strong>)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2.5 w-4 rounded-sm bg-cyan-400/25" /> 80% Conformal CI
              </span>
            </div>
            <span className="font-mono text-slate-400">
              Delta: <strong className={simulation.delta_target <= 0 ? "text-emerald-300" : "text-amber-300"}>
                {simulation.delta_target >= 0 ? "+" : ""}{simulation.delta_target.toFixed(2)}
              </strong>{" "}
              • {simulation.runtime_ms.toFixed(1)} ms
            </span>
          </div>

          <p className="mt-2.5 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-xs leading-relaxed text-slate-300">
            {simulation.narrative_summary}
          </p>
        </>
      ) : (
        <div className="flex h-[240px] items-center justify-center rounded-lg border border-slate-800 bg-slate-950 text-xs text-slate-400">
          Select an intervention or run the Minimal Intervention Solver to visualize counterfactual trajectories.
        </div>
      )}
    </div>
  );
};
