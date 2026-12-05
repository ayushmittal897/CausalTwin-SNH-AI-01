import React from "react";
import { Sliders, Wand2, RotateCcw, Scissors, CheckCircle2, AlertCircle } from "lucide-react";
import type {
  DatasetBundle,
  InterventionSpec,
  OptimizationResult,
  RecommendedIntervention,
} from "../types";

interface Props {
  bundle: DatasetBundle;
  interventions: InterventionSpec[];
  baselineValues: Record<string, number>;
  optimization: OptimizationResult | null;
  optimizing: boolean;
  onChangeIntervention: (variable: string, value: number | null) => void;
  onResetInterventions: () => void;
  onRunOptimizer: () => void;
  onApplyRecommendation: (rec: RecommendedIntervention) => void;
}

export const InterventionLab: React.FC<Props> = ({
  bundle,
  interventions,
  baselineValues,
  optimization,
  optimizing,
  onChangeIntervention,
  onResetInterventions,
  onRunOptimizer,
  onApplyRecommendation,
}) => {
  const actionableVars = bundle.variables.filter((v) => v.actionable);
  const activeMap = Object.fromEntries(interventions.map((iv) => [iv.variable, iv.value]));

  return (
    <div className="space-y-4">
      {/* Manual What-If Controls */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Sliders className="h-4 w-4 text-cyan-400" />
              What-If Intervention Lab <span className="font-mono text-xs text-cyan-400">do(X = x)</span>
            </h2>
            <p className="text-xs text-slate-400">
              Toggle actionable levers to perform graph surgery and simulate downstream effects
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={onResetInterventions}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-xs text-slate-300 transition hover:bg-slate-700"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
            <button
              onClick={onRunOptimizer}
              disabled={optimizing}
              className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-cyan-500 to-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 shadow transition hover:brightness-110 disabled:opacity-50"
            >
              <Wand2 className="h-3.5 w-3.5" />
              {optimizing ? "Solving..." : "Find Minimal Effective Fix"}
            </button>
          </div>
        </div>

        <div className="grid gap-3 md:grid-cols-2">
          {actionableVars.map((spec) => {
            const isActive = spec.name in activeMap;
            const baseline = baselineValues[spec.name] ?? (spec.min_val + spec.max_val) / 2;
            const val = isActive ? activeMap[spec.name] : baseline;
            const step = spec.is_event ? 1 : Number(((spec.max_val - spec.min_val) / 50).toFixed(3));

            return (
              <div
                key={spec.name}
                className={`rounded-lg border p-3 transition ${
                  isActive
                    ? "border-cyan-500/50 bg-cyan-950/20"
                    : "border-slate-800 bg-slate-950/60"
                }`}
              >
                <div className="mb-1.5 flex items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                      {isActive && <Scissors className="h-3 w-3 text-cyan-400" />}
                      {spec.label}
                      <span className="font-mono text-[10px] text-slate-400">({spec.name})</span>
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Cost weight: {spec.intervention_cost.toFixed(1)} • Base: {baseline.toFixed(2)} {spec.unit}
                    </div>
                  </div>
                  <button
                    onClick={() => onChangeIntervention(spec.name, isActive ? null : baseline)}
                    className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                      isActive
                        ? "bg-cyan-500/20 text-cyan-300"
                        : "bg-slate-800 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {isActive ? "Active do()" : "Enable"}
                  </button>
                </div>

                <div className="mt-2 flex items-center gap-3">
                  <input
                    type="range"
                    min={spec.min_val}
                    max={spec.max_val}
                    step={step}
                    value={val}
                    onChange={(e) => onChangeIntervention(spec.name, Number(e.target.value))}
                    className="h-1.5 w-full cursor-pointer accent-cyan-400"
                  />
                  <span className="w-20 text-right font-mono text-xs font-semibold text-cyan-300">
                    {val.toFixed(spec.is_event ? 0 : 1)} {spec.unit}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Minimal Effective Intervention Recommendations */}
      {optimization && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Minimal Effective Intervention Prescriptions
              </h3>
              <p className="text-xs text-slate-400">
                Ranked by feasibility and minimum cost-weighted L1 effort • Solved in {optimization.runtime_ms.toFixed(0)} ms
              </p>
            </div>
            <span className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-xs text-slate-300">
              Baseline: {optimization.baseline_predicted_target.toFixed(2)} → Target {optimization.target_direction}{" "}
              {optimization.target_threshold}
            </span>
          </div>

          {optimization.recommendations.length === 0 ? (
            <div className="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs text-slate-400">
              No actionable causal ancestors discovered for this target under current graph thresholds.
            </div>
          ) : (
            <div className="space-y-2.5">
              {optimization.recommendations.map((rec) => (
                <div
                  key={`${rec.rank}-${rec.strategy_type}`}
                  className={`flex flex-col justify-between gap-3 rounded-lg border p-3 sm:flex-row sm:items-center ${
                    rec.rank === 1
                      ? "border-emerald-500/40 bg-emerald-950/15"
                      : "border-slate-800 bg-slate-950/60"
                  }`}
                >
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] font-bold text-slate-200">
                        #{rec.rank}
                      </span>
                      <span className="rounded bg-cyan-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase text-cyan-300">
                        {rec.strategy_type === "single_lever" ? "Single-Lever" : "Sparse Multi-Lever"}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 text-[11px] font-medium ${
                          rec.target_satisfied ? "text-emerald-300" : "text-amber-300"
                        }`}
                      >
                        {rec.target_satisfied ? (
                          <CheckCircle2 className="h-3.5 w-3.5" />
                        ) : (
                          <AlertCircle className="h-3.5 w-3.5" />
                        )}
                        Pred: {rec.predicted_target.toFixed(2)} [{rec.lower_bound.toFixed(1)}–{rec.upper_bound.toFixed(1)}]
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        Cost: {rec.total_normalized_cost.toFixed(3)} • Conf: {(rec.confidence_probability * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="text-xs text-slate-200">{rec.explanation}</p>
                    {rec.causal_paths[0] && (
                      <p className="font-mono text-[11px] text-cyan-300/90">
                        Path: {rec.causal_paths[0].explanation}
                      </p>
                    )}
                  </div>

                  <button
                    onClick={() => onApplyRecommendation(rec)}
                    className="shrink-0 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
                  >
                    Apply do(X)
                  </button>
                </div>
              ))}
            </div>
          )}

          {optimization.rejected_spurious_levers.length > 0 && (
            <div className="mt-3 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-200">
              <div className="font-semibold">Rejected Correlated Symptoms (Non-Causal / Non-Actionable):</div>
              <ul className="mt-1 space-y-0.5 text-[11px]">
                {optimization.rejected_spurious_levers.map((rej) => (
                  <li key={rej.variable}>
                    • <span className="font-mono font-semibold">{rej.variable}</span> (corr={rej.correlation_with_target.toFixed(2)}):{" "}
                    {rej.reason}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
