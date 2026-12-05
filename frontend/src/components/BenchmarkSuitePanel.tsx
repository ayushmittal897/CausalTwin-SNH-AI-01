import React from "react";
import { BarChart3, Terminal, RefreshCw, CheckCircle2, Cpu } from "lucide-react";
import type { LogEntry } from "../types";

interface Props {
  benchmarks: Record<string, any> | null;
  loading: boolean;
  logs: LogEntry[];
  onRefreshBenchmarks: () => void;
}

export const BenchmarkSuitePanel: React.FC<Props> = ({
  benchmarks,
  loading,
  logs,
  onRefreshBenchmarks,
}) => {
  const scenarios: any[] = benchmarks?.scenarios ?? [];

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <BarChart3 className="h-4 w-4 text-cyan-400" />
              Reproducible Benchmark, Ablation & Baseline Evaluation
            </h2>
            <p className="text-xs text-slate-400">
              Live measured comparison across CausalTwin, Ablations, Granger-Only, Correlation-Only, and Observational ML
            </p>
          </div>
          <button
            onClick={onRefreshBenchmarks}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            {loading ? "Running Benchmarks..." : "Re-run Suite"}
          </button>
        </div>

        {loading && scenarios.length === 0 ? (
          <div className="rounded-lg border border-slate-800 bg-slate-950 p-6 text-center text-xs text-slate-400">
            Running causal discovery, ablation, and ground-truth intervention benchmarks...
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {scenarios.map((sc) => (
              <div key={sc.scenario_id} className="rounded-lg border border-slate-800 bg-slate-950/75 p-3.5">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-bold text-slate-100">{sc.name}</div>
                    <div className="font-mono text-[10px] text-slate-400">
                      {sc.n_steps} steps • {sc.n_variables} vars • {sc.discovered_edge_count}{" "}
                      {sc.discovered_edge_count === 1 ? "edge" : "edges"} • {sc.end_to_end_ms.toFixed(0)} ms e2e
                    </div>
                  </div>
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                    {sc.origin}
                  </span>
                </div>

                {sc.graph_recovery && (
                  <div className="mt-2 overflow-x-auto">
                    <table className="w-full text-left text-[11px]">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="py-1 pr-2">Method</th>
                          <th className="py-1 px-1.5 text-right">F1</th>
                          <th className="py-1 px-1.5 text-right">Prec</th>
                          <th className="py-1 px-1.5 text-right">Rec</th>
                          <th className="py-1 pl-1.5 text-right">SHD ↓</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-900">
                        {Object.entries(sc.graph_recovery).map(([method, m]: [string, any]) => {
                          const isCt = method.startsWith("CausalTwin");
                          return (
                            <tr key={method} className={isCt ? "bg-cyan-500/10 font-semibold text-cyan-200" : "text-slate-300"}>
                              <td className="py-1 pr-2">{method}</td>
                              <td className="py-1 px-1.5 text-right font-mono">{m.f1.toFixed(3)}</td>
                              <td className="py-1 px-1.5 text-right font-mono">{m.precision.toFixed(3)}</td>
                              <td className="py-1 px-1.5 text-right font-mono">{m.recall.toFixed(3)}</td>
                              <td className="py-1 pl-1.5 text-right font-mono">{m.shd}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}

                {sc.interventional_validation && (
                  <div className="mt-2.5 grid grid-cols-3 gap-2 rounded-md border border-slate-800 bg-slate-900/70 p-2 text-[11px]">
                    <div>
                      <div className="text-slate-400">CausalTwin Int. MAE</div>
                      <div className="font-mono font-bold text-emerald-300">
                        {sc.interventional_validation.causaltwin_intervention_mae}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Obs. ML Baseline MAE</div>
                      <div className="font-mono font-bold text-rose-300">
                        {sc.interventional_validation.observational_ml_baseline_mae}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">80% CI Coverage</div>
                      <div className="font-mono font-bold text-cyan-300">
                        {(sc.interventional_validation.empirical_80pct_coverage * 100).toFixed(0)}%
                      </div>
                    </div>
                  </div>
                )}

                {sc.real_dataset_validation && (
                  <div className="mt-2.5 grid grid-cols-3 gap-2 rounded-md border border-slate-800 bg-slate-900/70 p-2 text-[11px]">
                    <div>
                      <div className="text-slate-400">SCM Model</div>
                      <div className="font-mono font-semibold text-cyan-300">
                        {sc.real_dataset_validation.target_model_type}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Val R² / MAE</div>
                      <div className="font-mono font-semibold text-slate-200">
                        {sc.real_dataset_validation.target_val_r2} / {sc.real_dataset_validation.target_val_mae}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Target Shift</div>
                      <div className="font-mono font-semibold text-emerald-300">
                        {sc.real_dataset_validation.baseline_terminal_target} →{" "}
                        {sc.real_dataset_validation.recommended_terminal_target ?? "—"}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Architecture Summary + Live Execution Logs */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Cpu className="h-4 w-4 text-purple-400" />
            5-Stage CausalTwin Architecture Pipeline
          </h3>
          <ol className="mt-3 space-y-2 text-xs text-slate-300">
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <span><strong>1. Ingestion & Event Alignment:</strong> Synchronizes continuous streams + discrete events into lagged windows.</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <span><strong>2. Hybrid Causal Discovery:</strong> VAR residualization + DirectLiNGAM entropy asymmetry + Lasso/OLS pruning + block bootstrap confidence.</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <span><strong>3. Structural Causal Twin:</strong> Per-node Ridge vs. HistGradientBoosting model selection + residual abduction.</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <span><strong>4. Conformal do-Calculus Simulator:</strong> Graph surgery severing incoming edges + Monte Carlo uncertainty bands.</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <span><strong>5. Minimal Intervention Solver:</strong> Cost-weighted L1 constrained optimizer over actionable causal ancestors.</span>
            </li>
          </ol>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Terminal className="h-4 w-4 text-emerald-400" />
            Backend Execution Logs
          </h3>
          <div className="mt-2.5 max-h-48 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-[11px]">
            {logs.length === 0 ? (
              <div className="text-slate-500">No execution events yet.</div>
            ) : (
              logs.map((entry, idx) => (
                <div key={idx} className="border-b border-slate-900/80 py-1 last:border-0">
                  <span className="text-slate-500">{entry.timestamp}</span>{" "}
                  <span className="text-cyan-400">[{entry.scenario_id}]</span>{" "}
                  <span className="text-slate-200">{entry.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
