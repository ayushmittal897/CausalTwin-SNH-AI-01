import React from "react";
import { ShieldAlert, ArrowRight, AlertTriangle } from "lucide-react";
import type { CausalGraphResult, RootCauseResult } from "../types";

interface Props {
  graph: CausalGraphResult;
  rootCauses: RootCauseResult | null;
}

export const CorrelationTrapPanel: React.FC<Props> = ({ graph, rootCauses }) => {
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      {/* Root Cause Attribution Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
        <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          <ShieldAlert className="h-4 w-4 text-rose-400" />
          Causal Root-Cause Attribution vs. Correlation Rank
        </h3>
        <p className="mt-0.5 text-xs text-slate-400">
          {rootCauses?.summary ?? "Computing causal contribution across discovered DAG pathways..."}
        </p>

        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                <th className="py-2 pr-2">Variable</th>
                <th className="py-2 px-2">Causal Rank</th>
                <th className="py-2 px-2">Corr Rank</th>
                <th className="py-2 pl-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {(rootCauses?.root_causes ?? []).map((item) => (
                <tr key={item.variable} className="hover:bg-slate-800/30">
                  <td className="py-2 pr-2">
                    <div className="font-mono font-semibold text-slate-200">{item.variable}</div>
                    <div className="text-[11px] text-slate-400">{item.explanation}</div>
                  </td>
                  <td className="py-2 px-2 font-mono text-cyan-300">
                    #{item.rank_causal} ({item.causal_contribution.toFixed(2)})
                  </td>
                  <td className="py-2 px-2 font-mono text-slate-300">
                    #{item.rank_correlation} (|r|={item.correlation_score.toFixed(2)})
                  </td>
                  <td className="py-2 pl-2">
                    {item.is_spurious_symptom ? (
                      <span className="inline-block rounded bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-300">
                        SPURIOUS TRAP
                      </span>
                    ) : item.shortest_path.length > 0 ? (
                      <span className="inline-block rounded bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                        CAUSAL DRIVER
                      </span>
                    ) : (
                      <span className="inline-block rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-400">
                        INACTIVE
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Spurious Pairs & SCM Model Quality */}
      <div className="space-y-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <AlertTriangle className="h-4 w-4 text-amber-400" />
            Detected Confounded / Spurious Associations ({graph.spurious_pairs.length})
          </h3>
          {graph.spurious_pairs.length === 0 ? (
            <p className="mt-2 text-xs text-slate-400">
              No high-correlation spurious pairs detected without a directed causal path.
            </p>
          ) : (
            <div className="mt-2.5 space-y-2">
              {graph.spurious_pairs.slice(0, 4).map((sp, i) => (
                <div key={i} className="rounded-lg border border-amber-500/25 bg-amber-950/15 p-2.5 text-xs">
                  <div className="flex items-center gap-1.5 font-mono font-semibold text-amber-300">
                    <span>{sp.var_a}</span>
                    <ArrowRight className="h-3 w-3" />
                    <span>{sp.var_b}</span>
                    <span className="ml-auto rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px]">
                      r = {sp.pearson_corr.toFixed(2)} | causal = 0.00
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-300">{sp.explanation}</p>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
          <h3 className="text-sm font-semibold text-slate-100">
            Structural Causal Equation Validation (Held-out 25% Split)
          </h3>
          <div className="mt-2.5 grid grid-cols-2 gap-2 sm:grid-cols-3">
            {Object.entries(graph.model_selection_summary).map(([node, m]) => (
              <div key={node} className="rounded-lg border border-slate-800 bg-slate-950/70 p-2 text-[11px]">
                <div className="truncate font-mono font-semibold text-slate-200">{node}</div>
                <div className="text-cyan-400">{m.model_type}</div>
                <div className="font-mono text-slate-400">
                  R²={m.val_r2.toFixed(2)} • MAE={m.val_mae.toFixed(2)}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
