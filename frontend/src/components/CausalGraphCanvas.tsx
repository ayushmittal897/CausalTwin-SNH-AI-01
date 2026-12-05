import React, { useMemo, useState } from "react";
import { AlertTriangle, GitBranch, Grid3X3, Scissors, Sparkles } from "lucide-react";
import type { CausalEdge, CausalGraphResult, DatasetBundle, InterventionSpec } from "../types";

interface Props {
  bundle: DatasetBundle;
  graph: CausalGraphResult;
  interventions: InterventionSpec[];
  selectedNode: string | null;
  onSelectNode: (node: string) => void;
}

export const CausalGraphCanvas: React.FC<Props> = ({
  bundle,
  graph,
  interventions,
  selectedNode,
  onSelectNode,
}) => {
  const [viewMode, setViewMode] = useState<"causal" | "correlation">("causal");
  const [hoveredEdge, setHoveredEdge] = useState<CausalEdge | null>(null);

  const intervenedSet = useMemo(
    () => new Set(interventions.map((iv) => iv.variable)),
    [interventions]
  );

  const varMap = useMemo(
    () => Object.fromEntries(bundle.variables.map((v) => [v.name, v])),
    [bundle.variables]
  );

  // Layered DAG layout by longest path depth from roots -> target on right
  const layout = useMemo(() => {
    const nodes = graph.nodes;
    const adj: Record<string, string[]> = Object.fromEntries(nodes.map((n) => [n, []]));
    const inDeg: Record<string, number> = Object.fromEntries(nodes.map((n) => [n, 0]));
    for (const e of graph.edges) {
      if (e.source !== e.target && !adj[e.source].includes(e.target)) {
        adj[e.source].push(e.target);
        inDeg[e.target] += 1;
      }
    }
    const depth: Record<string, number> = Object.fromEntries(nodes.map((n) => [n, 0]));
    // Relax topological-like depth up to |V| times safely (handles lag cycles)
    for (let iter = 0; iter < nodes.length; iter++) {
      for (const e of graph.edges) {
        if (e.source !== e.target && e.lag === 0) {
          depth[e.target] = Math.max(depth[e.target], depth[e.source] + 1);
        }
      }
    }
    // Pin target variable to rightmost layer for crisp left-to-right causal reading
    const maxDepth = Math.max(1, ...Object.values(depth));
    depth[bundle.target_variable] = maxDepth;

    const layers: Record<number, string[]> = {};
    for (const n of nodes) {
      const d = depth[n] ?? 0;
      if (!layers[d]) layers[d] = [];
      layers[d].push(n);
    }

    const width = 760;
    const height = 430;
    const layerKeys = Object.keys(layers)
      .map(Number)
      .sort((a, b) => a - b);
    const numLayers = Math.max(1, layerKeys.length);

    const coords: Record<string, { x: number; y: number }> = {};
    layerKeys.forEach((lk, colIdx) => {
      const colNodes = layers[lk];
      const baseX = numLayers === 1 ? width / 2 : 95 + (colIdx * (width - 190)) / (numLayers - 1);
      if (colNodes.length > 4) {
        // Split crowded layers into 2 staggered sub-columns so pills never collide
        const half = Math.ceil(colNodes.length / 2);
        colNodes.forEach((n, idx) => {
          const subCol = idx < half ? 0 : 1;
          const subIdx = idx < half ? idx : idx - half;
          const subLen = idx < half ? half : colNodes.length - half;
          const x = baseX + (subCol === 0 ? -42 : 76);
          const y = ((subIdx + 1) * height) / (subLen + 1);
          coords[n] = { x, y };
        });
      } else {
        colNodes.forEach((n, rowIdx) => {
          const y = ((rowIdx + 1) * height) / (colNodes.length + 1);
          coords[n] = { x: baseX, y };
        });
      }
    });

    return { coords, width, height };
  }, [graph, bundle.target_variable]);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <GitBranch className="h-4 w-4 text-cyan-400" />
            Discovered Temporal Causal Graph vs. Observational Correlation
          </h2>
          <p className="text-xs text-slate-400">
            {viewMode === "causal"
              ? `${graph.edges.length} validated causal ${graph.edges.length === 1 ? "edge" : "edges"} (${graph.discovery_runtime_ms.toFixed(0)} ms) • Click any node to inspect or intervene`
              : "Pearson correlation matrix (contains confounded/spurious associations that fail under intervention)"}
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
          <button
            onClick={() => setViewMode("causal")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
              viewMode === "causal"
                ? "bg-cyan-500/20 text-cyan-300 shadow-sm"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            Causal DAG
          </button>
          <button
            onClick={() => setViewMode("correlation")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
              viewMode === "correlation"
                ? "bg-amber-500/20 text-amber-300 shadow-sm"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Grid3X3 className="h-3.5 w-3.5" />
            Correlation Matrix
          </button>
        </div>
      </div>

      {viewMode === "causal" ? (
        <div className="relative overflow-hidden rounded-lg border border-slate-800/80 bg-slate-950/90">
          <svg
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            className="h-[360px] w-full select-none"
          >
            <defs>
              <marker id="arrow-pos" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#22d3ee" />
              </marker>
              <marker id="arrow-neg" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#f472b6" />
              </marker>
              <marker id="arrow-severed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
              </marker>
            </defs>

            {/* Edges */}
            {graph.edges.map((edge, idx) => {
              const p1 = layout.coords[edge.source];
              const p2 = layout.coords[edge.target];
              if (!p1 || !p2) return null;

              const isSevered = intervenedSet.has(edge.target);
              const dx = p2.x - p1.x;
              const dy = p2.y - p1.y;
              const dist = Math.max(1, Math.hypot(dx, dy));
              const rx = 52;
              const ry = 18;
              const sx = p1.x + (dx / dist) * Math.min(rx, Math.abs(dx) * 0.45 + 14);
              const sy = p1.y + (dy / dist) * ry;
              const ex = p2.x - (dx / dist) * (Math.min(rx, Math.abs(dx) * 0.45 + 14) + 5);
              const ey = p2.y - (dy / dist) * (ry + 3);

              // Slight curve for lag>0 or parallel edges
              const curveOffset = edge.lag > 0 ? -24 : 10;
              const mx = (sx + ex) / 2 - (dy / dist) * curveOffset;
              const my = (sy + ey) / 2 + (dx / dist) * curveOffset;

              const stroke = isSevered
                ? "#475569"
                : edge.weight >= 0
                ? "#22d3ee"
                : "#f472b6";
              const marker = isSevered
                ? "url(#arrow-severed)"
                : edge.weight >= 0
                ? "url(#arrow-pos)"
                : "url(#arrow-neg)";

              return (
                <g
                  key={`${edge.source}-${edge.target}-${edge.lag}-${idx}`}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredEdge(edge)}
                  onMouseLeave={() => setHoveredEdge(null)}
                >
                  <path
                    d={`M ${sx} ${sy} Q ${mx} ${my} ${ex} ${ey}`}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={Math.min(4.2, Math.max(1.4, edge.abs_weight * 3.8))}
                    strokeDasharray={isSevered ? "4 4" : edge.lag > 0 ? "6 3" : undefined}
                    opacity={isSevered ? 0.35 : 0.78}
                    markerEnd={marker}
                  />
                  {edge.lag > 0 && (
                    <text
                      x={mx}
                      y={my - 4}
                      textAnchor="middle"
                      className="fill-slate-400 text-[9px] font-mono"
                    >
                      t-{edge.lag}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Nodes */}
            {graph.nodes.map((node) => {
              const pos = layout.coords[node];
              if (!pos) return null;
              const spec = varMap[node];
              const isTarget = node === bundle.target_variable;
              const isIntervened = intervenedSet.has(node);
              const isSelected = selectedNode === node;
              const isActionable = spec?.actionable;

              const fill = isTarget
                ? "#450a0a"
                : isIntervened
                ? "#083344"
                : isActionable
                ? "#0f172a"
                : "#1e293b";
              const stroke = isTarget
                ? "#f43f5e"
                : isIntervened
                ? "#22d3ee"
                : isSelected
                ? "#a855f7"
                : isActionable
                ? "#10b981"
                : "#64748b";

              return (
                <g
                  key={node}
                  transform={`translate(${pos.x}, ${pos.y})`}
                  onClick={() => onSelectNode(node)}
                  className="cursor-pointer"
                >
                  <rect
                    x={-56}
                    y={-19}
                    width={112}
                    height={38}
                    rx={10}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth={isSelected || isIntervened || isTarget ? 2.4 : 1.4}
                  />
                  {isIntervened && (
                    <g transform="translate(50, -17)">
                      <circle r={9} fill="#06b6d4" />
                      <Scissors x={-5} y={-5} width={10} height={10} className="text-slate-950" />
                    </g>
                  )}
                  <text
                    y={-2}
                    textAnchor="middle"
                    className="fill-slate-100 text-[9.5px] font-semibold"
                  >
                    {node.length > 17 ? `${node.slice(0, 16)}…` : node}
                  </text>
                  <text
                    y={11}
                    textAnchor="middle"
                    className="fill-slate-400 text-[8px]"
                  >
                    {isTarget ? "TARGET" : isIntervened ? "do(X)" : isActionable ? "LEVER" : "OBS"}
                  </text>
                </g>
              );
            })}
          </svg>

          {/* Legend & Hover Inspector */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-900/90 px-3 py-2 text-[11px] text-slate-300">
            <div className="flex flex-wrap items-center gap-3">
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-full border border-emerald-400 bg-slate-900" /> Actionable Lever
              </span>
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-full border border-rose-500 bg-rose-950" /> Target SLA
              </span>
              <span className="flex items-center gap-1">
                <span className="h-0.5 w-4 bg-cyan-400" /> +Effect
              </span>
              <span className="flex items-center gap-1">
                <span className="h-0.5 w-4 bg-pink-400" /> -Effect
              </span>
              <span className="flex items-center gap-1">
                <span className="h-0.5 w-4 border-t border-dashed border-slate-500" /> Severed by do(X)
              </span>
            </div>
            <div className="font-mono text-cyan-300">
              {hoveredEdge
                ? `${hoveredEdge.source} -> ${hoveredEdge.target} (lag=${hoveredEdge.lag}, w=${hoveredEdge.weight > 0 ? "+" : ""}${hoveredEdge.weight.toFixed(2)}, conf=${(hoveredEdge.confidence * 100).toFixed(0)}%, r=${hoveredEdge.pearson_corr.toFixed(2)})`
                : "Hover edge to inspect structural weight & bootstrap confidence"}
            </div>
          </div>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3">
          <table className="w-full border-collapse text-[11px]">
            <thead>
              <tr>
                <th className="p-1.5 text-left text-slate-400">Variable</th>
                {graph.nodes.map((col) => (
                  <th key={col} className="p-1.5 text-center font-mono text-slate-300">
                    {col.slice(0, 7)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {graph.nodes.map((row) => (
                <tr key={row} className="border-t border-slate-900">
                  <td className="p-1.5 font-mono font-medium text-slate-200">{row}</td>
                  {graph.nodes.map((col) => {
                    const r = graph.correlation_matrix[row]?.[col] ?? 0;
                    const absR = Math.abs(r);
                    const bg =
                      row === col
                        ? "bg-slate-800/80 text-slate-400"
                        : r > 0.35
                        ? "bg-cyan-500/20 text-cyan-200"
                        : r < -0.35
                        ? "bg-pink-500/20 text-pink-200"
                        : "bg-slate-900/40 text-slate-500";
                    return (
                      <td key={col} className={`p-1.5 text-center font-mono ${bg}`}>
                        {absR > 0.001 ? r.toFixed(2) : "0.00"}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          {graph.spurious_pairs.length > 0 && (
            <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <div>
                <span className="font-semibold">Spurious Correlation Alert:</span>{" "}
                {graph.spurious_pairs[0].explanation}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
