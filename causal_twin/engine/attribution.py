"""Root-cause causal attribution vs. correlation ranking at failure/anomaly steps."""

from __future__ import annotations

from typing import Dict, List, Optional
import networkx as nx
import numpy as np

from causal_twin.schemas import CausalGraphResult, DatasetBundle, RootCauseItem, RootCauseResult
from .scm import StructuralCausalModel
from .simulator import _default_anchor_step


def analyze_root_causes(
    bundle: DatasetBundle,
    graph: CausalGraphResult,
    scm: StructuralCausalModel,
    anchor_step: Optional[int] = None,
) -> RootCauseResult:
    """Rank variables by counterfactual causal contribution vs. observational correlation."""
    anchor = _default_anchor_step(bundle) if anchor_step is None else anchor_step
    target = bundle.target_variable
    target_val = float(bundle.records[anchor][target])

    # Baseline normal operating reference: first 40% of series (pre-incident regime)
    n_ref = max(12, int(len(bundle.records) * 0.40))
    ref_means = {
        v.name: float(np.mean([r[v.name] for r in bundle.records[:n_ref]]))
        for v in bundle.variables
    }
    ref_stds = {
        v.name: max(0.15 if v.is_event else 1e-3, float(np.std([r[v.name] for r in bundle.records])))
        for v in bundle.variables
    }

    G = nx.DiGraph()
    G.add_nodes_from(graph.nodes)
    for e in graph.edges:
        if G.has_edge(e.source, e.target):
            if abs(e.weight) > abs(G[e.source][e.target]["weight"]):
                G[e.source][e.target]["weight"] = e.weight
        else:
            G.add_edge(e.source, e.target, weight=e.weight)

    ancestors = nx.ancestors(G, target) if target in G else set()
    items_raw: List[Dict] = []
    for v in bundle.variables:
        if v.name == target:
            continue
        curr_val = float(bundle.records[anchor][v.name])
        z_shift = (curr_val - ref_means[v.name]) / ref_stds[v.name]
        corr = float(graph.correlation_matrix.get(v.name, {}).get(target, 0.0))

        # Total standardized causal path effect from v -> target
        total_eff = 0.0
        best_path: List[str] = []
        if v.name in ancestors:
            best_abs = -1.0
            for path in nx.all_simple_paths(G, v.name, target, cutoff=5):
                pe = 1.0
                for a, b in zip(path[:-1], path[1:]):
                    pe *= G[a][b]["weight"]
                total_eff += pe
                if abs(pe) > best_abs:
                    best_abs = abs(pe)
                    best_path = path

        # Causal contribution = |deviation * total causal effect|
        causal_contrib = abs(z_shift * total_eff)
        is_spurious = (v.name not in ancestors) and (abs(corr) >= 0.35)
        items_raw.append(
            {
                "variable": v.name,
                "causal_contribution": round(causal_contrib, 4),
                "correlation_score": round(abs(corr), 4),
                "signed_corr": corr,
                "is_spurious_symptom": is_spurious,
                "shortest_path": best_path,
                "z_shift": z_shift,
                "total_eff": total_eff,
            }
        )

    causal_sorted = sorted(items_raw, key=lambda d: d["causal_contribution"], reverse=True)
    corr_sorted = sorted(items_raw, key=lambda d: d["correlation_score"], reverse=True)
    causal_rank_map = {d["variable"]: idx + 1 for idx, d in enumerate(causal_sorted)}
    corr_rank_map = {d["variable"]: idx + 1 for idx, d in enumerate(corr_sorted)}

    root_causes: List[RootCauseItem] = []
    for d in causal_sorted:
        name = d["variable"]
        if d["is_spurious_symptom"]:
            expl = (
                f"Spurious/downstream correlate (|r|={d['correlation_score']:.2f}, corr rank #{corr_rank_map[name]}), "
                f"but zero causal path to '{target}'."
            )
        elif d["shortest_path"]:
            expl = (
                f"Active causal driver via {' -> '.join(d['shortest_path'])} "
                f"(shift {d['z_shift']:+.2f} std, net effect {d['total_eff']:+.2f})."
            )
        else:
            expl = f"Weak/no active causal influence on '{target}' at step {anchor}."

        root_causes.append(
            RootCauseItem(
                variable=name,
                causal_contribution=d["causal_contribution"],
                correlation_score=d["correlation_score"],
                rank_causal=causal_rank_map[name],
                rank_correlation=corr_rank_map[name],
                is_spurious_symptom=d["is_spurious_symptom"],
                shortest_path=d["shortest_path"],
                explanation=expl,
            )
        )

    top_causal = root_causes[0].variable if root_causes else target
    spurious_list = [r.variable for r in root_causes if r.is_spurious_symptom]
    spurious_note = (
        f" Correlation baselines falsely flag {', '.join(spurious_list)} as top drivers."
        if spurious_list
        else ""
    )
    summary = f"At step {anchor} ('{target}'={target_val:.2f}), top causal root cause is '{top_causal}'.{spurious_note}"

    return RootCauseResult(
        scenario_id=bundle.scenario_id,
        anchor_step=anchor,
        target_variable=target,
        target_value=round(target_val, 3),
        root_causes=root_causes,
        summary=summary,
    )
