"""Constrained Minimal Effective Intervention Solver.

Finds the smallest cost-weighted intervention over actionable causal ancestors
that brings the target metric back inside safety/SLA constraints.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
from scipy.optimize import minimize

from causal_twin.schemas import (
    CausalGraphResult,
    DatasetBundle,
    InterventionSpec,
    OptimizationResult,
    RecommendedIntervention,
)
from .scm import StructuralCausalModel
from .simulator import _default_anchor_step, extract_causal_paths, rollout_counterfactual


def _fast_deterministic_terminal(
    bundle: DatasetBundle,
    scm: StructuralCausalModel,
    interventions: List[InterventionSpec],
    anchor: int,
    horizon: int,
) -> float:
    """Fast deterministic rollout for optimizer objective evaluation."""
    n_records = len(bundle.records)
    cf_hist = [dict(r) for r in bundle.records[:anchor]]
    target = bundle.target_variable
    vals = []
    for h in range(horizon):
        t = anchor + h
        active_do = {iv.variable: iv.value for iv in interventions if h >= iv.start_step}
        current: Dict[str, float] = {}
        for node in scm.topo_order:
            if node in active_do:
                mech = scm.mechanisms[node]
                current[node] = float(np.clip(active_do[node], mech.min_val, mech.max_val))
                continue
            mech = scm.mechanisms[node]
            feats = []
            for src, lag in mech.feature_names:
                if lag == 0:
                    feats.append(current[src])
                else:
                    feats.append(cf_hist[max(0, len(cf_hist) - lag)][src])
            pred = float(mech.model.predict(np.asarray(feats, dtype=float).reshape(1, -1))[0])
            if t < n_records:
                pred += float(scm.abducted_residuals[node][t])
            current[node] = float(np.clip(pred, mech.min_val, mech.max_val))
        cf_hist.append(current)
        if h >= horizon - 3:
            vals.append(current[target])
    return float(np.mean(vals))


def _is_satisfied(val: float, threshold: float, direction: str) -> bool:
    return val <= threshold if direction == "below" else val >= threshold


def optimize_minimal_intervention(
    bundle: DatasetBundle,
    graph: CausalGraphResult,
    scm: StructuralCausalModel,
    target_variable: Optional[str] = None,
    target_threshold: Optional[float] = None,
    target_direction: Optional[str] = None,
    horizon: int = 18,
    anchor_step: Optional[int] = None,
    max_levers: int = 2,
) -> OptimizationResult:
    """Find smallest cost-weighted single-lever and sparse multi-lever interventions."""
    t0 = time.perf_counter()
    target = target_variable or bundle.target_variable
    thresh = bundle.target_threshold if target_threshold is None else target_threshold
    direction = target_direction or bundle.target_direction

    # Temporarily align target view on bundle copy if overridden
    working_bundle = bundle.model_copy(
        update={
            "target_variable": target,
            "target_threshold": thresh,
            "target_direction": direction,
        }
    )

    anchor = _default_anchor_step(working_bundle) if anchor_step is None else anchor_step
    baseline_val = _fast_deterministic_terminal(working_bundle, scm, [], anchor, horizon)
    already_ok = _is_satisfied(baseline_val, thresh, direction)

    # Current baseline values at anchor
    current_vals = {
        v.name: float(np.mean([r[v.name] for r in working_bundle.records[max(0, anchor - 2) : anchor + 1]]))
        for v in working_bundle.variables
    }

    # Build causal DAG to distinguish causal ancestors from non-causal/spurious nodes
    G = nx.DiGraph()
    G.add_nodes_from(graph.nodes)
    for e in graph.edges:
        G.add_edge(e.source, e.target)
    ancestors = nx.ancestors(G, target) if target in G else set()

    var_map = {v.name: v for v in working_bundle.variables}
    actionable_ancestors = [v for v in working_bundle.variables if v.actionable and v.name in ancestors]
    non_causal_or_symptom = []
    for v in working_bundle.variables:
        if v.name == target:
            continue
        r = abs(graph.correlation_matrix.get(v.name, {}).get(target, 0.0))
        if v.name not in ancestors and r >= 0.35:
            non_causal_or_symptom.append(
                {
                    "variable": v.name,
                    "correlation_with_target": round(graph.correlation_matrix[v.name][target], 4),
                    "actionable": v.actionable,
                    "reason": (
                        "Downstream or confounded symptom: has no directed causal path to target in the discovered DAG."
                        if v.actionable
                        else "Confounded symptom or non-actionable exogenous driver."
                    ),
                }
            )

    candidates: List[RecommendedIntervention] = []

    # 1. Single-lever minimal search over every actionable causal ancestor
    for spec in actionable_ancestors:
        u0 = current_vals[spec.name]
        span = max(1e-6, spec.max_val - spec.min_val)
        grid = np.linspace(spec.min_val, spec.max_val, 15)
        # Sort grid points by distance from current value u0 so first feasible is near-minimal
        grid = sorted(grid, key=lambda val: abs(val - u0))

        best_val: Optional[float] = None
        best_pred = baseline_val
        for val in grid:
            pred = _fast_deterministic_terminal(
                working_bundle, scm, [InterventionSpec(variable=spec.name, value=float(val), start_step=0)], anchor, horizon
            )
            if _is_satisfied(pred, thresh, direction):
                best_val = float(val)
                best_pred = pred
                break

        # Refine minimal delta via binary search with a small 5% safety buffer when feasible
        if best_val is not None:
            safety_thresh = (thresh * 0.95) if direction == "below" else (thresh * 1.05)
            target_goal = safety_thresh
            pred_at_best = _fast_deterministic_terminal(
                working_bundle, scm, [InterventionSpec(variable=spec.name, value=float(best_val), start_step=0)], anchor, horizon
            )
            if not _is_satisfied(pred_at_best, safety_thresh, direction):
                target_goal = thresh
            lo, hi = u0, best_val
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                pred_mid = _fast_deterministic_terminal(
                    working_bundle, scm, [InterventionSpec(variable=spec.name, value=float(mid), start_step=0)], anchor, horizon
                )
                if _is_satisfied(pred_mid, target_goal, direction):
                    hi = mid
                    best_pred = pred_mid
                else:
                    lo = mid
            best_val = float(hi)
        else:
            # Pick point that minimizes threshold violation
            best_val = min(
                grid,
                key=lambda val: _fast_deterministic_terminal(
                    working_bundle, scm, [InterventionSpec(variable=spec.name, value=float(val), start_step=0)], anchor, horizon
                )
                if direction == "below"
                else -_fast_deterministic_terminal(
                    working_bundle, scm, [InterventionSpec(variable=spec.name, value=float(val), start_step=0)], anchor, horizon
                ),
            )
            best_pred = _fast_deterministic_terminal(
                working_bundle, scm, [InterventionSpec(variable=spec.name, value=float(best_val), start_step=0)], anchor, horizon
            )

        delta = best_val - u0
        norm_cost = spec.intervention_cost * (abs(delta) / span)
        pct = (delta / max(1e-6, abs(u0))) * 100.0
        iv_spec = InterventionSpec(variable=spec.name, value=round(best_val, 3), start_step=0)

        # Full uncertainty estimate for candidate
        _, cf_t, lo_t, hi_t, _ = rollout_counterfactual(
            working_bundle, scm, [iv_spec], horizon=horizon, anchor_step=anchor, n_mc=30
        )
        cf_end = float(np.mean([r[target] for r in cf_t[-3:]]))
        lo_end = float(np.mean([r[target] for r in lo_t[-3:]]))
        hi_end = float(np.mean([r[target] for r in hi_t[-3:]]))
        sat = _is_satisfied(cf_end, thresh, direction)
        # Probability heuristic from interval placement relative to threshold
        if direction == "below":
            prob = float(np.clip((thresh - lo_end) / max(1e-6, hi_end - lo_end), 0.05, 0.99)) if hi_end > thresh else 0.95
        else:
            prob = float(np.clip((hi_end - thresh) / max(1e-6, hi_end - lo_end), 0.05, 0.99)) if lo_end < thresh else 0.95
        if not sat:
            prob = min(prob, 0.45)

        paths = extract_causal_paths(graph, [spec.name], target, max_paths=3)
        candidates.append(
            RecommendedIntervention(
                rank=0,
                strategy_type="single_lever",
                interventions=[iv_spec],
                current_values={spec.name: round(u0, 3)},
                deltas={spec.name: round(delta, 3)},
                percent_changes={spec.name: round(pct, 2)},
                total_normalized_cost=round(norm_cost, 4),
                predicted_target=round(cf_end, 3),
                lower_bound=round(lo_end, 3),
                upper_bound=round(hi_end, 3),
                target_satisfied=sat,
                confidence_probability=round(prob, 3),
                causal_paths=paths,
                explanation=(
                    f"Adjust '{spec.name}' from {u0:.2f} to {best_val:.2f} ({pct:+.1f}%) "
                    f"to shift '{target}' from {baseline_val:.2f} to {cf_end:.2f} "
                    f"[80% CI: {lo_end:.2f}–{hi_end:.2f}] at normalized cost {norm_cost:.3f}."
                ),
            )
        )

    # 2. Sparse multi-lever cost-weighted optimization over top actionable ancestors
    event_ancestors = [s for s in actionable_ancestors if s.is_event and current_vals[s.name] > 0.5]
    cont_ancestors = [s for s in actionable_ancestors if not s.is_event]
    if (len(cont_ancestors) >= 2 or (len(cont_ancestors) >= 1 and event_ancestors)) and max_levers >= 2:
        top_specs = (event_ancestors[:1] + cont_ancestors)[: min(3, len(actionable_ancestors))]
        u0_vec = np.array([current_vals[s.name] for s in top_specs], dtype=float)
        bounds = [(s.min_val, s.max_val) for s in top_specs]
        spans = np.array([max(1e-6, s.max_val - s.min_val) for s in top_specs], dtype=float)
        costs = np.array([s.intervention_cost for s in top_specs], dtype=float)

        def objective(u_vec: np.ndarray) -> float:
            ivs = [
                InterventionSpec(variable=s.name, value=float(u_vec[i]), start_step=0)
                for i, s in enumerate(top_specs)
            ]
            pred = _fast_deterministic_terminal(working_bundle, scm, ivs, anchor, horizon)
            violation = max(0.0, pred - thresh) if direction == "below" else max(0.0, thresh - pred)
            # Normalized penalty + weighted L1 intervention effort
            l1_cost = float(np.sum(costs * np.abs(u_vec - u0_vec) / spans))
            return 25.0 * (violation / max(1.0, abs(thresh))) ** 2 + 12.0 * (violation / max(1.0, abs(thresh))) + l1_cost

        res = minimize(objective, u0_vec, method="Powell", bounds=bounds, options={"maxfev": 100, "ftol": 1e-3})
        u_opt = np.asarray(res.x, dtype=float)
        active_ivs: List[InterventionSpec] = []
        curr_d, delt_d, pct_d = {}, {}, {}
        total_cost = 0.0
        for i, s in enumerate(top_specs):
            diff = u_opt[i] - u0_vec[i]
            if abs(diff) / spans[i] > 0.025:
                active_ivs.append(InterventionSpec(variable=s.name, value=round(float(u_opt[i]), 3), start_step=0))
                curr_d[s.name] = round(float(u0_vec[i]), 3)
                delt_d[s.name] = round(float(diff), 3)
                pct_d[s.name] = round(float((diff / max(1e-6, abs(u0_vec[i]))) * 100.0), 2)
                total_cost += float(costs[i] * abs(diff) / spans[i])

        if len(active_ivs) >= 2:
            _, cf_t, lo_t, hi_t, _ = rollout_counterfactual(
                working_bundle, scm, active_ivs, horizon=horizon, anchor_step=anchor, n_mc=30
            )
            cf_end = float(np.mean([r[target] for r in cf_t[-3:]]))
            lo_end = float(np.mean([r[target] for r in lo_t[-3:]]))
            hi_end = float(np.mean([r[target] for r in hi_t[-3:]]))
            sat = _is_satisfied(cf_end, thresh, direction)
            prob = 0.92 if sat else 0.40
            paths = extract_causal_paths(graph, [iv.variable for iv in active_ivs], target, max_paths=4)
            summary_changes = ", ".join(f"{k} ({pct_d[k]:+.1f}%)" for k in delt_d)
            candidates.append(
                RecommendedIntervention(
                    rank=0,
                    strategy_type="sparse_multi_lever",
                    interventions=active_ivs,
                    current_values=curr_d,
                    deltas=delt_d,
                    percent_changes=pct_d,
                    total_normalized_cost=round(total_cost, 4),
                    predicted_target=round(cf_end, 3),
                    lower_bound=round(lo_end, 3),
                    upper_bound=round(hi_end, 3),
                    target_satisfied=sat,
                    confidence_probability=round(prob, 3),
                    causal_paths=paths,
                    explanation=(
                        f"Coordinated minimal adjustment [{summary_changes}] shifts '{target}' from {baseline_val:.2f} "
                        f"to {cf_end:.2f} [80% CI: {lo_end:.2f}–{hi_end:.2f}] at total normalized cost {total_cost:.3f}."
                    ),
                )
            )

    # Sort: satisfied solutions first, then smallest total_normalized_cost, then closest to target
    candidates.sort(
        key=lambda c: (
            0 if c.target_satisfied else 1,
            c.total_normalized_cost,
            c.predicted_target if direction == "below" else -c.predicted_target,
        )
    )
    for idx, c in enumerate(candidates, start=1):
        c.rank = idx

    return OptimizationResult(
        scenario_id=working_bundle.scenario_id,
        target_variable=target,
        target_threshold=thresh,
        target_direction=direction,
        baseline_predicted_target=round(baseline_val, 3),
        already_satisfied=already_ok,
        recommendations=candidates,
        rejected_spurious_levers=non_causal_or_symptom,
        runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
