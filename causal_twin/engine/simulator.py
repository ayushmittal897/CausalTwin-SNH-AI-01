"""Counterfactual do-calculus simulator with graph surgery and conformal uncertainty intervals."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np

from causal_twin.schemas import (
    CausalGraphResult,
    CausalPathAttribution,
    DatasetBundle,
    InterventionSpec,
    SimulationResult,
    TrajectoryPoint,
)
from .scm import StructuralCausalModel


def _default_anchor_step(bundle: DatasetBundle) -> int:
    """Pick a representative breach anchor step where intervention is meaningful and solvable."""
    n = len(bundle.records)
    target = bundle.target_variable
    thresh = bundle.target_threshold
    horizon = 18
    best_idx = max(12, n - horizon - 1)
    best_score = -np.inf
    search_end = max(15, n - horizon)
    actionable_non_event = [v.name for v in bundle.variables if v.actionable and not v.is_event]
    for i in range(max(12, n // 3), search_end):
        term_vals = [bundle.records[t][target] for t in range(i + horizon - 3, i + horizon)]
        val = float(np.mean(term_vals))
        margin = (val - thresh) if bundle.target_direction == "below" else (thresh - val)
        if margin <= 0:
            continue
        # Prefer sustained realistic breaches (neither tiny nor unrecoverable extremes)
        rel = margin / max(1e-6, abs(thresh))
        score = min(rel, 1.5) - 0.15 * max(0.0, rel - 1.5)
        # Bonus if an actionable lever is currently active above its minimum
        for av in actionable_non_event:
            if bundle.records[i].get(av, 0.0) > 0:
                score += 0.10
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def _predict_step(
    scm: StructuralCausalModel,
    history: List[Dict[str, float]],
    step_idx: int,
    interventions_at_step: Dict[str, float],
    noise_sample: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Evaluate one time step across the topological DAG, applying do(X=v) graph surgery."""
    current: Dict[str, float] = {}
    noise = noise_sample or {}
    for node in scm.topo_order:
        if node in interventions_at_step:
            # Graph surgery: sever incoming edges and clamp value
            mech = scm.mechanisms[node]
            current[node] = float(np.clip(interventions_at_step[node], mech.min_val, mech.max_val))
            continue

        mech = scm.mechanisms[node]
        feats = []
        for src, lag in mech.feature_names:
            if lag == 0:
                feats.append(current[src])
            else:
                past_idx = max(0, step_idx - lag)
                feats.append(history[past_idx][src])
        x_row = np.asarray(feats, dtype=float).reshape(1, -1)
        pred = float(mech.model.predict(x_row)[0]) + float(noise.get(node, 0.0))
        current[node] = float(np.clip(pred, mech.min_val, mech.max_val))
    return current


def rollout_counterfactual(
    bundle: DatasetBundle,
    scm: StructuralCausalModel,
    interventions: List[InterventionSpec],
    horizon: int = 18,
    anchor_step: Optional[int] = None,
    n_mc: int = 40,
    seed: int = 42,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], List[Dict[str, float]], List[Dict[str, float]], int]:
    """Roll out observed/abducted baseline vs intervened counterfactual trajectories with uncertainty intervals."""
    n_records = len(bundle.records)
    anchor = _default_anchor_step(bundle) if anchor_step is None else int(np.clip(anchor_step, 4, max(4, n_records - 2)))
    rng = np.random.default_rng(seed)

    # Pre-slice history up to anchor
    base_history = [dict(r) for r in bundle.records[:anchor]]
    cf_history = [dict(r) for r in bundle.records[:anchor]]

    baseline_traj: List[Dict[str, float]] = []
    cf_traj: List[Dict[str, float]] = []

    # Step-by-step abducted deterministic rollout (for point estimate)
    for h in range(horizon):
        t = anchor + h
        # If observed future exists in dataset, use abducted residual so baseline matches observed trajectory closely
        if t < n_records:
            abducted_noise = {n: float(scm.abducted_residuals[n][t]) for n in scm.nodes}
            base_row = dict(bundle.records[t])
        else:
            abducted_noise = {n: 0.0 for n in scm.nodes}
            base_row = _predict_step(scm, base_history, len(base_history), {}, abducted_noise)

        base_history.append(base_row)
        baseline_traj.append(base_row)

        active_do = {iv.variable: iv.value for iv in interventions if h >= iv.start_step}
        cf_row = _predict_step(scm, cf_history, len(cf_history), active_do, abducted_noise)
        cf_history.append(cf_row)
        cf_traj.append(cf_row)

    # Vectorized Monte Carlo residual bootstrap for conformal-style 10th-90th uncertainty intervals
    node_idx = {n: i for i, n in enumerate(scm.nodes)}
    n_vars = len(scm.nodes)
    # History array shape: (n_mc, anchor + horizon, n_vars)
    hist_arr = np.zeros((n_mc, anchor + horizon, n_vars), dtype=float)
    init_block = np.array([[bundle.records[t][n] for n in scm.nodes] for t in range(anchor)], dtype=float)
    hist_arr[:, :anchor, :] = init_block[None, :, :]

    for h in range(horizon):
        step_pos = anchor + h
        active_do = {iv.variable: iv.value for iv in interventions if h >= iv.start_step}
        for node in scm.topo_order:
            n_i = node_idx[node]
            mech = scm.mechanisms[node]
            if node in active_do:
                hist_arr[:, step_pos, n_i] = float(np.clip(active_do[node], mech.min_val, mech.max_val))
                continue
            cols = []
            for src, lag in mech.feature_names:
                s_i = node_idx[src]
                p_idx = max(0, step_pos - lag)
                cols.append(hist_arr[:, p_idx, s_i])
            X_batch = np.column_stack(cols)
            preds = mech.model.predict(X_batch)
            res_pool = mech.residuals
            noise_vec = rng.choice(res_pool, size=n_mc) if len(res_pool) > 0 else np.zeros(n_mc)
            hist_arr[:, step_pos, n_i] = np.clip(preds + noise_vec, mech.min_val, mech.max_val)

    mc_samples = hist_arr[:, anchor : anchor + horizon, :]

    lower_traj: List[Dict[str, float]] = []
    upper_traj: List[Dict[str, float]] = []
    for h in range(horizon):
        lo_row: Dict[str, float] = {}
        hi_row: Dict[str, float] = {}
        for n, idx in node_idx.items():
            spread_q10 = float(np.percentile(mc_samples[:, h, idx], 10))
            spread_q90 = float(np.percentile(mc_samples[:, h, idx], 90))
            center = cf_traj[h][n]
            median = float(np.median(mc_samples[:, h, idx]))
            half_lo = max(0.0, median - spread_q10)
            half_hi = max(0.0, spread_q90 - median)
            mech = scm.mechanisms[n]
            active_do = {iv.variable: iv.value for iv in interventions if h >= iv.start_step}
            if n in active_do:
                lo_row[n] = center
                hi_row[n] = center
            else:
                lo_row[n] = float(np.clip(center - half_lo, mech.min_val, mech.max_val))
                hi_row[n] = float(np.clip(center + half_hi, mech.min_val, mech.max_val))
        lower_traj.append(lo_row)
        upper_traj.append(hi_row)

    return baseline_traj, cf_traj, lower_traj, upper_traj, anchor


def extract_causal_paths(
    graph: CausalGraphResult,
    sources: List[str],
    target: str,
    max_paths: int = 5,
) -> List[CausalPathAttribution]:
    """Trace directed causal pathways from intervened/root nodes to target variable."""
    G = nx.DiGraph()
    for e in graph.edges:
        if G.has_edge(e.source, e.target):
            if abs(e.weight) > abs(G[e.source][e.target]["weight"]):
                G[e.source][e.target].update(weight=e.weight, lag=e.lag, confidence=e.confidence)
        else:
            G.add_edge(e.source, e.target, weight=e.weight, lag=e.lag, confidence=e.confidence)

    paths: List[CausalPathAttribution] = []
    for src in sources:
        if src == target:
            paths.append(
                CausalPathAttribution(
                    path=[src],
                    lags=[],
                    path_effect=1.0,
                    confidence=1.0,
                    explanation=f"Direct clamp on target '{target}'.",
                )
            )
            continue
        if src not in G or target not in G:
            continue
        for simple_path in nx.all_simple_paths(G, src, target, cutoff=5):
            eff = 1.0
            conf = 1.0
            lags = []
            for u, v in zip(simple_path[:-1], simple_path[1:]):
                data = G[u][v]
                eff *= data["weight"]
                conf *= data["confidence"]
                lags.append(int(data["lag"]))
            chain_str = " -> ".join(
                [simple_path[0]]
                + [f"{simple_path[i+1]}(lag={lags[i]})" for i in range(len(lags))]
            )
            paths.append(
                CausalPathAttribution(
                    path=simple_path,
                    lags=lags,
                    path_effect=round(eff, 4),
                    confidence=round(conf, 3),
                    explanation=f"{chain_str} [standardized net effect {eff:+.3f}, path conf {conf:.2f}]",
                )
            )

    paths.sort(key=lambda p: abs(p.path_effect), reverse=True)
    return paths[:max_paths]


def simulate_intervention(
    bundle: DatasetBundle,
    graph: CausalGraphResult,
    scm: StructuralCausalModel,
    interventions: List[InterventionSpec],
    horizon: int = 18,
    anchor_step: Optional[int] = None,
) -> SimulationResult:
    """Execute full do-calculus simulation, graph surgery report, and explanation."""
    t0 = time.perf_counter()
    base_traj, cf_traj, lo_traj, hi_traj, anchor = rollout_counterfactual(
        bundle, scm, interventions, horizon=horizon, anchor_step=anchor_step
    )

    iv_vars = {iv.variable for iv in interventions}
    severed = [
        {"source": e.source, "target": e.target, "lag": e.lag, "weight": e.weight}
        for e in graph.edges
        if e.target in iv_vars
    ]

    target = bundle.target_variable
    base_end = float(np.mean([r[target] for r in base_traj[-3:]]))
    cf_end = float(np.mean([r[target] for r in cf_traj[-3:]]))
    delta = cf_end - base_end
    if bundle.target_direction == "below":
        satisfied = cf_end <= bundle.target_threshold
    else:
        satisfied = cf_end >= bundle.target_threshold

    unc_width = float(np.mean([hi_traj[h][target] - lo_traj[h][target] for h in range(-3, 0)]))

    # Build timestamps
    last_ts = bundle.timestamps[min(anchor, len(bundle.timestamps) - 1)]
    trajectory: List[TrajectoryPoint] = []
    for h in range(horizon):
        ts_idx = anchor + h
        ts = bundle.timestamps[ts_idx] if ts_idx < len(bundle.timestamps) else f"{last_ts} +{h+1}"
        trajectory.append(
            TrajectoryPoint(
                step=ts_idx,
                timestamp=ts,
                observed_baseline={k: round(v, 3) for k, v in base_traj[h].items()},
                counterfactual={k: round(v, 3) for k, v in cf_traj[h].items()},
                lower_bound={k: round(v, 3) for k, v in lo_traj[h].items()},
                upper_bound={k: round(v, 3) for k, v in hi_traj[h].items()},
            )
        )

    causal_paths = extract_causal_paths(graph, [iv.variable for iv in interventions], target)
    if not interventions:
        narrative = f"Baseline rollout from step {anchor}: '{target}' averages {base_end:.2f} over the terminal window."
    elif causal_paths:
        top_chain = causal_paths[0].explanation
        status_txt = "meets" if satisfied else "does not yet meet"
        narrative = (
            f"Applying do({', '.join(f'{iv.variable}={iv.value:.2f}' for iv in interventions)}) severs {len(severed)} incoming edge(s) "
            f"and shifts '{target}' from {base_end:.2f} to {cf_end:.2f} ({delta:+.2f}), which {status_txt} the "
            f"{bundle.target_direction} {bundle.target_threshold:.2f} target. Primary pathway: {top_chain}."
        )
    else:
        narrative = (
            f"Intervening on {', '.join(iv_vars)} severs {len(severed)} edge(s) but has NO directed causal path to '{target}' "
            f"(terminal shift: {delta:+.2f}), confirming it is a non-causal or downstream symptom."
        )

    return SimulationResult(
        scenario_id=bundle.scenario_id,
        target_variable=target,
        target_threshold=bundle.target_threshold,
        target_direction=bundle.target_direction,
        interventions=interventions,
        baseline_terminal_target=round(base_end, 3),
        counterfactual_terminal_target=round(cf_end, 3),
        delta_target=round(delta, 3),
        target_satisfied=satisfied,
        uncertainty_width_terminal=round(unc_width, 3),
        trajectory=trajectory,
        causal_paths=causal_paths,
        severed_incoming_edges=severed,
        narrative_summary=narrative,
        runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
