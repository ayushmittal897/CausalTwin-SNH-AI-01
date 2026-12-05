"""Reproducible quantitative benchmark, baseline comparison, ablation, and calibration suite."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Set, Tuple
import numpy as np

from causal_twin.config import DEFAULT_ENGINE_CONFIG, EngineConfig
from causal_twin.datasets import get_dataset_bundle
from causal_twin.datasets.synthetic import rollout_ground_truth_intervention
from causal_twin.engine import (
    discover_causal_graph,
    fit_scm,
    optimize_minimal_intervention,
    simulate_intervention,
)
from causal_twin.engine.baselines import (
    correlation_baseline_edges,
    granger_baseline_edges,
    predictive_shap_baseline_predict_intervention,
)
from causal_twin.engine.simulator import _default_anchor_step
from causal_twin.schemas import DatasetBundle, InterventionSpec


def _edge_metrics(pred_edges: Set[Tuple[str, str]], true_edges: Set[Tuple[str, str]], n_nodes: int) -> Dict[str, Any]:
    tp = len(pred_edges & true_edges)
    fp = len(pred_edges - true_edges)
    fn = len(true_edges - pred_edges)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
    # Structural Hamming Distance over directed skeleton+orientation
    shd = fp + fn
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "shd": int(shd),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def evaluate_scenario(scenario_id: str) -> Dict[str, Any]:
    bundle = get_dataset_bundle(scenario_id)
    t_total = time.perf_counter()
    graph = discover_causal_graph(bundle, DEFAULT_ENGINE_CONFIG)
    scm = fit_scm(bundle, graph)
    anchor = _default_anchor_step(bundle)
    horizon = 18

    opt = optimize_minimal_intervention(bundle, graph, scm, horizon=horizon, anchor_step=anchor)
    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

    result: Dict[str, Any] = {
        "scenario_id": scenario_id,
        "name": bundle.name,
        "origin": bundle.origin,
        "n_steps": len(bundle.records),
        "n_variables": len(bundle.variables),
        "discovered_edge_count": len(graph.edges),
        "spurious_pairs_flagged": len(graph.spurious_pairs),
        "discovery_ms": graph.discovery_runtime_ms,
        "optimization_ms": opt.runtime_ms,
        "end_to_end_ms": total_ms,
        "scm_models": scm.summary(),
        "top_recommendation": opt.recommendations[0].model_dump() if opt.recommendations else None,
        "rejected_spurious_levers": opt.rejected_spurious_levers,
    }

    # Graph recovery metrics (available for ground-truth SCM scenarios)
    if bundle.ground_truth_edges:
        true_pairs = {(e["source"], e["target"]) for e in bundle.ground_truth_edges}
        ct_pairs = {(e.source, e.target) for e in graph.edges}
        corr_pairs = correlation_baseline_edges(bundle, threshold=0.40)
        granger_pairs = granger_baseline_edges(bundle, max_lag=2, alpha=0.05)

        # Ablation: CausalTwin without bootstrap pruning (all raw Lasso+LiNGAM edges)
        ablation_cfg = EngineConfig(bootstrap_threshold=0.0, n_bootstrap=4, min_edge_strength=0.05)
        ab_graph = discover_causal_graph(bundle, ablation_cfg)
        ab_pairs = {(e.source, e.target) for e in ab_graph.edges}

        result["graph_recovery"] = {
            "CausalTwin (Hybrid VAR-LiNGAM + Bootstrap)": _edge_metrics(ct_pairs, true_pairs, len(bundle.variables)),
            "Ablation (No Bootstrap Pruning)": _edge_metrics(ab_pairs, true_pairs, len(bundle.variables)),
            "Granger-Only Baseline": _edge_metrics(granger_pairs, true_pairs, len(bundle.variables)),
            "Correlation-Only Baseline": _edge_metrics(corr_pairs, true_pairs, len(bundle.variables)),
        }

        # Interventional MAE & Empirical Coverage against exact ground-truth simulator
        test_levers = [v for v in bundle.variables if v.actionable and not v.is_event]
        ct_errors = []
        base_errors = []
        in_interval = []
        for spec in test_levers:
            for frac in [0.25, 0.75]:
                val = spec.min_val + frac * (spec.max_val - spec.min_val)
                iv = [InterventionSpec(variable=spec.name, value=float(val), start_step=0)]
                sim = simulate_intervention(bundle, graph, scm, iv, horizon=horizon, anchor_step=anchor)
                gt_traj = rollout_ground_truth_intervention(
                    scenario_id, bundle.records, anchor, horizon, {spec.name: float(val)}, seed=77
                )
                gt_term = float(np.mean([r[bundle.target_variable] for r in gt_traj[-3:]]))
                ct_errors.append(abs(sim.counterfactual_terminal_target - gt_term))

                pred_base = predictive_shap_baseline_predict_intervention(bundle, anchor, horizon, iv)
                base_errors.append(abs(pred_base - gt_term))

                lo_term = float(np.mean([p.lower_bound[bundle.target_variable] for p in sim.trajectory[-3:]]))
                hi_term = float(np.mean([p.upper_bound[bundle.target_variable] for p in sim.trajectory[-3:]]))
                in_interval.append(1.0 if lo_term <= gt_term <= hi_term else 0.0)

        # Ground-truth verification of the recommended minimal intervention!
        gt_mitigation_ok = False
        gt_mitigation_val = None
        if opt.recommendations:
            top_iv = {iv.variable: iv.value for iv in opt.recommendations[0].interventions}
            gt_rec = rollout_ground_truth_intervention(scenario_id, bundle.records, anchor, horizon, top_iv, seed=99)
            gt_mitigation_val = round(float(np.mean([r[bundle.target_variable] for r in gt_rec[-3:]])), 3)
            gt_mitigation_ok = (
                gt_mitigation_val <= bundle.target_threshold
                if bundle.target_direction == "below"
                else gt_mitigation_val >= bundle.target_threshold
            )

        result["interventional_validation"] = {
            "causaltwin_intervention_mae": round(float(np.mean(ct_errors)), 4),
            "observational_ml_baseline_mae": round(float(np.mean(base_errors)), 4),
            "mae_reduction_pct": round(
                100.0 * (float(np.mean(base_errors)) - float(np.mean(ct_errors))) / max(1e-6, float(np.mean(base_errors))),
                2,
            ),
            "empirical_80pct_coverage": round(float(np.mean(in_interval)), 3),
            "recommended_action_gt_terminal": gt_mitigation_val,
            "recommended_action_gt_verified_safe": gt_mitigation_ok,
        }
    else:
        # Real dataset: evaluate predictive validation R2/MAE & counterfactual reduction
        target_mech = scm.mechanisms[bundle.target_variable]
        result["real_dataset_validation"] = {
            "target_model_type": target_mech.model_type,
            "target_val_r2": round(target_mech.val_r2, 4),
            "target_val_mae": round(target_mech.val_mae, 4),
            "baseline_terminal_target": opt.baseline_predicted_target,
            "recommended_terminal_target": opt.recommendations[0].predicted_target if opt.recommendations else None,
        }

    return result


def run_full_benchmark_suite() -> Dict[str, Any]:
    scenarios = ["cloud_cascade", "smart_manufacturing", "uci_building_energy"]
    results = [evaluate_scenario(sid) for sid in scenarios]
    return {
        "benchmark_version": "1.0.0",
        "scenarios": results,
    }
