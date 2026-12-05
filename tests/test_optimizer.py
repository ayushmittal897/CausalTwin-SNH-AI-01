"""Tests for Constrained Minimal Effective Intervention Solver and Root-Cause Attribution."""

from __future__ import annotations

from causal_twin.datasets import get_dataset_bundle
from causal_twin.engine import (
    analyze_root_causes,
    discover_causal_graph,
    fit_scm,
    optimize_minimal_intervention,
)


def test_optimizer_finds_valid_cost_minimal_intervention():
    bundle = get_dataset_bundle("cloud_cascade")
    graph = discover_causal_graph(bundle)
    scm = fit_scm(bundle, graph)
    opt = optimize_minimal_intervention(bundle, graph, scm, horizon=18)

    assert len(opt.recommendations) >= 1
    best = opt.recommendations[0]
    assert best.predicted_target < opt.baseline_predicted_target
    assert best.total_normalized_cost > 0.0
    # Ensure non-actionable spurious variables are rejected, not prescribed
    prescribed_vars = {iv.variable for iv in best.interventions}
    assert "cache_eviction_rate" not in prescribed_vars
    assert "traffic_surge" not in prescribed_vars


def test_root_cause_attribution_flags_spurious_symptoms():
    bundle = get_dataset_bundle("smart_manufacturing")
    graph = discover_causal_graph(bundle)
    scm = fit_scm(bundle, graph)
    rca = analyze_root_causes(bundle, graph, scm)

    assert len(rca.root_causes) == len(bundle.variables) - 1
    spurious_names = {r.variable for r in rca.root_causes if r.is_spurious_symptom}
    assert "oil_opacity_index" in spurious_names
