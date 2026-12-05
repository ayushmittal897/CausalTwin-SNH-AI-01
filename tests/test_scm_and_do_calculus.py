"""Tests for Structural Causal Model fitting, Pearl graph surgery, and uncertainty bounds."""

from __future__ import annotations

from causal_twin.datasets import get_dataset_bundle
from causal_twin.engine import discover_causal_graph, fit_scm, simulate_intervention
from causal_twin.schemas import InterventionSpec


def test_graph_surgery_severs_incoming_edges_and_propagates_effect():
    bundle = get_dataset_bundle("cloud_cascade")
    graph = discover_causal_graph(bundle)
    scm = fit_scm(bundle, graph)

    # Intervene on worker_threads -> must sever incoming edges into worker_threads & reduce latency
    iv = [InterventionSpec(variable="worker_threads", value=20.0, start_step=0)]
    sim = simulate_intervention(bundle, graph, scm, iv, horizon=18)

    assert len(sim.trajectory) == 18
    assert sim.counterfactual_terminal_target < sim.baseline_terminal_target
    assert len(sim.causal_paths) >= 1
    assert all(pt.lower_bound[bundle.target_variable] <= pt.counterfactual[bundle.target_variable] <= pt.upper_bound[bundle.target_variable] for pt in sim.trajectory)


def test_intervening_on_spurious_symptom_has_zero_causal_impact():
    bundle = get_dataset_bundle("cloud_cascade")
    graph = discover_causal_graph(bundle)
    scm = fit_scm(bundle, graph)

    # Intervening on cache_eviction_rate (confounded symptom) should produce zero causal path & ~0 shift
    iv = [InterventionSpec(variable="cache_eviction_rate", value=1.0, start_step=0)]
    sim = simulate_intervention(bundle, graph, scm, iv, horizon=18)
    assert len(sim.causal_paths) == 0
    assert abs(sim.delta_target) < 1e-3
