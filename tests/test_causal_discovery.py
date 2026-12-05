"""Tests for temporal causal discovery, LiNGAM orientation, and spurious trap isolation."""

from __future__ import annotations

import networkx as nx

from causal_twin.datasets import get_dataset_bundle
from causal_twin.engine import discover_causal_graph


def test_cloud_cascade_recovers_true_causal_structure_and_rejects_spurious():
    bundle = get_dataset_bundle("cloud_cascade")
    graph = discover_causal_graph(bundle)

    edge_pairs = {(e.source, e.target) for e in graph.edges}
    assert ("db_lock_wait", "p99_latency") in edge_pairs
    assert ("worker_threads", "db_lock_wait") in edge_pairs
    assert ("traffic_surge", "cache_eviction_rate") in edge_pairs

    # Ensure cache_eviction_rate is NOT discovered as a direct cause of p99_latency
    assert ("cache_eviction_rate", "p99_latency") not in edge_pairs

    # Lag-0 subgraph must be strictly a DAG (acyclic)
    G0 = nx.DiGraph()
    G0.add_nodes_from(graph.nodes)
    for e in graph.edges:
        if e.lag == 0:
            G0.add_edge(e.source, e.target)
    assert nx.is_directed_acyclic_graph(G0)

    # Spurious pair detector must catch cache_eviction_rate <-> p99_latency or similar confounded link
    assert len(graph.spurious_pairs) >= 1


def test_smart_manufacturing_discovers_thermal_vibration_chain():
    bundle = get_dataset_bundle("smart_manufacturing")
    graph = discover_causal_graph(bundle)
    edge_pairs = {(e.source, e.target) for e in graph.edges}

    assert ("coolant_flow", "bearing_temp") in edge_pairs
    assert ("bearing_temp", "failure_risk") in edge_pairs
    assert ("bearing_vibration", "failure_risk") in edge_pairs
    assert ("oil_opacity_index", "failure_risk") not in edge_pairs
