"""Tests for dataset loaders, schema integrity, and custom CSV ingestion."""

from __future__ import annotations

import pytest

from causal_twin.datasets import get_dataset_bundle, list_available_scenarios, parse_custom_csv


def test_builtin_scenarios_load_cleanly():
    scenarios = list_available_scenarios()
    ids = {s["scenario_id"] for s in scenarios}
    assert {"cloud_cascade", "smart_manufacturing", "uci_building_energy"} <= ids

    for sid in ids:
        bundle = get_dataset_bundle(sid)
        assert len(bundle.records) >= 200
        assert len(bundle.timestamps) == len(bundle.records)
        col_names = {v.name for v in bundle.variables}
        assert bundle.target_variable in col_names
        for rec in bundle.records[:10]:
            assert set(rec.keys()) >= col_names


def test_custom_csv_ingestion_and_validation():
    rows = ["timestamp,x_load,y_queue,z_latency"]
    for i in range(45):
        rows.append(f"2026-12-01T00:{i:02d}:00,{10 + i*0.5:.2f},{20 + i*0.8:.2f},{50 + i*1.2:.2f}")
    csv_bytes = "\n".join(rows).encode("utf-8")

    bundle = parse_custom_csv(
        csv_bytes=csv_bytes,
        scenario_id="custom_test",
        name="Test CSV",
        target_variable="z_latency",
        target_threshold=80.0,
        non_actionable_vars=["x_load"],
    )
    assert len(bundle.records) == 45
    var_map = {v.name: v for v in bundle.variables}
    assert var_map["x_load"].actionable is False
    assert var_map["y_queue"].actionable is True
    assert var_map["z_latency"].actionable is False

    with pytest.raises(ValueError):
        parse_custom_csv(b"a,b,c\n1,2,3\n", "bad", "Bad", "c", 1.0)
