"""Integration tests for FastAPI backend endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health_and_scenarios_endpoints():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r2 = client.get("/api/scenarios")
    assert r2.status_code == 200
    assert len(r2.json()["scenarios"]) >= 3


def test_scenario_simulate_optimize_and_404():
    r = client.get("/api/scenarios/cloud_cascade")
    assert r.status_code == 200
    data = r.json()
    anchor = data["default_anchor_step"]

    sim_r = client.post(
        "/api/simulate",
        json={
            "scenario_id": "cloud_cascade",
            "interventions": [{"variable": "worker_threads", "value": 24.0, "start_step": 0}],
            "horizon": 18,
            "anchor_step": anchor,
        },
    )
    assert sim_r.status_code == 200
    assert sim_r.json()["delta_target"] < 0

    opt_r = client.post(
        "/api/optimize",
        json={"scenario_id": "cloud_cascade", "horizon": 18, "anchor_step": anchor},
    )
    assert opt_r.status_code == 200
    assert len(opt_r.json()["recommendations"]) >= 1

    not_found = client.get("/api/scenarios/does_not_exist")
    assert not_found.status_code == 404
