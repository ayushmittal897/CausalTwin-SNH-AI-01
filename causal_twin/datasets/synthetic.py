"""Controlled ground-truth dynamic Structural Causal Model (SCM) datasets.

Each scenario generates multivariate time-series with discrete operational events,
non-Gaussian innovations (enabling LiNGAM orientation), a known causal DAG,
and an analytical ground-truth interventional rollout function for benchmark verification.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
import numpy as np

from causal_twin.schemas import DatasetBundle, EventRecord, VariableSpec


def _build_timestamps(n_steps: int, step_minutes: int = 5) -> List[str]:
    start = datetime(2026, 12, 1, 8, 0, 0)
    return [(start + timedelta(minutes=i * step_minutes)).isoformat() for i in range(n_steps)]


def _cloud_cascade_variables() -> List[VariableSpec]:
    return [
        VariableSpec(
            name="traffic_surge",
            label="Ingress Traffic Load",
            unit="req/s",
            actionable=False,
            min_val=80.0,
            max_val=550.0,
            intervention_cost=10.0,
            description="External user request rate (exogenous common confounder).",
        ),
        VariableSpec(
            name="deploy_event",
            label="Canary Rollout Event",
            unit="flag",
            actionable=True,
            min_val=0.0,
            max_val=1.0,
            intervention_cost=1.4,
            description="Discrete deployment / config-rollout event triggering lock contention.",
            is_event=True,
        ),
        VariableSpec(
            name="worker_threads",
            label="Worker Pool Concurrency",
            unit="threads",
            actionable=True,
            min_val=16.0,
            max_val=96.0,
            intervention_cost=0.7,
            description="Actionable service concurrency limit. Excess threads amplify DB lock contention.",
        ),
        VariableSpec(
            name="db_pool_size",
            label="DB Connection Pool",
            unit="conns",
            actionable=True,
            min_val=12.0,
            max_val=64.0,
            intervention_cost=1.1,
            description="Actionable database connection pool capacity.",
        ),
        VariableSpec(
            name="cache_eviction_rate",
            label="Cache Eviction Rate",
            unit="%/min",
            actionable=False,
            min_val=0.5,
            max_val=45.0,
            intervention_cost=5.0,
            description="Spurious correlated symptom driven by traffic_surge (no causal effect on latency).",
        ),
        VariableSpec(
            name="db_lock_wait",
            label="DB Lock Wait Time",
            unit="ms",
            actionable=False,
            min_val=2.0,
            max_val=180.0,
            intervention_cost=5.0,
            description="Contention delay driven by worker_threads, db_pool_size, traffic_surge & deploy_event.",
        ),
        VariableSpec(
            name="cpu_utilization",
            label="Compute CPU Utilization",
            unit="%",
            actionable=False,
            min_val=15.0,
            max_val=99.0,
            intervention_cost=5.0,
            description="Service CPU saturation driven by traffic_surge and worker_threads.",
        ),
        VariableSpec(
            name="p99_latency",
            label="Checkout P99 Latency",
            unit="ms",
            actionable=False,
            min_val=35.0,
            max_val=550.0,
            intervention_cost=10.0,
            description="Target SLA metric (safe <= 140 ms).",
        ),
    ]


CLOUD_GROUND_TRUTH_EDGES = [
    {"source": "traffic_surge", "target": "cache_eviction_rate", "lag": 0},
    {"source": "traffic_surge", "target": "cpu_utilization", "lag": 0},
    {"source": "traffic_surge", "target": "db_lock_wait", "lag": 0},
    {"source": "worker_threads", "target": "cpu_utilization", "lag": 0},
    {"source": "worker_threads", "target": "db_lock_wait", "lag": 0},
    {"source": "db_pool_size", "target": "db_lock_wait", "lag": 0},
    {"source": "deploy_event", "target": "db_lock_wait", "lag": 0},
    {"source": "db_lock_wait", "target": "p99_latency", "lag": 0},
    {"source": "db_lock_wait", "target": "p99_latency", "lag": 1},
    {"source": "cpu_utilization", "target": "p99_latency", "lag": 0},
]


def _step_cloud_cascade(
    prev: Dict[str, float],
    t: int,
    rng: np.random.Generator,
    overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    ov = overrides or {}

    # Exogenous traffic with diurnal wave + non-Gaussian skewed bursts
    base_traffic = 195.0 + 75.0 * np.sin(2 * np.pi * t / 96.0) + (85.0 if 160 <= t <= 235 else 0.0)
    traffic = ov.get("traffic_surge", float(np.clip(base_traffic + rng.gamma(2.0, 12.0) - 24.0, 80.0, 520.0)))

    # Canary deploy event active in incident window unless rolled back via intervention
    raw_deploy = 1.0 if 165 <= t <= 230 else 0.0
    deploy = ov.get("deploy_event", raw_deploy)

    # Worker threads ramp up under autoscaling unless clamped
    raw_workers = float(np.clip(34.0 + 0.10 * traffic + rng.laplace(0.0, 2.5), 16.0, 96.0))
    workers = ov.get("worker_threads", raw_workers)

    # DB pool stays near 26 unless intervened
    raw_pool = float(np.clip(26.0 + rng.laplace(0.0, 1.4), 12.0, 64.0))
    pool = ov.get("db_pool_size", raw_pool)

    # Confounded symptom: driven by traffic_surge (creates high spurious corr with p99_latency)
    cache_evict = ov.get(
        "cache_eviction_rate",
        float(np.clip(2.0 + 0.068 * traffic + 0.25 * prev["cache_eviction_rate"] + rng.laplace(0.0, 1.3), 0.5, 45.0)),
    )

    # CPU utilization driven by traffic and workers
    cpu = ov.get(
        "cpu_utilization",
        float(np.clip(12.0 + 0.125 * traffic + 0.34 * workers + 0.18 * prev["cpu_utilization"] + rng.laplace(0.0, 1.8), 15.0, 99.0)),
    )

    # DB lock wait: strongly worsened by excess worker_threads relative to db_pool_size & deploy_event
    contention = max(0.0, (workers - 1.15 * pool)) * (0.45 + 0.002 * traffic)
    lock_wait = ov.get(
        "db_lock_wait",
        float(
            np.clip(
                4.0
                + 0.08 * traffic
                + 0.95 * workers
                - 1.35 * pool
                + 0.55 * contention
                + 34.0 * deploy
                + 0.28 * prev["db_lock_wait"]
                + rng.gamma(1.6, 2.2)
                - 3.5,
                2.0,
                180.0,
            )
        ),
    )

    # Target P99 latency: driven directly by db_lock_wait (lag 0 & lag 1) and cpu_utilization
    latency = ov.get(
        "p99_latency",
        float(
            np.clip(
                22.0
                + 1.38 * lock_wait
                + 0.42 * prev["db_lock_wait"]
                + 0.85 * cpu
                + rng.laplace(0.0, 3.8),
                35.0,
                550.0,
            )
        ),
    )

    return {
        "traffic_surge": round(traffic, 3),
        "deploy_event": round(deploy, 3),
        "worker_threads": round(workers, 3),
        "db_pool_size": round(pool, 3),
        "cache_eviction_rate": round(cache_evict, 3),
        "db_lock_wait": round(lock_wait, 3),
        "cpu_utilization": round(cpu, 3),
        "p99_latency": round(latency, 3),
    }


def generate_cloud_cascade(n_steps: int = 240, seed: int = 42) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    timestamps = _build_timestamps(n_steps, step_minutes=5)
    prev = {
        "traffic_surge": 190.0,
        "deploy_event": 0.0,
        "worker_threads": 48.0,
        "db_pool_size": 26.0,
        "cache_eviction_rate": 16.0,
        "db_lock_wait": 24.0,
        "cpu_utilization": 52.0,
        "p99_latency": 98.0,
    }
    records: List[Dict[str, float]] = []
    for t in range(n_steps):
        row = _step_cloud_cascade(prev, t, rng)
        records.append(row)
        prev = row

    events = [
        EventRecord(
            step=165,
            timestamp=timestamps[165],
            event_type="deployment",
            variable="deploy_event",
            magnitude=1.0,
            description="Canary config rollout v4.12 introduced unindexed checkout query.",
        ),
        EventRecord(
            step=190,
            timestamp=timestamps[190],
            event_type="sla_breach",
            variable="p99_latency",
            magnitude=1.0,
            description="Checkout P99 latency breached 140 ms SLA threshold.",
        ),
    ]

    return DatasetBundle(
        scenario_id="cloud_cascade",
        name="Cloud Microservice Latency Cascade",
        domain="Cloud AIOps / SRE",
        description=(
            "Distributed checkout service experiencing P99 latency spikes during traffic surge and canary deployment. "
            "Cache eviction rate is strongly correlated via the traffic confounder but has zero causal effect on latency."
        ),
        origin="synthetic_ground_truth",
        source_citation="Controlled Temporal SCM Benchmark (Cloud Microservice Cascade, seed=42)",
        target_variable="p99_latency",
        target_threshold=140.0,
        target_direction="below",
        timestamps=timestamps,
        records=records,
        events=events,
        variables=_cloud_cascade_variables(),
        ground_truth_edges=CLOUD_GROUND_TRUTH_EDGES,
    )


def _smart_manufacturing_variables() -> List[VariableSpec]:
    return [
        VariableSpec(
            name="ambient_temp",
            label="Ambient Floor Temp",
            unit="°C",
            actionable=False,
            min_val=18.0,
            max_val=42.0,
            intervention_cost=10.0,
            description="Shop-floor ambient temperature (uncontrollable external disturbance).",
        ),
        VariableSpec(
            name="load_shock_event",
            label="Heavy Load Shock",
            unit="flag",
            actionable=False,
            min_val=0.0,
            max_val=1.0,
            intervention_cost=10.0,
            description="Discrete high-torque cutting load regime event.",
            is_event=True,
        ),
        VariableSpec(
            name="spindle_rpm",
            label="Spindle Speed",
            unit="RPM",
            actionable=True,
            min_val=900.0,
            max_val=3200.0,
            intervention_cost=1.5,
            description="Actionable CNC spindle RPM (reducing RPM lowers throughput).",
        ),
        VariableSpec(
            name="coolant_flow",
            label="Coolant Flow Rate",
            unit="L/min",
            actionable=True,
            min_val=4.0,
            max_val=24.0,
            intervention_cost=0.6,
            description="Actionable active coolant pump rate (lowest operational cost lever).",
        ),
        VariableSpec(
            name="motor_current",
            label="Motor Current",
            unit="A",
            actionable=False,
            min_val=6.0,
            max_val=38.0,
            intervention_cost=5.0,
            description="Electrical draw driven by spindle_rpm and load_shock_event.",
        ),
        VariableSpec(
            name="bearing_vibration",
            label="Bearing Vibration RMS",
            unit="mm/s",
            actionable=False,
            min_val=0.4,
            max_val=12.0,
            intervention_cost=5.0,
            description="Mechanical vibration driven by spindle_rpm, motor_current, and load_shock_event.",
        ),
        VariableSpec(
            name="bearing_temp",
            label="Bearing Temperature",
            unit="°C",
            actionable=False,
            min_val=32.0,
            max_val=105.0,
            intervention_cost=5.0,
            description="Thermal buildup cooled by coolant_flow and heated by vibration & ambient_temp.",
        ),
        VariableSpec(
            name="oil_opacity_index",
            label="Lubricant Opacity Index",
            unit="idx",
            actionable=False,
            min_val=5.0,
            max_val=95.0,
            intervention_cost=5.0,
            description="Downstream symptom correlated with bearing_temp & failure_risk (no causal impact on failure).",
        ),
        VariableSpec(
            name="failure_risk",
            label="Bearing Failure Risk",
            unit="prob",
            actionable=False,
            min_val=0.01,
            max_val=0.99,
            intervention_cost=10.0,
            description="Target health risk index (safe <= 0.25).",
        ),
    ]


MANUFACTURING_GROUND_TRUTH_EDGES = [
    {"source": "spindle_rpm", "target": "motor_current", "lag": 0},
    {"source": "load_shock_event", "target": "motor_current", "lag": 0},
    {"source": "spindle_rpm", "target": "bearing_vibration", "lag": 1},
    {"source": "motor_current", "target": "bearing_vibration", "lag": 0},
    {"source": "load_shock_event", "target": "bearing_vibration", "lag": 0},
    {"source": "ambient_temp", "target": "bearing_temp", "lag": 0},
    {"source": "bearing_vibration", "target": "bearing_temp", "lag": 0},
    {"source": "coolant_flow", "target": "bearing_temp", "lag": 0},
    {"source": "bearing_temp", "target": "oil_opacity_index", "lag": 0},
    {"source": "bearing_temp", "target": "failure_risk", "lag": 0},
    {"source": "bearing_vibration", "target": "failure_risk", "lag": 0},
]


def _step_smart_manufacturing(
    prev: Dict[str, float],
    t: int,
    rng: np.random.Generator,
    overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    ov = overrides or {}
    ambient = ov.get("ambient_temp", float(np.clip(25.0 + 4.5 * np.sin(2 * np.pi * t / 120.0) + rng.laplace(0.0, 0.5), 18.0, 42.0)))
    shock = ov.get("load_shock_event", 1.0 if 150 <= t <= 220 else 0.0)
    rpm = ov.get("spindle_rpm", float(np.clip(2150.0 + 250.0 * np.sin(2 * np.pi * t / 80.0) + (280.0 if t >= 145 else 0.0) + rng.laplace(0.0, 45.0), 900.0, 3200.0)))
    coolant = ov.get("coolant_flow", float(np.clip(11.5 + 1.5 * np.sin(2 * np.pi * t / 70.0) - (3.5 if t >= 155 else 0.0) + rng.gamma(1.6, 0.35) - 0.56, 4.0, 24.0)))

    current = ov.get(
        "motor_current",
        float(np.clip(4.0 + 0.0055 * rpm + 4.2 * shock + 0.15 * prev["motor_current"] + rng.laplace(0.0, 0.6), 6.0, 38.0)),
    )
    vib = ov.get(
        "bearing_vibration",
        float(np.clip(0.5 + 0.0008 * prev["spindle_rpm"] + 0.14 * current + 1.8 * shock + 0.25 * prev["bearing_vibration"] + rng.gamma(1.5, 0.25) - 0.37, 0.4, 12.0)),
    )
    temp = ov.get(
        "bearing_temp",
        float(np.clip(22.0 + 0.85 * ambient + 4.2 * vib - 2.15 * coolant + 0.28 * prev["bearing_temp"] + rng.laplace(0.0, 1.0), 32.0, 105.0)),
    )
    opacity = ov.get(
        "oil_opacity_index",
        float(np.clip(8.0 + 0.55 * temp + 0.35 * ambient + 0.20 * prev["oil_opacity_index"] + rng.normal(0.0, 5.2), 5.0, 95.0)),
    )
    logit = -6.2 + 0.068 * temp + 0.34 * vib
    risk_raw = 1.0 / (1.0 + np.exp(-logit))
    risk = ov.get("failure_risk", float(np.clip(risk_raw + rng.laplace(0.0, 0.02), 0.01, 0.99)))

    return {
        "ambient_temp": round(ambient, 3),
        "load_shock_event": round(shock, 3),
        "spindle_rpm": round(rpm, 3),
        "coolant_flow": round(coolant, 3),
        "motor_current": round(current, 3),
        "bearing_vibration": round(vib, 3),
        "bearing_temp": round(temp, 3),
        "oil_opacity_index": round(opacity, 3),
        "failure_risk": round(risk, 4),
    }


def generate_smart_manufacturing(n_steps: int = 240, seed: int = 42) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    timestamps = _build_timestamps(n_steps, step_minutes=10)
    prev = {
        "ambient_temp": 25.0,
        "load_shock_event": 0.0,
        "spindle_rpm": 2100.0,
        "coolant_flow": 12.0,
        "motor_current": 16.0,
        "bearing_vibration": 3.0,
        "bearing_temp": 55.0,
        "oil_opacity_index": 52.0,
        "failure_risk": 0.14,
    }
    records: List[Dict[str, float]] = []
    for t in range(n_steps):
        row = _step_smart_manufacturing(prev, t, rng)
        records.append(row)
        prev = row

    events = [
        EventRecord(
            step=150,
            timestamp=timestamps[150],
            event_type="regime_shift",
            variable="load_shock_event",
            magnitude=1.0,
            description="Heavy cutting load regime started alongside coolant pump degradation.",
        ),
        EventRecord(
            step=175,
            timestamp=timestamps[175],
            event_type="thermal_alarm",
            variable="failure_risk",
            magnitude=1.0,
            description="Bearing failure risk exceeded 0.25 safety limit.",
        ),
    ]

    return DatasetBundle(
        scenario_id="smart_manufacturing",
        name="Industrial Thermal-Vibration Bearing Twin",
        domain="Smart Manufacturing / Predictive Maintenance",
        description=(
            "Nonlinear CNC spindle thermal-vibration twin. High lubricant opacity is a downstream symptom of bearing heat, "
            "while boosting coolant_flow provides the lowest-cost mitigation."
        ),
        origin="synthetic_ground_truth",
        source_citation="Controlled Nonlinear Temporal SCM Benchmark (Smart Manufacturing Twin, seed=42)",
        target_variable="failure_risk",
        target_threshold=0.25,
        target_direction="below",
        timestamps=timestamps,
        records=records,
        events=events,
        variables=_smart_manufacturing_variables(),
        ground_truth_edges=MANUFACTURING_GROUND_TRUTH_EDGES,
    )


def rollout_ground_truth_intervention(
    scenario_id: str,
    records: List[Dict[str, float]],
    anchor_step: int,
    horizon: int,
    interventions: Dict[str, float],
    seed: int = 123,
) -> List[Dict[str, float]]:
    """Exact ground-truth do-calculus simulator used only for offline benchmark verification."""
    rng = np.random.default_rng(seed)
    prev = dict(records[max(0, anchor_step - 1)])
    step_fn = _step_cloud_cascade if scenario_id == "cloud_cascade" else _step_smart_manufacturing
    out: List[Dict[str, float]] = []
    for h in range(horizon):
        t = anchor_step + h
        row = step_fn(prev, t, rng, overrides=interventions)
        out.append(row)
        prev = row
    return out
