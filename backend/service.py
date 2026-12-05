"""Service layer caching discovered causal graphs, SCMs, and execution logs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import Deque, Dict, List, Optional

from causal_twin.config import DEFAULT_ENGINE_CONFIG
from causal_twin.datasets import get_dataset_bundle, list_available_scenarios, parse_custom_csv
from causal_twin.engine import (
    analyze_root_causes,
    discover_causal_graph,
    fit_scm,
    optimize_minimal_intervention,
    simulate_intervention,
)
from causal_twin.engine.scm import StructuralCausalModel
from causal_twin.evaluation.benchmarks import run_full_benchmark_suite
from causal_twin.schemas import (
    CausalGraphResult,
    DatasetBundle,
    OptimizationResult,
    OptimizeInterventionRequest,
    RootCauseResult,
    SimulationRequest,
    SimulationResult,
)

logger = logging.getLogger("causaltwin.service")


@dataclass
class CachedScenario:
    bundle: DatasetBundle
    graph: CausalGraphResult
    scm: StructuralCausalModel


class CausalTwinService:
    def __init__(self) -> None:
        self._cache: Dict[str, CachedScenario] = {}
        self._custom_bundles: Dict[str, DatasetBundle] = {}
        self._benchmark_cache: Optional[Dict] = None
        self._logs: Deque[Dict[str, str]] = deque(maxlen=100)
        self._log("INFO", "CausalTwinService initialized.")

    def _log(self, level: str, message: str, scenario_id: str = "system") -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z"
        self._logs.appendleft({"timestamp": ts, "level": level, "scenario_id": scenario_id, "message": message})
        getattr(logger, level.lower(), logger.info)(f"[{scenario_id}] {message}")

    def get_logs(self) -> List[Dict[str, str]]:
        return list(self._logs)

    def list_scenarios(self) -> List[Dict[str, str]]:
        items = list_available_scenarios()
        for sid, b in self._custom_bundles.items():
            items.append(
                {
                    "scenario_id": sid,
                    "name": b.name,
                    "domain": b.domain,
                    "origin": b.origin,
                }
            )
        return items

    def get_or_build(self, scenario_id: str) -> CachedScenario:
        if scenario_id in self._cache:
            return self._cache[scenario_id]

        bundle = self._custom_bundles.get(scenario_id) or get_dataset_bundle(scenario_id)
        self._log("INFO", f"Ingested {len(bundle.records)} steps x {len(bundle.variables)} variables ({bundle.origin}).", scenario_id)
        graph = discover_causal_graph(bundle, DEFAULT_ENGINE_CONFIG)
        self._log(
            "INFO",
            f"Discovered {len(graph.edges)} causal edges and {len(graph.spurious_pairs)} spurious pair(s) in {graph.discovery_runtime_ms:.1f} ms.",
            scenario_id,
        )
        scm = fit_scm(bundle, graph)
        graph = graph.model_copy(update={"model_selection_summary": scm.summary()})
        self._log("INFO", f"Fitted structural causal equations across {len(scm.topo_order)} topological nodes.", scenario_id)
        cached = CachedScenario(bundle=bundle, graph=graph, scm=scm)
        self._cache[scenario_id] = cached
        return cached

    def register_custom_csv(
        self,
        csv_bytes: bytes,
        name: str,
        target_variable: str,
        target_threshold: float,
        target_direction: str = "below",
        non_actionable_vars: Optional[List[str]] = None,
    ) -> CachedScenario:
        sid = f"custom_{len(self._custom_bundles) + 1}"
        bundle = parse_custom_csv(
            csv_bytes=csv_bytes,
            scenario_id=sid,
            name=name,
            target_variable=target_variable,
            target_threshold=target_threshold,
            target_direction=target_direction,
            non_actionable_vars=non_actionable_vars,
        )
        self._custom_bundles[sid] = bundle
        self._cache.pop(sid, None)
        return self.get_or_build(sid)

    def simulate(self, req: SimulationRequest) -> SimulationResult:
        ctx = self.get_or_build(req.scenario_id)
        res = simulate_intervention(
            bundle=ctx.bundle,
            graph=ctx.graph,
            scm=ctx.scm,
            interventions=req.interventions,
            horizon=req.horizon,
            anchor_step=req.anchor_step,
        )
        iv_desc = ", ".join(f"do({i.variable}={i.value:.2f})" for i in req.interventions) or "baseline"
        self._log(
            "INFO",
            f"Simulated [{iv_desc}] -> {res.target_variable}={res.counterfactual_terminal_target:.2f} (delta {res.delta_target:+.2f}) in {res.runtime_ms:.1f} ms.",
            req.scenario_id,
        )
        return res

    def optimize(self, req: OptimizeInterventionRequest) -> OptimizationResult:
        ctx = self.get_or_build(req.scenario_id)
        res = optimize_minimal_intervention(
            bundle=ctx.bundle,
            graph=ctx.graph,
            scm=ctx.scm,
            target_variable=req.target_variable,
            target_threshold=req.target_threshold,
            target_direction=req.target_direction,
            horizon=req.horizon,
            anchor_step=req.anchor_step,
            max_levers=req.max_levers,
        )
        top_msg = res.recommendations[0].explanation if res.recommendations else "No feasible levers."
        self._log("INFO", f"Minimal intervention solver finished in {res.runtime_ms:.1f} ms: {top_msg}", req.scenario_id)
        return res

    def root_causes(self, scenario_id: str, anchor_step: Optional[int] = None) -> RootCauseResult:
        ctx = self.get_or_build(scenario_id)
        return analyze_root_causes(ctx.bundle, ctx.graph, ctx.scm, anchor_step=anchor_step)

    def get_benchmarks(self, refresh: bool = False) -> Dict:
        if self._benchmark_cache is None or refresh:
            self._log("INFO", "Running full CausalTwin benchmark & baseline suite...")
            self._benchmark_cache = run_full_benchmark_suite()
            self._log("INFO", "Completed benchmark & baseline suite.")
        return self._benchmark_cache


service = CausalTwinService()
