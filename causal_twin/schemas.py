"""Pydantic schemas shared across the CausalTwin engine and FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class VariableSpec(BaseModel):
    name: str
    label: str
    unit: str = ""
    actionable: bool = True
    min_val: float
    max_val: float
    intervention_cost: float = 1.0  # Cost per normalized unit change
    description: str = ""
    is_event: bool = False


class EventRecord(BaseModel):
    step: int
    timestamp: str
    event_type: str
    variable: Optional[str] = None
    magnitude: float = 1.0
    description: str


class DatasetBundle(BaseModel):
    scenario_id: str
    name: str
    domain: str
    description: str
    origin: Literal["synthetic_ground_truth", "real_public_dataset", "custom_upload"]
    source_citation: str
    target_variable: str
    target_threshold: float
    target_direction: Literal["below", "above"] = "below"
    timestamps: List[str]
    records: List[Dict[str, float]]
    events: List[EventRecord] = Field(default_factory=list)
    variables: List[VariableSpec]
    ground_truth_edges: Optional[List[Dict[str, Any]]] = None


class CausalEdge(BaseModel):
    source: str
    target: str
    lag: int = 0
    weight: float
    abs_weight: float
    confidence: float  # Bootstrap stability [0, 1]
    p_value: float
    orientation_method: str  # "temporal_precedence" | "non_gaussian_lingam"
    pearson_corr: float
    is_direct: bool = True


class SpuriousPair(BaseModel):
    var_a: str
    var_b: str
    pearson_corr: float
    direct_causal_effect: float
    confounders: List[str]
    explanation: str


class CausalGraphResult(BaseModel):
    nodes: List[str]
    edges: List[CausalEdge]
    correlation_matrix: Dict[str, Dict[str, float]]
    spurious_pairs: List[SpuriousPair]
    discovery_runtime_ms: float
    model_selection_summary: Dict[str, Dict[str, Any]]


class InterventionSpec(BaseModel):
    variable: str
    value: float
    start_step: int = 0  # Relative to forecast horizon [0, horizon)


class SimulationRequest(BaseModel):
    scenario_id: str
    interventions: List[InterventionSpec]
    horizon: int = 18
    anchor_step: Optional[int] = None


class TrajectoryPoint(BaseModel):
    step: int
    timestamp: str
    observed_baseline: Dict[str, float]
    counterfactual: Dict[str, float]
    lower_bound: Dict[str, float]
    upper_bound: Dict[str, float]


class CausalPathAttribution(BaseModel):
    path: List[str]
    lags: List[int]
    path_effect: float
    confidence: float
    explanation: str


class SimulationResult(BaseModel):
    scenario_id: str
    target_variable: str
    target_threshold: float
    target_direction: Literal["below", "above"]
    interventions: List[InterventionSpec]
    baseline_terminal_target: float
    counterfactual_terminal_target: float
    delta_target: float
    target_satisfied: bool
    uncertainty_width_terminal: float
    trajectory: List[TrajectoryPoint]
    causal_paths: List[CausalPathAttribution]
    severed_incoming_edges: List[Dict[str, Any]]
    narrative_summary: str
    runtime_ms: float


class OptimizeInterventionRequest(BaseModel):
    scenario_id: str
    target_variable: Optional[str] = None
    target_threshold: Optional[float] = None
    target_direction: Optional[Literal["below", "above"]] = None
    horizon: int = 18
    anchor_step: Optional[int] = None
    max_levers: int = 2


class RecommendedIntervention(BaseModel):
    rank: int
    strategy_type: Literal["single_lever", "sparse_multi_lever"]
    interventions: List[InterventionSpec]
    current_values: Dict[str, float]
    deltas: Dict[str, float]
    percent_changes: Dict[str, float]
    total_normalized_cost: float
    predicted_target: float
    lower_bound: float
    upper_bound: float
    target_satisfied: bool
    confidence_probability: float
    causal_paths: List[CausalPathAttribution]
    explanation: str


class OptimizationResult(BaseModel):
    scenario_id: str
    target_variable: str
    target_threshold: float
    target_direction: Literal["below", "above"]
    baseline_predicted_target: float
    already_satisfied: bool
    recommendations: List[RecommendedIntervention]
    rejected_spurious_levers: List[Dict[str, Any]]
    runtime_ms: float


class RootCauseItem(BaseModel):
    variable: str
    causal_contribution: float
    correlation_score: float
    rank_causal: int
    rank_correlation: int
    is_spurious_symptom: bool
    shortest_path: List[str]
    explanation: str


class RootCauseResult(BaseModel):
    scenario_id: str
    anchor_step: int
    target_variable: str
    target_value: float
    root_causes: List[RootCauseItem]
    summary: str
