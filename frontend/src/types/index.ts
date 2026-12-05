export interface VariableSpec {
  name: string;
  label: string;
  unit: string;
  actionable: boolean;
  min_val: number;
  max_val: number;
  intervention_cost: number;
  description: string;
  is_event?: boolean;
}

export interface EventRecord {
  step: number;
  timestamp: string;
  event_type: string;
  variable?: string;
  magnitude: number;
  description: string;
}

export interface DatasetBundle {
  scenario_id: string;
  name: string;
  domain: string;
  description: string;
  origin: "synthetic_ground_truth" | "real_public_dataset" | "custom_upload";
  source_citation: string;
  target_variable: string;
  target_threshold: number;
  target_direction: "below" | "above";
  timestamps: string[];
  records: Record<string, number>[];
  events: EventRecord[];
  variables: VariableSpec[];
  ground_truth_edges?: Array<{ source: string; target: string; lag: number }>;
}

export interface CausalEdge {
  source: string;
  target: string;
  lag: number;
  weight: number;
  abs_weight: number;
  confidence: number;
  p_value: number;
  orientation_method: string;
  pearson_corr: number;
  is_direct: boolean;
}

export interface SpuriousPair {
  var_a: string;
  var_b: string;
  pearson_corr: number;
  direct_causal_effect: number;
  confounders: string[];
  explanation: string;
}

export interface CausalGraphResult {
  nodes: string[];
  edges: CausalEdge[];
  correlation_matrix: Record<string, Record<string, number>>;
  spurious_pairs: SpuriousPair[];
  discovery_runtime_ms: number;
  model_selection_summary: Record<
    string,
    {
      model_type: string;
      val_r2: number;
      val_mae: number;
      residual_std: number;
      n_parents: number;
    }
  >;
}

export interface InterventionSpec {
  variable: string;
  value: number;
  start_step: number;
}

export interface TrajectoryPoint {
  step: number;
  timestamp: string;
  observed_baseline: Record<string, number>;
  counterfactual: Record<string, number>;
  lower_bound: Record<string, number>;
  upper_bound: Record<string, number>;
}

export interface CausalPathAttribution {
  path: string[];
  lags: number[];
  path_effect: number;
  confidence: number;
  explanation: string;
}

export interface SimulationResult {
  scenario_id: string;
  target_variable: string;
  target_threshold: number;
  target_direction: "below" | "above";
  interventions: InterventionSpec[];
  baseline_terminal_target: number;
  counterfactual_terminal_target: number;
  delta_target: number;
  target_satisfied: boolean;
  uncertainty_width_terminal: number;
  trajectory: TrajectoryPoint[];
  causal_paths: CausalPathAttribution[];
  severed_incoming_edges: Array<{ source: string; target: string; lag: number; weight: number }>;
  narrative_summary: string;
  runtime_ms: number;
}

export interface RecommendedIntervention {
  rank: number;
  strategy_type: "single_lever" | "sparse_multi_lever";
  interventions: InterventionSpec[];
  current_values: Record<string, number>;
  deltas: Record<string, number>;
  percent_changes: Record<string, number>;
  total_normalized_cost: number;
  predicted_target: number;
  lower_bound: number;
  upper_bound: number;
  target_satisfied: boolean;
  confidence_probability: number;
  causal_paths: CausalPathAttribution[];
  explanation: string;
}

export interface OptimizationResult {
  scenario_id: string;
  target_variable: string;
  target_threshold: number;
  target_direction: "below" | "above";
  baseline_predicted_target: number;
  already_satisfied: boolean;
  recommendations: RecommendedIntervention[];
  rejected_spurious_levers: Array<{
    variable: string;
    correlation_with_target: number;
    actionable: boolean;
    reason: string;
  }>;
  runtime_ms: number;
}

export interface RootCauseItem {
  variable: string;
  causal_contribution: number;
  correlation_score: number;
  rank_causal: number;
  rank_correlation: number;
  is_spurious_symptom: boolean;
  shortest_path: string[];
  explanation: string;
}

export interface RootCauseResult {
  scenario_id: string;
  anchor_step: number;
  target_variable: string;
  target_value: number;
  root_causes: RootCauseItem[];
  summary: string;
}

export interface ScenarioSummary {
  scenario_id: string;
  name: string;
  domain: string;
  origin: string;
}

export interface ScenarioDetailResponse {
  bundle: DatasetBundle;
  graph: CausalGraphResult;
  default_anchor_step: number;
  root_causes: RootCauseResult;
}

export interface LogEntry {
  timestamp: string;
  level: string;
  scenario_id: string;
  message: string;
}
