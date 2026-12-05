import type {
  InterventionSpec,
  LogEntry,
  OptimizationResult,
  ScenarioDetailResponse,
  ScenarioSummary,
  SimulationResult,
} from "../types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const err = await resp.json();
      if (err?.detail) detail = err.detail;
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  listScenarios: () => requestJson<{ scenarios: ScenarioSummary[] }>("/api/scenarios"),

  getScenarioDetail: (scenarioId: string) =>
    requestJson<ScenarioDetailResponse>(`/api/scenarios/${encodeURIComponent(scenarioId)}`),

  simulate: (payload: {
    scenario_id: string;
    interventions: InterventionSpec[];
    horizon?: number;
    anchor_step?: number;
  }) =>
    requestJson<SimulationResult>("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  optimize: (payload: {
    scenario_id: string;
    target_variable?: string;
    target_threshold?: number;
    target_direction?: "below" | "above";
    horizon?: number;
    anchor_step?: number;
    max_levers?: number;
  }) =>
    requestJson<OptimizationResult>("/api/optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  uploadCsv: async (formData: FormData) => {
    const resp = await fetch("/api/upload-csv", { method: "POST", body: formData });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err?.detail || `Upload failed (${resp.status})`);
    }
    return resp.json() as Promise<ScenarioDetailResponse & { scenario_id: string }>;
  },

  getBenchmarks: (refresh = false) =>
    requestJson<Record<string, any>>(`/api/benchmarks?refresh=${refresh ? "true" : "false"}`),

  getLogs: () => requestJson<{ logs: LogEntry[] }>("/api/logs"),
};
