import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  GitBranch,
  Layers,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { api } from "./api/client";
import { BenchmarkSuitePanel } from "./components/BenchmarkSuitePanel";
import { CausalGraphCanvas } from "./components/CausalGraphCanvas";
import { CorrelationTrapPanel } from "./components/CorrelationTrapPanel";
import { CustomUploadModal } from "./components/CustomUploadModal";
import { InterventionLab } from "./components/InterventionLab";
import { TimeSeriesTwinChart } from "./components/TimeSeriesTwinChart";
import type {
  InterventionSpec,
  LogEntry,
  OptimizationResult,
  RecommendedIntervention,
  ScenarioDetailResponse,
  ScenarioSummary,
  SimulationResult,
} from "./types";

type TabId = "twin" | "correlation" | "benchmarks";

export default function App() {
  const [scenarios, setScenarios] = useState<ScenarioSummary[]>([]);
  const [activeScenarioId, setActiveScenarioId] = useState<string>("cloud_cascade");
  const [detail, setDetail] = useState<ScenarioDetailResponse | null>(null);
  const [interventions, setInterventions] = useState<InterventionSpec[]>([]);
  const [simulation, setSimulation] = useState<SimulationResult | null>(null);
  const [optimization, setOptimization] = useState<OptimizationResult | null>(null);
  const [selectedNode, setSelectedNode] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("twin");
  const [loadingScenario, setLoadingScenario] = useState<boolean>(true);
  const [simulating, setSimulating] = useState<boolean>(false);
  const [optimizing, setOptimizing] = useState<boolean>(false);
  const [benchmarks, setBenchmarks] = useState<Record<string, any> | null>(null);
  const [loadingBench, setLoadingBench] = useState<boolean>(false);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState<boolean>(false);

  const refreshLogs = useCallback(async () => {
    try {
      const res = await api.getLogs();
      setLogs(res.logs);
    } catch {
      // ignore non-critical log fetch error
    }
  }, []);

  const loadScenario = useCallback(
    async (sid: string) => {
      setLoadingScenario(true);
      setError(null);
      setInterventions([]);
      setOptimization(null);
      try {
        const res = await api.getScenarioDetail(sid);
        setDetail(res);
        setSelectedNode(res.bundle.target_variable);

        const [simRes, optRes] = await Promise.all([
          api.simulate({
            scenario_id: sid,
            interventions: [],
            horizon: 18,
            anchor_step: res.default_anchor_step,
          }),
          api.optimize({
            scenario_id: sid,
            horizon: 18,
            anchor_step: res.default_anchor_step,
          }),
        ]);
        setSimulation(simRes);
        setOptimization(optRes);
        await refreshLogs();
      } catch (err: any) {
        setError(err?.message || "Failed to load scenario");
      } finally {
        setLoadingScenario(false);
      }
    },
    [refreshLogs]
  );

  useEffect(() => {
    api
      .listScenarios()
      .then((res) => setScenarios(res.scenarios))
      .catch((err) => setError(err?.message || "Backend unreachable"));
    loadScenario("cloud_cascade");
  }, [loadScenario]);

  const runSimulation = useCallback(
    async (nextInterventions: InterventionSpec[]) => {
      if (!detail) return;
      setSimulating(true);
      try {
        const simRes = await api.simulate({
          scenario_id: detail.bundle.scenario_id,
          interventions: nextInterventions,
          horizon: 18,
          anchor_step: detail.default_anchor_step,
        });
        setSimulation(simRes);
        await refreshLogs();
      } catch (err: any) {
        setError(err?.message || "Simulation failed");
      } finally {
        setSimulating(false);
      }
    },
    [detail, refreshLogs]
  );

  const handleInterventionChange = (variable: string, value: number | null) => {
    const next = interventions.filter((iv) => iv.variable !== variable);
    if (value !== null) {
      next.push({ variable, value, start_step: 0 });
    }
    setInterventions(next);
    runSimulation(next);
  };

  const handleReset = () => {
    setInterventions([]);
    runSimulation([]);
  };

  const handleRunOptimizer = async () => {
    if (!detail) return;
    setOptimizing(true);
    try {
      const optRes = await api.optimize({
        scenario_id: detail.bundle.scenario_id,
        horizon: 18,
        anchor_step: detail.default_anchor_step,
      });
      setOptimization(optRes);
      if (optRes.recommendations[0]) {
        const ivs = optRes.recommendations[0].interventions;
        setInterventions(ivs);
        await runSimulation(ivs);
      }
      await refreshLogs();
    } catch (err: any) {
      setError(err?.message || "Optimization failed");
    } finally {
      setOptimizing(false);
    }
  };

  const handleApplyRecommendation = (rec: RecommendedIntervention) => {
    setInterventions(rec.interventions);
    runSimulation(rec.interventions);
  };

  const handleLoadBenchmarks = useCallback(
    async (refresh = false) => {
      setLoadingBench(true);
      try {
        const data = await api.getBenchmarks(refresh);
        setBenchmarks(data);
        await refreshLogs();
      } catch (err: any) {
        setError(err?.message || "Failed to run benchmarks");
      } finally {
        setLoadingBench(false);
      }
    },
    [refreshLogs]
  );

  useEffect(() => {
    if (activeTab === "benchmarks" && !benchmarks && !loadingBench) {
      handleLoadBenchmarks(false);
    }
  }, [activeTab, benchmarks, loadingBench, handleLoadBenchmarks]);

  const handleUploadCsv = async (formData: FormData) => {
    const res = await api.uploadCsv(formData);
    const listRes = await api.listScenarios();
    setScenarios(listRes.scenarios);
    setActiveScenarioId(res.scenario_id);
    setDetail(res);
    setInterventions([]);
    const [simRes, optRes] = await Promise.all([
      api.simulate({ scenario_id: res.scenario_id, interventions: [], horizon: 18, anchor_step: res.default_anchor_step }),
      api.optimize({ scenario_id: res.scenario_id, horizon: 18, anchor_step: res.default_anchor_step }),
    ]);
    setSimulation(simRes);
    setOptimization(optRes);
    await refreshLogs();
  };

  const baselineValues = useMemo(() => {
    if (!detail) return {};
    const anchor = detail.default_anchor_step;
    return detail.bundle.records[Math.min(anchor, detail.bundle.records.length - 1)] ?? {};
  }, [detail]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-500 to-emerald-500 text-slate-950 shadow-lg shadow-cyan-500/20">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">CausalTwin</h1>
                <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">
                  SNH-AI-01
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Temporal Causal Discovery • Counterfactual do-Calculus • Minimal Intervention AI
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={activeScenarioId}
              onChange={(e) => {
                setActiveScenarioId(e.target.value);
                loadScenario(e.target.value);
              }}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-100 outline-none focus:border-cyan-500"
            >
              {scenarios.map((s) => (
                <option key={s.scenario_id} value={s.scenario_id}>
                  {s.name}
                </option>
              ))}
            </select>

            <button
              onClick={() => setUploadOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:bg-slate-800"
            >
              <Upload className="h-3.5 w-3.5 text-cyan-400" />
              Upload CSV
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-4 px-4 py-5">
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            <strong>Error:</strong> {error}
          </div>
        )}

        {/* Scenario Summary KPI Strip */}
        {detail && (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>Dataset Origin</span>
                <Database className="h-3.5 w-3.5 text-cyan-400" />
              </div>
              <div className="mt-1 text-sm font-semibold text-slate-100">{detail.bundle.domain}</div>
              <div className="mt-0.5 truncate text-[11px] text-slate-400" title={detail.bundle.source_citation}>
                {detail.bundle.records.length} steps • {detail.bundle.variables.length} streams
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>Discovered Causal DAG</span>
                <GitBranch className="h-3.5 w-3.5 text-emerald-400" />
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-emerald-300">
                {detail.graph.edges.length} Causal {detail.graph.edges.length === 1 ? "Edge" : "Edges"}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                {detail.graph.spurious_pairs.length} spurious trap(s) isolated
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>Target SLA Status</span>
                <Activity className="h-3.5 w-3.5 text-amber-400" />
              </div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-100">
                {simulation ? simulation.counterfactual_terminal_target.toFixed(2) : "—"} (goal{" "}
                {detail.bundle.target_direction} {detail.bundle.target_threshold})
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Baseline terminal: {simulation ? simulation.baseline_terminal_target.toFixed(2) : "—"}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>Minimal Intervention</span>
                <ShieldCheck className="h-3.5 w-3.5 text-cyan-400" />
              </div>
              <div className="mt-1 truncate text-sm font-semibold text-cyan-300">
                {optimization?.recommendations[0]
                  ? optimization.recommendations[0].interventions
                      .map((iv) => `${iv.variable}=${iv.value.toFixed(1)}`)
                      .join(", ")
                  : "Baseline Compliant"}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                {optimization?.recommendations[0]
                  ? `Cost ${optimization.recommendations[0].total_normalized_cost.toFixed(3)} • Conf ${(
                      optimization.recommendations[0].confidence_probability * 100
                    ).toFixed(0)}%`
                  : "No urgent intervention needed"}
              </div>
            </div>
          </div>
        )}

        {/* Navigation Tabs */}
        <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 pb-2">
          <button
            onClick={() => setActiveTab("twin")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "twin"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            Digital Twin & What-If Simulator
          </button>
          <button
            onClick={() => setActiveTab("correlation")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "correlation"
                ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
            }`}
          >
            <GitBranch className="h-3.5 w-3.5" />
            Correlation vs. Causation & Root Cause
          </button>
          <button
            onClick={() => setActiveTab("benchmarks")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "benchmarks"
                ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5" />
            Benchmark Lab & Execution Logs
          </button>
        </div>

        {loadingScenario ? (
          <div className="flex h-64 items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 text-sm text-slate-400">
            Discovering temporal causal graph & fitting structural equations...
          </div>
        ) : detail ? (
          <>
            {activeTab === "twin" && (
              <div className="space-y-4">
                <div className="grid gap-4 lg:grid-cols-12">
                  <div className="lg:col-span-6">
                    <CausalGraphCanvas
                      bundle={detail.bundle}
                      graph={detail.graph}
                      interventions={interventions}
                      selectedNode={selectedNode}
                      onSelectNode={setSelectedNode}
                    />
                  </div>
                  <div className="lg:col-span-6">
                    <TimeSeriesTwinChart
                      bundle={detail.bundle}
                      simulation={simulation}
                      loading={simulating}
                    />
                  </div>
                </div>

                <InterventionLab
                  bundle={detail.bundle}
                  interventions={interventions}
                  baselineValues={baselineValues}
                  optimization={optimization}
                  optimizing={optimizing}
                  onChangeIntervention={handleInterventionChange}
                  onResetInterventions={handleReset}
                  onRunOptimizer={handleRunOptimizer}
                  onApplyRecommendation={handleApplyRecommendation}
                />
              </div>
            )}

            {activeTab === "correlation" && (
              <CorrelationTrapPanel graph={detail.graph} rootCauses={detail.root_causes} />
            )}

            {activeTab === "benchmarks" && (
              <BenchmarkSuitePanel
                benchmarks={benchmarks}
                loading={loadingBench}
                logs={logs}
                onRefreshBenchmarks={() => handleLoadBenchmarks(true)}
              />
            )}
          </>
        ) : null}
      </main>

      <CustomUploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onSubmit={handleUploadCsv}
      />
    </div>
  );
}
