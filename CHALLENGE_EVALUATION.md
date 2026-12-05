# Challenge Evaluation — Smart India AI Challenge (SNH)

**Evaluation Date:** 6 December 2026  
**Available Development Window:** 4–6 Hours (Single Developer)  
**Target Environment:** Windows 11, Python 3.12, Node.js 24, NVIDIA RTX 4050 (6 GB VRAM), 15.2 GB RAM, Free/Open-Source Stack Only  

---

## 1. Scoring Rubric (Authoritative Weights)

| Criterion | Weight |
|---|---|
| Innovation and originality | 20% |
| Technical feasibility (within 4–6h, solo, open-source) | 20% |
| Technical depth | 15% |
| Demonstration quality | 15% |
| Competitive differentiation | 15% |
| Practical impact and judging appeal | 15% |

---

## 2. Individual Challenge Evaluations

### SNH-AI-01 — CausalTwin
**Problem:** Build an AI system that discovers causal relationships in dynamic systems, distinguishes correlation from causality, simulates interventions, predicts downstream effects, and recommends the smallest effective intervention.

- **Innovation & Originality (9.2 / 10):** Moving from correlation-based anomaly detection ("what will fail") to causal intervention & counterfactual optimization ("why it failed and the minimal fix") addresses one of the highest-value open gaps in AIOps, smart manufacturing, and energy systems. Combining non-Gaussian temporal causal discovery (VAR-LiNGAM + partial correlation pruning), nonlinear structural causal models (SCM), Pearl's `do`-calculus simulation, and cost-constrained minimal-intervention optimization delivers clear algorithmic novelty.
- **Technical Feasibility (9.0 / 10):** Core algorithms rely on NumPy, SciPy, Scikit-learn, NetworkX, and lightweight structural learners that run deterministically in seconds on CPU/GPU without multi-hour pretraining or paid LLM APIs.
- **Technical Depth (9.4 / 10):** Supports formal causal DAG discovery, Markov equivalence breaking via non-Gaussian residual asymmetry, bootstrap edge confidence intervals, abduction-action-prediction counterfactual rollouts, and constrained L1/cost-weighted optimization.
- **Demonstration Quality (9.5 / 10):** Visually compelling live digital twin: interactive causal DAG vs. correlation heatmap ("Spurious Correlation Trap"), live `do(X=v)` intervention sliders with real-time forecasted trajectories and uncertainty bands, and automatic minimal-intervention prescription cards.
- **Competitive Differentiation (9.2 / 10):** Most hackathon submissions conflate correlation/SHAP feature importance with causality or rely on LLM prompt wrappers. True structural causal discovery + `do`-calculus + quantitative SHD/F1/intervention benchmarks stand out immediately to technical judges.
- **Practical Impact & Judging Appeal (9.0 / 10):** Directly applicable to cloud SRE incident mitigation, predictive industrial maintenance, and smart energy grids—saving operational cost by avoiding unnecessary over-corrections.

**Weighted Score:** `0.20(9.2) + 0.20(9.0) + 0.15(9.4) + 0.15(9.5) + 0.15(9.2) + 0.15(9.0) = 9.205 / 10`

---

### SNH-AI-02 — NeuroRoute
**Problem:** Build an adaptive AI inference architecture that dynamically selects computational pathways (complexity estimation, model/tool routing, retrieval selection, confidence estimation, escalation, latency/cost tracking, vs. fixed pipeline).

- **Innovation & Originality (7.4 / 10):** Dynamic routing (similar to RouteLLM / FrugalGPT) is a well-trodden paradigm in 2025–2026.
- **Technical Feasibility (7.5 / 10):** Under strict free/open-source-only constraints on a 6 GB VRAM laptop, running multiple genuinely distinct frontier-tier vs. small-tier local LLMs simultaneously creates severe memory/latency bottlenecks or forces reliance on toy small models where routing gains are less dramatic.
- **Technical Depth (7.8 / 10):** Complexity scoring + calibrated deferral + retrieval gating has solid engineering depth, though less mathematically unified than causal structural models or multimodal uncertainty fusion.
- **Demonstration Quality (7.6 / 10):** Routing telemetry dashboards (cost/latency Pareto curves) are clear, but less visually kinetic than live physical/system counterfactual simulations.
- **Competitive Differentiation (7.0 / 10):** High risk of looking like a rule-based or heuristic router compared to teams with access to paid multi-provider APIs.
- **Practical Impact & Judging Appeal (7.8 / 10):** Strong enterprise LLM Ops relevance, though constrained by local model tier diversity.

**Weighted Score:** `0.20(7.4) + 0.20(7.5) + 0.15(7.8) + 0.15(7.6) + 0.15(7.0) + 0.15(7.8) = 7.510 / 10`

---

### SNH-AI-03 — MemoryMesh
**Problem:** Build a conflict-aware long-term AI memory system (temporal validity, source provenance, contradiction detection, confidence tracking, dependency relationships, context-aware retrieval, historical vs. current state).

- **Innovation & Originality (8.3 / 10):** Temporal belief revision and contradiction-aware memory graphs solve a real pain point in long-horizon AI agents.
- **Technical Feasibility (8.0 / 10):** Can be built using local sentence-transformers + NLI cross-encoders + temporal validity graphs, though open-domain claim extraction without strong LLMs can be brittle on noisy inputs.
- **Technical Depth (8.0 / 10):** Combines bi-temporal intervals (`valid_from`, `valid_to`, `recorded_at`), NLI contradiction scoring, and PageRank/dependency propagation.
- **Demonstration Quality (7.8 / 10):** Timeline + knowledge graph explorer is solid, though requires careful scripted narrative scenarios to shine.
- **Competitive Differentiation (8.0 / 10):** Competitive against Zep/Mem0-style clones if belief-revision math is rigorous, but still adjacent to standard GraphRAG demos.
- **Practical Impact & Judging Appeal (8.0 / 10):** High relevance for enterprise assistants and compliance memory.

**Weighted Score:** `0.20(8.3) + 0.20(8.0) + 0.15(8.0) + 0.15(7.8) + 0.15(8.0) + 0.15(8.0) = 8.030 / 10`

---

### SNH-AI-04 — SenseFusion
**Problem:** Build a multimodal AI system that reconstructs missing sensor information (3+ modalities, missing sensor detection, reliability estimation, adaptive reconstruction, uncertainty quantification, observed vs. inferred separation, recovery & recalibration).

- **Innovation & Originality (8.6 / 10):** Cross-modal imputation with calibrated aleatoric/epistemic uncertainty and online drift recalibration is genuinely cutting-edge in robotics, IoT, and healthcare.
- **Technical Feasibility (7.8 / 10):** Sourcing, synchronizing, and training/evaluating 3+ genuine heterogeneous sensor modalities (e.g., IMU + physiological/audio + environmental) plus drift recalibration and conformal UQ within 4–6 hours carries moderate data-engineering and training-time risk.
- **Technical Depth (8.8 / 10):** Deep multimodal masked autoencoders / evidential fusion / Kalman residual monitors provide strong mathematical rigor.
- **Demonstration Quality (8.4 / 10):** Toggling sensor dropouts live and watching reconstructed waveforms with uncertainty bands and observed-vs-inferred badges is a great demo.
- **Competitive Differentiation (8.5 / 10):** Strong differentiation when true epistemic uncertainty spikes and drift recalibration are verified empirically.
- **Practical Impact & Judging Appeal (8.5 / 10):** Very strong for industrial IoT, autonomous systems, and wearable health monitoring.

**Weighted Score:** `0.20(8.6) + 0.20(7.8) + 0.15(8.8) + 0.15(8.4) + 0.15(8.5) + 0.15(8.5) = 8.410 / 10`

---

### SNH-AI-05 — TrustChain AI
**Problem:** Build a self-auditing AI decision engine (evidence collection, source provenance, conflict detection, confidence estimation, missing-info ID, machine-readable trace, post-decision feedback, error attribution).

- **Innovation & Originality (8.2 / 10):** Closing the loop from decision trace to post-decision outcome feedback and root-cause error attribution is compelling.
- **Technical Feasibility (8.2 / 10):** Feasible with structured decision DAGs + NLI/calibration + attribution scoring, though multi-source evidence synthesis often leans heavily on LLM quality.
- **Technical Depth (8.0 / 10):** Provenance graphs, selective prediction / conformal risk control, and Shapley/component error attribution offer solid rigor.
- **Demonstration Quality (8.0 / 10):** Audit trace inspector + feedback attribution timeline is clean, though visually denser and less immediately intuitive than causal what-if simulation.
- **Competitive Differentiation (7.8 / 10):** Moderate risk of overlap with standard explainable AI / audit logging dashboards.
- **Practical Impact & Judging Appeal (8.4 / 10):** High governance appeal in fintech, healthcare, and legal workflows.

**Weighted Score:** `0.20(8.2) + 0.20(8.2) + 0.15(8.0) + 0.15(8.0) + 0.15(7.8) + 0.15(8.4) = 8.110 / 10`
