# Final Challenge Selection — SNH-AI-01: CausalTwin

## 1. Selected Challenge
- **Challenge ID:** `SNH-AI-01`
- **Official Title:** **CausalTwin**
- **Weighted Evaluation Score:** **9.21 / 10** (Rank #1 of 5)

---

## 2. Why CausalTwin Was Selected

1. **Highest Composite Competitive Score (9.21/10):** Ranked #1 across innovation, technical depth, demonstration quality, differentiation, and execution feasibility.
2. **Mathematically Rigorous & Self-Contained Core:** Temporal causal discovery, non-Gaussian orientation, structural causal equations, `do`-calculus graph surgery, and constrained optimization run rapidly and deterministically on local hardware with zero paid APIs.
3. **Unambiguous Proof of Differentiation:** Directly exposes and solves the central failure mode of conventional ML—mistaking spurious correlation (e.g., common confounders) for actionable root causes—through side-by-side causal vs. correlation analysis and ground-truth intervention benchmarks.
4. **Superior Live Judge Experience:** Enables judges to interactively inspect the discovered causal graph, test counterfactual `do(X=x)` interventions on live time-series trajectories, and observe the minimal-cost intervention solver prevent cascading failures.

---

## 3. Why the Other Four Challenges Were Not Selected

- **SNH-AI-04 — SenseFusion (8.41/10, Rank #2):** Strongest runner-up, but coordinating, aligning, training, and calibrating 3+ heterogeneous sensor modalities plus online drift recalibration and conformal uncertainty within 4–6 hours introduces higher data-wrangling and neural convergence risk for a solo build.
- **SNH-AI-05 — TrustChain AI (8.11/10, Rank #3):** Heavily dependent on open-ended multi-source text/evidence synthesis; without paid frontier LLMs on a 6 GB VRAM laptop, reasoning quality is harder to push past standard RAG + NLI pipelines.
- **SNH-AI-03 — MemoryMesh (8.03/10, Rank #4):** Compelling temporal knowledge graph concept, but less visually kinetic for live demonstration and more sensitive to NLP claim-extraction noise on local models.
- **SNH-AI-02 — NeuroRoute (7.51/10, Rank #5):** Local 6 GB VRAM constraints severely limit running diverse small/medium/large model tiers simultaneously without paid APIs, limiting the magnitude of demonstrable cost-vs-accuracy Pareto gains.

---

## 4. What Makes Our Proposed Solution Different

Conventional monitoring or "AI Digital Twin" tools rely on correlation matrices, Granger-only heatmaps, or black-box XGBoost/LSTM forecasts with SHAP attribution. Those fail under intervention because **SHAP explains observational correlation, not `P(Y | do(X))`**.

Our **CausalTwin** system introduces a 5-stage **Hybrid Temporal Structural Causal Twin**:
1. **Multimodal Time-Series & Event Ingestion:** Unifies continuous telemetry streams with discrete operational events (deployments, setpoint shifts, faults) into lag-aligned causal windows.
2. **Two-Stage Hybrid Causal Discovery + Orientation:**
   - Prunes spurious/indirect edges via regularized temporal partial correlation & Granger-Lasso screening.
   - Breaks Markov equivalence classes using **non-Gaussian residual asymmetry (VAR-LiNGAM / skewness-kurtosis causal ordering)** combined with temporal precedence.
   - Computes **bootstrap edge confidence** and **correlation-vs-causation divergence diagnostics** (automatically flagging *Spurious Confounded Pairs* vs. *True Causal Drivers*).
3. **Nonlinear Structural Causal Twin (Abduction-Action-Prediction):** Fits structural equations $X_i(t) = f_i(\text{Pa}_i) + \epsilon_i$ (benchmarking Linear Ridge SCM vs. Nonlinear Gradient-Boosted/MLP SCM) and preserves empirical noise residuals for counterfactual rollouts.
4. **Conformal `do`-Calculus What-If Simulator:** Applies true **graph surgery** (severing incoming edges to intervened nodes) and propagates interventions across future horizon steps with calibrated uncertainty intervals.
5. **Constrained Minimal Effective Intervention Solver:** Formulates failure prevention as a sparse, cost-weighted constrained optimization problem over actionable control levers—finding the **smallest intervention** (minimum weighted L1 delta) guaranteed to satisfy target safety/SLA bounds.

---

## 5. What Judges Should Find Impressive

1. **Real Causal Discovery vs. Correlation Trap Demo:** Live side-by-side comparison proving why a correlation/SHAP baseline recommends intervening on a useless symptom node (`cache_eviction_rate`), while CausalTwin identifies the true upstream driver and resolves the failure.
2. **True `do(X=x)` Graph Surgery & Multi-Step Propagation:** Not a static regression—changing an upstream lever dynamically propagates through downstream intermediate mechanisms with time lags and uncertainty bands.
3. **Smallest Effective Intervention Engine:** Instead of guessing aggressive changes, CausalTwin computes the exact minimum delta (e.g., `-14.2% concurrency` rather than `-40%` or an irrelevant lever) with cost-benefit trade-off ranking.
4. **Quantitative Scientific Validation:** Reproducible benchmarks comparing CausalTwin against Correlation-Only, Granger-Only, and Predictive-SHAP baselines on both **real public datasets** and **ground-truth dynamical SCM suites** (Structural Hamming Distance, Edge F1, Interventional MAE, and Mitigation Success Rate).

---

## 6. What Can Actually Be Demonstrated End-to-End

1. **Scenario Selector (Real + Synthetic Dynamic Systems):**
   - Cloud Microservice Latency Cascade (with hidden traffic confounder & deployment events).
   - Smart Industrial Thermal-Vibration Twin (nonlinear physical machinery + failure risk).
   - Real-World Public Energy/Environmental Telemetry Dataset (downloaded and preprocessed reproducibly).
   - Custom CSV/JSON Upload (users can upload their own time-series + events!).
2. **Interactive Causal Graph Explorer:** Inspect discovered DAG edges, lag delays, causal effect strength, bootstrap confidence, and toggle between **Causal Graph** and **Correlation Matrix** to inspect spurious links.
3. **Live What-If `do`-Calculus Simulator:** Adjust any actionable node's intervention value & timing, execute graph surgery, and view observed vs. counterfactual trajectories with 80%/95% uncertainty bands.
4. **Minimal Intervention Recommender:** One-click optimization to satisfy any target SLA/threshold, displaying single-lever vs. sparse multi-lever prescriptions, causal path explanations, and counterfactual verification.
5. **Ablation & Benchmark Lab:** Live view of measured CausalTwin vs. baseline metrics (SHD, F1, Intervention MAE, Mitigation Cost) and confidence calibration.
