# CausalTwin (SNH-AI-01) — Comprehensive Technical Report

## 1. Executive Summary & Problem Definition

Traditional machine learning and time-series forecasting models excel at **observational prediction** ($P(Y \mid X)$) but fail under **system intervention** ($P(Y \mid \text{do}(X = x))$). When an unseen confounder $Z$ drives both a visible symptom $S$ and an outcome $Y$, correlation-based root-cause analyzers and SHAP feature attributions falsely prescribe modifying $S$, wasting operational cost while failing to resolve the failure.

**CausalTwin** addresses **SNH-AI-01** by building an end-to-end **Temporal Structural Causal Digital Twin** that:
1. Ingests multivariate time-series streams alongside discrete operational/fault events.
2. Discovers a strictly acyclic contemporaneous + lagged causal graph while exposing spurious correlations.
3. Fits per-node structural causal equations with automatic linear/nonlinear model selection and residual abduction.
4. Performs true Pearl **`do`-calculus graph surgery** to simulate counterfactual interventions with calibrated uncertainty intervals.
5. Solves a cost-weighted constrained optimization problem to prescribe the **smallest effective intervention** over actionable causal ancestors.

---

## 2. Mathematical Methodology

### 2.1 Temporal Causal Discovery (`causal_discovery.py`)
Given standardized multivariate observations $\mathbf{X}_t \in \mathbb{R}^d$ over $t = 1, \dots, T$ and maximum lag $L$:

1. **VAR Residualization:** To separate lagged temporal persistence from instantaneous mechanisms, we first fit a Ridge-regularized Vector Autoregressive model:
   $$\hat{\mathbf{X}}_t = \sum_{\ell=1}^{L} A_\ell \mathbf{X}_{t-\ell}, \qquad \mathbf{E}_t = \mathbf{X}_t - \hat{\mathbf{X}}_t$$
2. **DirectLiNGAM Non-Gaussian Orientation:** Under non-Gaussian independent innovations, linear structural models break Markov equivalence. Using Hyvärinen's maximum-entropy approximation of differential entropy $H(u) = \frac{1}{2}\ln(2\pi e) - J(u)$, where negentropy $J(u)$ is approximated via non-polynomial contrast functions $\ln\cosh(z)$ and $z e^{-z^2/2}$, we iteratively select the variable $x_j$ minimizing residual mutual dependence $M(x_j)$ with OLS residuals $r_i^{(j)} = x_i - \frac{\text{cov}(x_i, x_j)}{\text{var}(x_j)} x_j$, yielding a strict topological ordering $\pi$ (with optional sink constraint on the designated SLA target outcome at lag 0).
3. **Sparse Structural Pruning:** For each node $i$, candidate parents consist of contemporaneous predecessors $\{k : \pi(k) < \pi(i)\}$ (guaranteeing lag-0 acyclicity) and all lagged variables $k(t-\ell)$ for $\ell \in [1, L]$. `LassoCV` screens sparse predictors while retaining autoregressive self-lags $i(t-\ell)$ to control for serial correlation; an OLS $t$-test with ridge stabilization retains edges satisfying $|w| \ge w_{\min}$ and $p \le \alpha$.
4. **Circular Block-Bootstrap Stability:** We draw $B=16$ circular block-bootstrap resamples of the lagged design matrix and compute empirical edge confidence $c_{u \to v} \in [0, 1]$.
5. **Spurious Correlation Detector:** Any pair $(A, B)$ with $|\rho(A, B)| \ge 0.38$ and **no directed path** in either direction ($A \not\leadsto B$ and $B \not\leadsto A$) is flagged as a spurious correlation, with common DAG ancestors $\text{Anc}(A) \cap \text{Anc}(B)$ reported as confounders.

### 2.2 Structural Causal Model & Residual Abduction (`scm.py`)
For each node $i$ in topological order $\pi$, we fit structural mechanism:
$$X_i(t) = f_i(\text{Pa}_0(X_i)(t), \text{Pa}_{\ge 1}(X_i)(t-1..L), X_i(t-1)) + \epsilon_i(t)$$
Both `Ridge(alpha=1.0)` and `HistGradientBoostingRegressor(max_depth=3, max_iter=40)` are evaluated on a chronological 75%/25% train/validation split; the nonlinear estimator is chosen only when validation $R^2 > 0.25$ and improves over linear Ridge by $\Delta R^2 > 0.035$ with lower MAE. Empirical residuals $\hat{\epsilon}_i(t) = X_i(t) - \hat{f}_i(\cdot)$ are retained for abduction-action-prediction counterfactuals and bootstrap uncertainty sampling.

### 2.3 Pearl `do`-Calculus Simulation & Conformal Intervals (`simulator.py`)
Given an intervention set $\mathcal{I} = \{\text{do}(X_v = v^*)\}$ active from step $h_0$:
- **Graph Surgery:** Incoming structural equations for every $v \in \mathcal{I}$ are severed and clamped to $v^*$.
- **Abduction-Action-Prediction Rollout:** Over $h = 0, \dots, H-1$, nodes are evaluated in topological order using abducted residuals $\hat{\epsilon}_i(t)$ when historical data exists.
- **Vectorized Monte Carlo Conformal Uncertainty:** $M=40$ particle trajectories are rolled forward in parallel by resampling empirical held-out residuals $\tilde{\epsilon}_i \sim \hat{\mathcal{E}}_i$, producing 10th–90th percentile (80% nominal) uncertainty envelopes around the counterfactual trajectory.

### 2.4 Minimal Effective Intervention Optimizer (`optimizer.py`)
To satisfy a target constraint $Y_T \le \tau$ (or $\ge \tau$) while minimizing operational disruption:
- Restricts search exclusively to **actionable causal ancestors** of $Y$ in the discovered DAG ($\{u \in \text{Anc}(Y) : \text{actionable}(u) = \text{True}\}$).
- **Single-Lever Exact Search:** Sweeps normalized grids sorted by $|\Delta u|$ from current operating state $u_0$, followed by 8-step binary refinement (targeting a 5% safety buffer when feasible).
- **Sparse Multi-Lever Optimization:** Uses bounded Powell optimization minimizing:
  $$\mathcal{L}(\mathbf{u}) = 25 \left(\frac{\text{viol}(\hat{Y}(\mathbf{u}))}{\max(1, |\tau|)}\right)^2 + 12 \frac{\text{viol}(\hat{Y}(\mathbf{u}))}{\max(1, |\tau|)} + \sum_k c_k \frac{|u_k - u_{k,0}|}{u_{k,\max} - u_{k,\min}}$$
  Candidates are ranked first by constraint feasibility and second by minimum `total_normalized_cost`.

---

## 3. Hybrid Dataset Strategy & Provenance

| Scenario ID | Origin | Steps x Vars | Target & Constraint | Scientific Purpose |
|---|---|---:|---|---|
| `cloud_cascade` | Controlled Ground-Truth SCM (`synthetic.py`, seed=42) | 240 x 8 | `p99_latency <= 140 ms` | Demonstrates common confounder (`traffic_surge` $\to$ `cache_eviction_rate` & `p99_latency`), deployment event (`deploy_event`), and lock contention (`worker_threads`, `db_pool_size`). |
| `smart_manufacturing` | Controlled Nonlinear Physical SCM (`synthetic.py`, seed=42) | 240 x 9 | `failure_risk <= 0.25` | Demonstrates nonlinear sigmoid failure risk, thermal cooling (`coolant_flow`), mechanical shocks, and downstream symptom (`oil_opacity_index`). |
| `uci_building_energy` | Real Public Dataset (UCI ML Repository ID 374, Candanedo et al., 2017; SHA256 `2820bf712ad0275c...`) | 960 x 8 (10-min intervals) | `Appliances <= 110 Wh` | Real building energy telemetry separating weather (`T_out`, `RH_out`, `Windspeed`, `Press_mm_hg`) from actionable zone setpoints and lighting (`lights`). |
| `custom_*` | User CSV Upload (`/api/upload-csv`) | >=30 x >=3 | User-defined | Generalizes CausalTwin live to any multivariate operational CSV. |

---

## 4. Implementation & Technology Stack

- **AI Engine & Backend:** Python 3.12, NumPy 2.5, SciPy 1.18, Pandas 3.1, Scikit-learn 1.9, NetworkX 3.7, Statsmodels 0.15, FastAPI 0.165, Pydantic 2.14, Uvicorn.
- **Frontend Dashboard:** React 19, TypeScript 5.7, Vite 6.4, Tailwind CSS 4.0, Lucide Icons, custom interactive SVG DAG & multi-horizon counterfactual trajectory visualizations.
- **Deployment:** Single-container Docker (`Dockerfile`), Render blueprint (`render.yaml`), and cross-platform local startup scripts (`start_local.ps1`, `start_local.sh`).

---

## 5. Limitations & Future Work

1. **Linear Contemporaneous LiNGAM Assumption:** DirectLiNGAM relies on linear innovation projections for lag-0 ordering; highly non-monotonic or cyclic contemporaneous feedback loops can reduce edge precision (observed F1 `0.769` on nonlinear `smart_manufacturing` vs `0.900` on `cloud_cascade`). Kernel/nonlinear additive noise model (ANM) orientation is a clear next step.
2. **Out-of-Distribution Extrapolation:** When `HistGradientBoosting` is chosen for strongly nonlinear nodes, tree leaf predictions plateau outside observed training bounds; hybrid monotonic/parametric neural SCMs would improve extreme extrapolation.
3. **Weak Signal-to-Noise in Real Telemetry:** In 10-minute building energy data (`uci_building_energy`), appliance spikes are heavily driven by unobserved human occupancy, leaving `lights -> Appliances` as the dominant sparse causal link while thermal variables exhibit high autocorrelation. Incorporating exogenous calendar/occupancy features improves real-world recall.
