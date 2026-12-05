# CausalTwin (SNH-AI-01) — Architecture Diagrams

## 1. High-Level System Architecture

```mermaid
flowchart LR
    U["User / SRE / Operator Browser"] -->|"HTTP / JSON & SPA"| FE["React + TypeScript + Tailwind Dashboard"]
    FE -->|"/api/scenarios, /api/simulate, /api/optimize"| API["FastAPI REST Gateway"]
    API --> SVC["CausalTwinService (Cache & Telemetry Logs)"]
    SVC --> ING["Data Ingestion & Event Alignment"]
    ING --> DISC["Hybrid Causal Discovery Engine (VAR + DirectLiNGAM + Bootstrap)"]
    DISC --> SCM["Structural Causal Model Learner (Ridge vs HistGradientBoosting)"]
    SCM --> SIM["Counterfactual do-Calculus Simulator (Graph Surgery + 80% CI)"]
    SCM --> OPT["Minimal Effective Intervention Solver (Cost-Weighted L1)"]
    DISC --> RCA["Root-Cause Attribution & Spurious Trap Detector"]
    ING --> DATA[("Synthetic SCM Benchmarks + UCI Real Telemetry + Custom CSV")]
```

---

## 2. Component Diagram

```mermaid
flowchart TD
    subgraph Frontend ["frontend/src"]
        APP["App.tsx (State & Scenario Router)"]
        DAG["CausalGraphCanvas.tsx (SVG DAG & Corr Matrix)"]
        TRAJ["TimeSeriesTwinChart.tsx (Trajectories & 80% CI)"]
        LAB["InterventionLab.tsx (Sliders & Prescriptions)"]
        TRAP["CorrelationTrapPanel.tsx (Root Cause vs Corr)"]
        BENCH["BenchmarkSuitePanel.tsx (Metrics & Logs)"]
        UP["CustomUploadModal.tsx (CSV Upload)"]
        APP --> DAG & TRAJ & LAB & TRAP & BENCH & UP
    end

    subgraph Backend ["backend/"]
        MAIN["main.py (FastAPI + Static SPA)"]
        SRV["service.py (Scenario Cache & Log Buffer)"]
        MAIN --> SRV
    end

    subgraph CoreAI ["causal_twin/"]
        D["datasets/ (synthetic.py, real_data.py, loader.py)"]
        E1["engine/causal_discovery.py"]
        E2["engine/scm.py"]
        E3["engine/simulator.py"]
        E4["engine/optimizer.py"]
        E5["engine/attribution.py"]
        E6["engine/baselines.py"]
        EV["evaluation/benchmarks.py"]
    end

    Frontend -->|REST API| Backend
    SRV --> D & E1 & E2 & E3 & E4 & E5 & EV
```

---

## 3. Data Flow Diagram

```mermaid
flowchart LR
    RAW["Multivariate Time-Series + Event Log"] --> NORM["Schema Validation & Z-Score Standardization"]
    NORM --> LAG["Lag-Aligned Design Matrix (t, t-1, ..., t-L)"]
    LAG --> VAR["VAR Ridge Residualization -> Innovations E_t"]
    VAR --> LINGAM["DirectLiNGAM Entropy Asymmetry -> Causal Order pi"]
    LINGAM --> LASSO["LassoCV + OLS t-test Pruning -> Directed Edges"]
    LASSO --> BOOT["Circular Block Bootstrap -> Edge Confidences"]
    BOOT --> DAG_OUT["Validated Causal DAG + Spurious Pair Alerts"]
    DAG_OUT --> FIT["75/25 Split SCM Fitting + Residual Abduction"]
    FIT --> TWIN["Interactive Digital Twin State"]
```

---

## 4. AI Processing Pipeline

```mermaid
flowchart TD
    A["Input Bundle (Records, Events, Actionability, Bounds, Costs)"] --> B["Stage 1: VAR Residualization & DirectLiNGAM Orientation"]
    B --> C["Stage 2: Sparse Parent Selection (Lasso + OLS p <= 0.05) + Block Bootstrap"]
    C --> D["Stage 3: Per-Node SCM Selection (LinearRidge vs HistGradientBoosting)"]
    D --> E["Stage 4: Residual Abduction & Conformal Bootstrap Pools"]
    E --> F1["do(X=v) Graph Surgery Rollout"]
    E --> F2["Minimal Intervention Solver (Single + Multi-Lever L1)"]
    E --> F3["Root-Cause Path Attribution vs Pearson Rank"]
```

---

## 5. Minimal Intervention Decision & Reasoning Workflow

```mermaid
flowchart TD
    Q["Target Metric Breaches Threshold at Anchor Step t0"] --> ANC["Extract Directed Causal Ancestors of Target in DAG"]
    ANC --> REJ["Reject High-Correlation Non-Ancestors as Spurious Symptoms"]
    ANC --> MASK["Filter to Actionable Control Levers (actionable=True)"]
    MASK --> S1["1D Grid + Binary Search per Single Lever (with 5% Safety Margin)"]
    MASK --> S2["Constrained Powell Optimizer for Sparse Multi-Lever Effort"]
    S1 & S2 --> MC["Monte Carlo Residual Rollout (80% Conformal Interval)"]
    MC --> RANK["Rank by Feasibility First, Then Minimum Cost-Weighted L1 Delta"]
    RANK --> OUT["Return Prescription + Directed Causal Path + Confidence"]
```
