# CausalTwin — Temporal Causal Discovery, Counterfactual Simulation & Minimal Intervention AI

**Smart India AI Challenge — Problem Statement `SNH-AI-01`**

> **Traditional ML predicts *what* will fail. CausalTwin discovers *why* it is failing, simulates `do(X = x)` interventions, and prescribes the *smallest effective intervention* to stop failure.**

---

## Key Features

- **Time-Series & Event Ingestion:** Synchronizes multivariate operational telemetry with discrete system events (`deploy_event`, `load_shock_event`, demand spikes) and supports live custom CSV uploads (`/api/upload-csv`).
- **Hybrid Temporal Causal Discovery (`causal_discovery.py`):** Combines VAR Ridge residualization, **DirectLiNGAM** non-Gaussian entropy asymmetry, `LassoCV` + OLS $t$-test pruning, and circular block-bootstrap edge confidence scoring.
- **Correlation vs. Causation Proof Layer (`attribution.py`):** Exposes confounded *Spurious Correlation Traps* (e.g., `cache_eviction_rate` $r=0.84$ with `p99_latency` yet zero causal effect) and ranks root causes by counterfactual path contribution.
- **Structural Causal Twin (`scm.py`):** Automatically selects between `LinearRidge` and `HistGradientBoosting` per DAG node via chronological validation split, preserving abducted residuals.
- **Conformal `do`-Calculus Simulator (`simulator.py`):** Performs true **graph surgery** (severing incoming edges to intervened variables) and rolls forward multi-step counterfactual trajectories with 80% Monte Carlo residual intervals.
- **Minimal Effective Intervention Solver (`optimizer.py`):** Solves cost-weighted L1 constrained optimization over actionable causal ancestors to find single-lever and sparse multi-lever fixes.
- **Interactive Dashboard (`frontend/`):** React + TypeScript + Tailwind dark-mode product UI with interactive SVG Causal DAG, correlation heatmap toggle, live `do(X)` sliders, and a reproducible Benchmark Lab.

---

## System Architecture

```
Multivariate Time-Series + Events
   │
   ▼
[1] VAR Residualization + DirectLiNGAM Orientation + Block Bootstrap  ──► Discovered Causal DAG + Spurious Alerts
   │
   ▼
[2] Per-Node Structural Causal Model (Ridge vs HistGradientBoosting)   ──► Abducted Residuals & Val R²/MAE
   │
   ├──► [3] Pearl do-Calculus Graph Surgery Simulator (80% Conformal CI)
   ├──► [4] Cost-Weighted Minimal Effective Intervention Optimizer
   └──► [5] Root-Cause Path Attribution vs. Observational Correlation
```

---

## Technology Stack

- **Backend & AI Engine:** Python 3.12, NumPy, SciPy, Pandas, Scikit-learn, NetworkX, Statsmodels, FastAPI, Pydantic, Uvicorn
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Lucide Icons
- **Deployment:** Docker (`Dockerfile`), Render (`render.yaml`), local PowerShell/Bash runners (`start_local.ps1`, `start_local.sh`)

---

## Local Installation & Execution

### Prerequisites
- Python 3.11+
- Node.js 18+ and npm

### 1. Clone & Install
```bash
git clone https://github.com/ayushmittal897/CausalTwin-SNH-AI-01.git
cd CausalTwin-SNH-AI-01

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Fetch Real Public Dataset (Optional — processed window is included)
```bash
python scripts/download_real_dataset.py
```

### 3. Build Frontend & Launch Application
```bash
cd frontend
npm install
npm run build
cd ..

uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser.
*(On Windows, you can simply run `.\start_local.ps1`.)*

---

## Datasets

| Scenario | Origin | Size | Target |
|---|---|---|---|
| **Cloud Microservice Latency Cascade** (`cloud_cascade`) | Controlled Temporal SCM Benchmark | 240 steps x 8 vars | `p99_latency <= 140 ms` |
| **Industrial Thermal-Vibration Twin** (`smart_manufacturing`) | Controlled Nonlinear Physical SCM | 240 steps x 9 vars | `failure_risk <= 0.25` |
| **UCI Smart Building Energy Telemetry** (`uci_building_energy`) | Real Public Dataset ([UCI ID 374](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction), Candanedo et al., 2017) | 960 steps x 8 vars | `Appliances <= 110 Wh` |

---

## Testing & Measured Results

Run automated unit, dataset, engine, and API integration tests:
```bash
python -m pytest -v
```
**Measured Test Status:** `10 / 10 passed` (`tests/test_api.py`, `tests/test_causal_discovery.py`, `tests/test_datasets.py`, `tests/test_optimizer.py`, `tests/test_scm_and_do_calculus.py`).

Run reproducible benchmarks and baseline comparisons:
```bash
python scripts/run_benchmarks.py
```

| Benchmark | Method | F1 Score | SHD ↓ | Intervention MAE vs Obs. ML |
|---|---|---:|---:|---|
| **Cloud Cascade** | **CausalTwin** | **0.900** | **2** | **14.40 ms** vs 73.03 ms (**-80.3%**) |
| Cloud Cascade | Ablation (No Bootstrap) | 0.640 | 9 | — |
| Cloud Cascade | Granger-Only Baseline | 0.316 | 26 | — |
| Cloud Cascade | Correlation-Only Baseline | 0.133 | 26 | — |
| **Smart Manufacturing** | **CausalTwin** | **0.769** | **6** | **0.105** vs 0.215 (**-51.4%**) |
| Smart Manufacturing | Ablation (No Bootstrap) | 0.643 | 10 | — |
| Smart Manufacturing | Granger-Only Baseline | 0.367 | 31 | — |
| Smart Manufacturing | Correlation-Only Baseline | 0.211 | 30 | — |

---

## Cloud Deployment

Includes production-ready [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml) (free-tier Docker web service with `/api/health` check). Both the FastAPI backend and static React SPA run on a single `$PORT`.

---

## Limitations

- Contemporaneous lag-0 orientation assumes linear non-Gaussian additive innovations (DirectLiNGAM); strongly non-monotonic lag-0 feedback loops can introduce residual false edges.
- Nonlinear tree mechanisms (`HistGradientBoosting`) plateau when extrapolating interventions far outside the observed training domain.
- Real building telemetry (`uci_building_energy`) exhibits unobserved human occupancy noise, limiting single-lever intervention certainty.
