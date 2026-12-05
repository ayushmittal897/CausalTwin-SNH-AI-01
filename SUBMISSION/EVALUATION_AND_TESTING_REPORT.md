# CausalTwin (SNH-AI-01) — Evaluation & Testing Report

**Verification Date:** 6 December 2026  
**Environment:** Windows 11 Pro, Python 3.12.10, Node.js v24.15.0, AMD Ryzen 7 7445HS, 15.2 GB RAM, NVIDIA RTX 4050 (6 GB VRAM)

---

## 1. Automated Software & Integration Test Results (`pytest`)

Command executed: `.\.venv\Scripts\python.exe -m pytest -v`  
Outcome: **10 / 10 tests PASSED (0 failed, 17.49s)**

| Test Suite | Test Case | Status | Scope Verified |
|---|---|---|---|
| `tests/test_api.py` | `test_health_and_scenarios_endpoints` | PASSED | `/api/health` and `/api/scenarios` return valid payloads |
| `tests/test_api.py` | `test_scenario_simulate_optimize_and_404` | PASSED | End-to-end `/api/simulate`, `/api/optimize`, and 404 error handling |
| `tests/test_causal_discovery.py` | `test_cloud_cascade_recovers_true_causal_structure_and_rejects_spurious` | PASSED | True DAG edges recovered, lag-0 acyclicity verified, spurious pairs detected |
| `tests/test_causal_discovery.py` | `test_smart_manufacturing_discovers_thermal_vibration_chain` | PASSED | `coolant_flow -> bearing_temp -> failure_risk` recovered; `oil_opacity_index` rejected |
| `tests/test_datasets.py` | `test_builtin_scenarios_load_cleanly` | PASSED | All 3 built-in datasets load with aligned timestamps and targets |
| `tests/test_datasets.py` | `test_custom_csv_ingestion_and_validation` | PASSED | Custom CSV parsing, actionability masks, and short-file rejection |
| `tests/test_optimizer.py` | `test_optimizer_finds_valid_cost_minimal_intervention` | PASSED | Cost-minimal lever search excludes spurious/exogenous variables |
| `tests/test_optimizer.py` | `test_root_cause_attribution_flags_spurious_symptoms` | PASSED | Root cause ranking isolates `oil_opacity_index` as spurious symptom |
| `tests/test_scm_and_do_calculus.py` | `test_graph_surgery_severs_incoming_edges_and_propagates_effect` | PASSED | `do(X=v)` reduces latency and maintains `lower <= cf <= upper` bounds |
| `tests/test_scm_and_do_calculus.py` | `test_intervening_on_spurious_symptom_has_zero_causal_impact` | PASSED | Intervening on `cache_eviction_rate` produces `|delta| < 1e-3` |

Frontend Production Build Verification (`npm run build` in `frontend/`): **PASSED** (`tsc -b && vite build`, `1597 modules transformed`, built in `4.37s`).

---

## 2. Quantitative Benchmarks & Baseline Comparisons (`artifacts/benchmark_results.json`)

All results below are **directly measured** via `python scripts/run_benchmarks.py`:

### 2.1 Causal Graph Recovery (Ground-Truth SCM Benchmarks)

| Scenario | Method | Precision | Recall | F1 Score | SHD (Lower Better) |
|---|---|---:|---:|---:|---:|
| **Cloud Cascade** | **CausalTwin (Hybrid VAR-LiNGAM + Bootstrap)** | **0.8182** | **1.0000** | **0.9000** | **2** |
| Cloud Cascade | Ablation: No Bootstrap Pruning | 0.5000 | 0.8889 | 0.6400 | 9 |
| Cloud Cascade | Granger-Only Baseline | 0.2069 | 0.6667 | 0.3158 | 26 |
| Cloud Cascade | Correlation-Only Baseline | 0.0952 | 0.2222 | 0.1333 | 26 |
| **Smart Manufacturing** | **CausalTwin (Hybrid VAR-LiNGAM + Bootstrap)** | **0.6667** | **0.9091** | **0.7692** | **6** |
| Smart Manufacturing | Ablation: No Bootstrap Pruning | 0.5294 | 0.8182 | 0.6429 | 10 |
| Smart Manufacturing | Granger-Only Baseline | 0.2368 | 0.8182 | 0.3673 | 31 |
| Smart Manufacturing | Correlation-Only Baseline | 0.1481 | 0.3636 | 0.2105 | 30 |

**Key Findings:**
- Removing bootstrap stability pruning degrades F1 from **0.900 -> 0.640** on Cloud Cascade (SHD worsens 2 -> 9) and **0.769 -> 0.643** on Smart Manufacturing (SHD worsens 6 -> 10).
- Granger-Only and Correlation-Only baselines suffer heavy false positives (SHD 26–31) due to shared confounders and inability to orient contemporaneous mechanisms.

### 2.2 Interventional Accuracy & Uncertainty Calibration (vs. Ground-Truth `do`-Calculus)

| Scenario | CausalTwin Int. MAE | Observational ML Baseline MAE | MAE Error Reduction | Empirical 80% CI Coverage |
|---|---:|---:|---:|---:|
| **Cloud Cascade** | **14.3968 ms** | 73.0335 ms | **80.29%** | **100.0%** |
| **Smart Manufacturing** | **0.1045 risk** | 0.2151 risk | **51.44%** | **75.0%** |

### 2.3 Real Public Dataset Validation (`uci_building_energy`)

- **Dataset:** UCI Appliances Energy Prediction (`960` steps at 10-min intervals, `8` variables).
- **Discovered Causal Driver:** `lights -> Appliances` (`lag=0`, standardized weight `+0.119`, bootstrap confidence `0.625`).
- **Held-Out 25% Target Validation:** `LinearRidge` SCM achieved **$R^2 = 0.7671$**, **$\text{MAE} = 26.51\text{ Wh}$**.
- **Actionable Recommendation:** Turning `lights` from `3.33` to `0.00 Wh` shifts predicted terminal `Appliances` load from **`276.67 Wh`** down to **`136.76 Wh`** (`80% CI: 108.83–297.61 Wh`) at minimal normalized cost `0.050`.

---

## 3. Runtime Latency Measurements

| Scenario | Causal Discovery | Minimal Intervention Solver | Full End-to-End Pipeline |
|---|---:|---:|---:|
| `cloud_cascade` (240 x 8) | 1,138.55 ms | 2,546.07 ms | 4,092.81 ms |
| `smart_manufacturing` (240 x 9) | 841.00 ms | 5,502.16 ms | 6,732.12 ms |
| `uci_building_energy` (960 x 8) | 895.81 ms | 642.52 ms | 1,966.80 ms |

---

## 4. Error Analysis & Known Limitations

1. **Single-Lever Ceiling Under Extreme Simultaneous Shocks:** On `cloud_cascade` during peak traffic + active canary deploy (`350.11 ms` baseline), adjusting `worker_threads` alone to its floor (`16`) brings predicted latency to `145.74 ms` (just short of `140 ms` threshold); rolling back `deploy_event` or combining `db_pool_size` is required to clear the strict `140 ms` threshold, reflected accurately by `target_satisfied: false` on single-lever saturation.
2. **Nonlinear Extrapolation in Smart Manufacturing:** `failure_risk` is modeled via `HistGradientBoosting` ($R^2 = 0.9487$), which cannot extrapolate linearly beyond observed high-coolant states, causing `recommended_action_gt_terminal` (`0.460`) to remain conservative compared to full-range analytical physics.
3. **Observational Real-World Confounding:** In `uci_building_energy`, unmeasured occupancy schedules account for sharp microwave/washer bursts (`residual_std = 56.03 Wh`), explaining why single-lever lighting control reduces predicted peak load substantially (`276.67 -> 136.76 Wh`) without guaranteeing `< 110 Wh` solely via lighting.
