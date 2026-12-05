# Challenge Comparison Matrix — Top Contenders & Weighted Rankings

## 1. Weighted Score Ranking (All Five Challenges)

| Rank | Challenge ID | Name | Innovation (20%) | Feasibility (20%) | Tech Depth (15%) | Demo Quality (15%) | Differentiation (15%) | Impact & Appeal (15%) | **Weighted Total** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **SNH-AI-01** | **CausalTwin** | **9.2** | **9.0** | **9.4** | **9.5** | **9.2** | **9.0** | **9.21** |
| **2** | **SNH-AI-04** | **SenseFusion** | 8.6 | 7.8 | 8.8 | 8.4 | 8.5 | 8.5 | **8.41** |
| 3 | SNH-AI-05 | TrustChain AI | 8.2 | 8.2 | 8.0 | 8.0 | 7.8 | 8.4 | **8.11** |
| 4 | SNH-AI-03 | MemoryMesh | 8.3 | 8.0 | 8.0 | 7.8 | 8.0 | 8.0 | **8.03** |
| 5 | SNH-AI-02 | NeuroRoute | 7.4 | 7.5 | 7.8 | 7.6 | 7.0 | 7.8 | **7.51** |

---

## 2. Deep-Dive Comparison of Top Two Contenders

### Literature & Open-Source Landscape

| Dimension | SNH-AI-01 — CausalTwin | SNH-AI-04 — SenseFusion |
|---|---|---|
| **Core Research Foundations** | Pearl's Structural Causal Models (SCM) & `do`-calculus; Hyvärinen & Shimizu (VAR-LiNGAM); Runge et al. (PCMCI / Tigramite); Budhathoki et al. (Causal Root Cause Analysis, DoWhy/Amazon) | Multimodal Variational Autoencoders (MVAE/MMVAE); Evidential Deep Learning & Discounted Belief Fusion (AISTATS); Conformalized Quantile Regression / Risk-Controlling Prediction Sets |
| **Open-Source Benchmarks** | `py-why/dowhy`, `jakobrunge/tigramite`, `cdt15/lingam` | `bezirganyan/DBF_uncertainty`, `aangelopoulos/im2im-uq`, `midas-tum/recon_uncertainty` |
| **Common Hackathon Pitfalls** | Confusing Pearson correlation or SHAP feature importance with causal direction; failing to separate observational prediction from `do(X=v)` graph surgery; no intervention optimizer | Simple mean/KNN imputation without cross-modal correlation; failing to distinguish aleatoric vs. epistemic uncertainty; lacking true sensor drift recalibration |
| **Opportunity for Differentiation** | Unify **Hybrid Temporal Causal Discovery (Granger-Lasso + VAR-LiNGAM asymmetry + Bootstrap confidence)** + **Nonlinear Structural Twin** + **Constrained Minimal-Intervention Solver** + **Live Correlation-vs-Causation Counterfactual Proof** | Unify **Masked Cross-Modal Transformer/MLP Autoencoder** + **Conformal Epistemic Uncertainty** + **Online Kalman Drift Recalibration** across 3+ modalities |
| **4–6 Hour Execution Risk** | **Low:** Fast deterministic training/discovery on CPU (<5s per scenario); clear ground-truth synthetic SCMs + real public industrial/energy time-series datasets | **Moderate:** 3-modality alignment, neural model training convergence, drift injection calibration, and multi-channel UI visualization carry tighter time risk |

---

## 3. Simulated Technical Judge Review

### Judge Perspective A — ML Research Scientist
- *"For CausalTwin, if the team actually implements Structural Causal Models with graph surgery (`do`-calculus), separates confounded correlations from causal paths, and reports Structural Hamming Distance (SHD) and Intervention MAE against correlation/predictive baselines, that is genuinely publishable engineering."*
- *"For SenseFusion, we will scrutinize whether uncertainty actually spikes out-of-distribution/during sensor dropout and whether the 3 modalities are genuinely heterogeneous."*

### Judge Perspective B — Systems & Product Architect
- *"CausalTwin gives an unforgettable live demo: click a failing node, inspect why correlation-based AI blamed the wrong metric, drag an intervention slider or click 'Find Minimal Effective Fix', and watch the downstream trajectory recover with calibrated confidence bounds."*

### Judge Perspective C — Practical Feasibility Auditor
- *"With 4–6 hours and a single developer on a 6 GB RTX 4050 laptop using only free/open-source tooling, CausalTwin guarantees a deep, fast, rock-solid AI core with zero brittle external API dependencies and clean reproducible benchmarks."*

**Verdict:** **SNH-AI-01 (CausalTwin)** wins both on weighted score (**9.21 vs 8.41**) and risk-adjusted competitive ceiling within the 4–6 hour sprint.
