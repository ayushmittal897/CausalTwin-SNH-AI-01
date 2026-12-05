# CausalTwin (SNH-AI-01) — 5-Minute Demo Video Recording Package

> **Note:** This is a production recording script and storyboard for the live running application at `http://127.0.0.1:8000`. No video file is pre-rendered; follow the recording sequence below using OBS Studio or Windows Game Bar (`Win + Alt + R`).

---

## Recording Checklist (Before Pressing Record)
1. Start the application: `.\start_local.ps1` (or `uvicorn backend.main:app --host 127.0.0.1 --port 8000`).
2. Open `http://127.0.0.1:8000` in Chrome/Edge at 1920x1080, zoom 100%, full-screen browser window.
3. Pre-load `Benchmark Lab` once if desired so cached benchmarks appear instantaneously, then return to `Digital Twin & What-If Simulator` on `Cloud Microservice Latency Cascade`.
4. Set microphone level and record at 30 fps / 1080p.

---

## Scene-by-Scene Storyboard & Narration (Total Duration: 4:45)

| Scene | Time | Screen Action | Exact Narration |
|---|---|---|---|
| **1. Hook & Problem** | `0:00 – 0:40` | Show CausalTwin header + Cloud Microservice Latency Cascade KPI cards (`p99_latency` breaching 140 ms SLA) and Causal DAG. | *"Conventional AI models predict that a system is failing—like our checkout service hitting 350 ms P99 latency—but they confuse correlation with causality. In this Cloud Cascade scenario, cache eviction rate correlates at 0.84 with latency, tempting naive ML to optimize the wrong service. Meet CausalTwin: an end-to-end Temporal Structural Causal Digital Twin built for SNH-AI-01."* |
| **2. Correlation Trap Proof** | `0:40 – 1:30` | Toggle **Correlation Matrix** on the graph card, hover spurious alert, then switch to **Correlation vs. Causation & Root Cause** tab. | *"When we switch to the observational Correlation Matrix, cache eviction lights up strongly. Switching to our Root-Cause Attribution tab proves why: CausalTwin's VAR-LiNGAM and bootstrap discovery engine isolates `cache_eviction_rate` as a Spurious Trap driven by the common `traffic_surge` confounder, while pinpointing `worker_threads -> db_lock_wait -> p99_latency` as the true causal pathway."* |
| **3. Live Graph Surgery & `do(X)` Simulation** | `1:30 – 2:30` | Return to **Digital Twin & What-If Simulator** tab. Enable and drag `worker_threads` slider down from ~55 to 24. Point to the scissors icon on the DAG and severed dashed incoming edges. | *"Now let's test a live `do`-calculus intervention. As I adjust `worker_threads`, notice the scissors icon on the Causal DAG: CausalTwin performs true Pearl graph surgery, severing incoming edges into the intervened node and rolling forward counterfactual trajectories with 80% conformal uncertainty intervals."* |
| **4. Minimal Effective Intervention Solver** | `2:30 – 3:20` | Click **Find Minimal Effective Fix**. Point to ranked Single-Lever vs. Sparse Multi-Lever prescriptions, normalized cost, causal path, and rejected spurious levers. Click **Apply do(X)**. | *"Rather than guessing aggressive adjustments, clicking 'Find Minimal Effective Fix' runs our cost-weighted constrained optimizer over actionable causal ancestors only. It prescribes the smallest cost-effective change, explains the exact causal chain, and explicitly rejects correlated symptoms."* |
| **5. Real Public Dataset & Custom CSV** | `3:20 – 4:05` | Switch scenario dropdown to **UCI Smart Building Energy Telemetry (Real Dataset)**. Briefly click **Upload CSV** button to show custom schema ingestion modal, then close it. | *"CausalTwin isn't limited to synthetic twins. Here it runs live on 960 intervals of real UCI Building Energy telemetry, discovering `lights -> Appliances` (`R²=0.77`) and prescribing minimal lighting reductions to curb peak demand—and any team can upload their own operational CSV directly."* |
| **6. Benchmark Lab & Closing** | `4:05 – 4:45` | Switch to **Benchmark Lab & Execution Logs** tab. Point to F1 (0.90 vs 0.32 Granger / 0.13 Corr), SHD (2 vs 26), 80.3% Intervention MAE reduction, and live backend logs. | *"Finally, our Benchmark Lab validates everything quantitatively: 0.900 DAG F1 and SHD of 2 versus 26 for Granger and Correlation baselines, plus up to 80.3% reduction in interventional prediction error against observational ML—verified by 10/10 automated tests. Thank you."* |
