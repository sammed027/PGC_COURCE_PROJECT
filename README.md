# Multi-Model GPU Inference with Fair Scheduling

**Course:** PGC | **Institution:** KLE Technological University  
**Team Members:** Chanabasappa Metgud, Jayapal Mukre, Amyogh Loni, Sammed Patil  
**Project Guide:** Shrusti Mam

---

## 1. Project Overview

**Multi-Model GPU Inference with Fair Scheduling** is an end-to-end engineering system that benchmarks how CPU/host scheduling policies govern multi-model neural network inference executed on an integrated Intel Iris Xe GPU using **Intel OpenVINO 2026.x**.

Three deterministic synthetic feed-forward neural networks (**Model A**, **Model B**, and **Model C**) submit inference requests into separate thread-safe queues. Three scheduling algorithms—**First Come First Served (FCFS)**, **Round Robin (RR)**, and **Weighted Round Robin (WRR)**—dispatch queued requests to the OpenVINO inference engine, while real-time instrumentation captures throughput, waiting time, host execution-call duration, queue lengths, request accounting, and Jain's Fairness Index.

> **Important Scope & Measurement Distinction:**
> - **Synthetic Benchmark Models:** Models A, B, and C are deterministic synthetic feed-forward MLPs built with OpenVINO `opset13` (`MatMul`, `Add`, `ReLU`) for scheduling and runtime benchmarking. They are **not** pretrained production AI models and make **no** classification or prediction accuracy claims.
> - **Sequential vs. Concurrent Execution:** The sequential scheduler worker executes one `InferRequest.infer()` call at a time on the host thread and does **not** execute multiple GPU kernels concurrently.
> - **Host-Side Timing:** Measured `execution_call_time` and `AsyncInferQueue` submission-to-callback latency capture host-side call/queue overhead plus device execution, **not** isolated hardware GPU kernel time.

---

## 2. Problem Statement & Motivation

### Problem Statement
When multiple neural network models share a single integrated GPU inference runtime, naive arrival-order scheduling (**FCFS**) permits bursts from an early-arriving model to monopolize execution slots and temporarily starve other models. Conversely, strict equal sharing (**Round Robin**) ignores workload priority requirements when lightweight or latency-sensitive models require higher service rates.

### Motivation
Modern edge and client AI applications increasingly run multiple small-to-medium models concurrently on integrated GPUs (such as Intel Iris Xe Graphics). Understanding the quantitative trade-offs between **throughput**, **waiting-time tail latency**, **equal fairness**, and **weighted priority fairness**—alongside the throughput difference between blocking `InferRequest.infer()` and pipelined `AsyncInferQueue` execution—is essential for predictable multi-tenant AI serving.

---

## 3. Objectives

1. Automatically detect OpenVINO execution devices (`GPU` primary on Intel Iris Xe Graphics, `CPU` fallback when configured or if GPU is unavailable) and explicitly display the active `EXECUTION_DEVICES`.
2. Build three deterministic synthetic OpenVINO MLP models (`Model A`, `Model B`, `Model C`) with strict input dimension validation.
3. Implement a thread-safe per-model request queue manager (`RequestManager`) guaranteeing zero silent request loss and full lifecycle accounting.
4. Implement and compare **FCFS**, **Round Robin**, and **Weighted Round Robin** (default weights `2:1:1`, configurable from the UI).
5. Execute five reproducible experiments (Experiments A–E), export raw and summary CSVs, and verify results across automated Pytest unit and live OpenVINO integration tests.
6. Deliver a dark-themed, multi-section **Streamlit** dashboard, architecture diagrams, academic **DOCX/PDF** report, and **15-slide PPTX** presentation.

---

## 4. Key Features

- **Automatic GPU Detection:** Uses `ov.Core().available_devices` and verifies `compiled_model.get_property("EXECUTION_DEVICES")` (`GPU.0` on Intel Iris Xe Graphics).
- **Thread-Safe Request Accounting:** Atomic `RLock` + `Condition`-guarded queues track `PENDING → DISPATCHED → RUNNING → COMPLETED / FAILED` with conservation checks (`submitted == completed + failed`).
- **Three Fair & Baseline Schedulers:** Global arrival-order FCFS, non-starving Round Robin, and configurable Weighted Round Robin.
- **Dual Inference Paths:** Sequential `InferRequest.infer()` path for deterministic scheduling experiments, plus `ov.AsyncInferQueue` path for asynchronous pipelining benchmarks.
- **Reproducible Experiment Suite (A–E):** Fixed NumPy random seeds, identical workloads across schedulers, and automated raw + summary CSV generation.
- **12-Section Streamlit Dashboard:** Dark industrial UI with live batch execution, Plotly charts, experiment dashboards, and one-click CSV/report downloads.

---

## 5. System Architecture & Diagrams

### End-to-End Request Flow
```
Model Requests ──▶ Thread-Safe Request Queues ──▶ Scheduler (FCFS / RR / WRR)
       ──▶ OpenVINO Inference Engine ──▶ Intel Iris Xe GPU / CPU ──▶ Metrics & Fairness ──▶ Streamlit Dashboard
```

![System Architecture](docs/architecture/system_architecture.png)

### Scheduling & Experiment Diagrams
| First Come First Served (FCFS) | Round Robin (RR) |
|---|---|
| ![FCFS Flow](docs/architecture/fcfs_flow.png) | ![Round Robin Flow](docs/architecture/round_robin_flow.png) |

| Weighted Round Robin (WRR) | Experiment Workflow |
|---|---|
| ![WRR Flow](docs/architecture/weighted_round_robin_flow.png) | ![Experiment Workflow](docs/architecture/experiment_workflow.png) |

---

## 6. Model Specifications

| Model | Input Size | Hidden Layers | Output Size | Layer Flow | Parameters | Init Seed |
|---|---|---|---|---|---:|---:|
| **Model A** | 4 | 8, 4 | 2 | `4 -> 8 -> 4 -> 2` | 86 | 101 |
| **Model B** | 8 | 32, 16, 8 | 2 | `8 -> 32 -> 16 -> 8 -> 2` | 970 | 202 |
| **Model C** | 16 | 64, 32, 16 | 2 | `16 -> 64 -> 32 -> 16 -> 2` | 3,730 | 303 |

---

## 7. Hardware & Software Requirements

### Tested Reference Environment
- **Laptop:** HP Pavilion x360
- **Processor:** 13th Gen Intel Core i7-1355U
- **RAM:** 16 GB
- **GPU:** Intel Iris Xe Graphics (iGPU) — OpenVINO `GPU.0`
- **OS:** Windows 11
- **Python:** Python 3.13.15
- **Key Libraries:** `openvino` (2026.5.1), `streamlit`, `pandas`, `numpy`, `plotly`, `matplotlib`, `pytest`, `python-docx`, `python-pptx`, `fpdf2`

---

## 8. Installation & Execution (Windows PowerShell)

### Option A: Automated Setup Script
```powershell
.\scripts\setup_env.ps1
```

### Option B: Manual Step-by-Step Commands
```powershell
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify OpenVINO and detect available devices
python -c "import openvino as ov; core = ov.Core(); print('OpenVINO:', ov.__version__); print('Devices:', core.available_devices)"

# 5. Run automated tests (unit + live OpenVINO GPU integration)
python -m pytest

# 6. Execute all five benchmark experiments (generates CSVs in results/)
python -m experiments.run_all_experiments

# 7. Launch the Streamlit dashboard
python -m streamlit run dashboard/app.py
```

---

## 9. Project Directory Structure

```text
PGC COURSE PROJECT/
├── .streamlit/config.toml            # Dark theme configuration
├── backend/
│   ├── config.py                     # Project metadata, hardware/model specs, paths
│   ├── models/synthetic_models.py    # Deterministic OpenVINO MLP builders & validators
│   ├── queue/
│   │   ├── request.py                # InferenceRequest dataclass & lifecycle states
│   │   └── request_manager.py        # Thread-safe per-model queues & accounting
│   ├── scheduler/
│   │   ├── base.py                   # Abstract scheduler & dispatch logger
│   │   ├── fcfs.py                   # Global arrival-order FCFS
│   │   ├── round_robin.py            # Non-starving Round Robin
│   │   ├── weighted_round_robin.py   # Configurable WRR (default 2:1:1)
│   │   └── factory.py                # Scheduler factory
│   ├── inference/engine.py           # OpenVINO Core, GPU/CPU selection, Sequential & AsyncInferQueue
│   ├── metrics/
│   │   ├── fairness.py               # Jain's & Weighted Jain's Fairness Index
│   │   └── calculator.py             # Throughput, latency, queue & accounting metrics
│   └── experiments/runner.py         # Reproducible Experiment A-E runner
├── dashboard/
│   ├── app.py                        # Streamlit entry point (12 sections)
│   ├── components/                   # Styling, Plotly charts, sidebar state
│   └── sections/                     # Individual modular dashboard pages
├── experiments/run_all_experiments.py
├── results/                          # Generated raw & summary CSV outputs
├── tests/                            # Pytest unit & OpenVINO integration suite
├── docs/
│   ├── architecture/                 # Architecture diagrams & report charts
│   ├── screenshots/                  # Genuine captured Streamlit dashboard screenshots
│   ├── report/                       # Generated DOCX & PDF academic report
│   └── presentation/                 # Generated 15-slide PPTX presentation
├── scripts/                          # Setup, diagram, screenshot, report & PPTX generators
├── requirements.txt
├── pytest.ini
├── LICENSE
└── README.md
```

---

## 10. Metric Definitions & CSV Outputs

### Performance & Fairness Metrics
1. **Throughput:** `completed_requests / elapsed_seconds` (requests/sec).
2. **Average Waiting Time:** Mean `(started_at - created_at)` across processed requests (ms).
3. **Average Execution-Call Duration:** Mean host-side `(completed_at - started_at)` per completed request (ms).
4. **Maximum Sampled Queue Length:** Peak total queued requests sampled across the run.
5. **Average Sampled Queue Length:** Mean total queued requests sampled across the run.
6. **Completed & Failed Counts:** Exact counts verifying `submitted == completed + failed`.
7. **Jain's Fairness Index:**
   $$J(x) = \frac{(\sum_{i=1}^{n} x_i)^2}{n \sum_{i=1}^{n} x_i^2}$$
   - **Equal Fairness:** uses raw dispatch counts $x_i = \text{count}_i$.
   - **Weighted Fairness:** normalizes counts by configured weights $x_i = \text{count}_i / w_i$.

### Generated CSV Files in `results/`
| File | Description |
|---|---|
| `exp_a_fairness_stress_summary.csv` | First 40 scheduling decisions, Jain's & weighted fairness, full-run metrics |
| `exp_a_fairness_stress_dispatches.csv` | Decision-by-decision trace (1..40) per scheduler |
| `exp_a_fairness_stress_raw.csv` | All 360 per-request execution records for Experiment A |
| `exp_b_realistic_arrivals_summary.csv` / `_raw.csv` | Timed arrival summary & per-request logs (240 requests/scheduler) |
| `exp_c_sustained_load_summary.csv` / `_raw.csv` | Sustained burst load summary & per-request logs (450 requests/scheduler) |
| `exp_d_high_contention_summary.csv` / `_raw.csv` | 15 independent runs (5 trials × 1,500 requests × 3 schedulers) & mean ± std |
| `exp_e_seq_async_summary.csv` / `_raw.csv` | Sequential vs. `AsyncInferQueue (jobs=4)` benchmark (600 requests/mode) |

---

## 11. Observed Results Summary (`GPU.0` — Intel Iris Xe Graphics)

### Experiment A: Fairness Stress Test (First 40 Scheduling Decisions)
| Scheduler | Dispatches (A / B / C) | Equal Jain's Index | Weighted Fairness (2:1:1) |
|---|---:|---:|---:|
| **FCFS** | 40 / 0 / 0 | 0.3333 | 0.3333 |
| **Round Robin** | 14 / 13 / 13 | 0.9988 | 0.9380 |
| **Weighted Round Robin** | 20 / 10 / 10 | 0.8889 | **1.0000** |

### Experiment B: Realistic Arrivals (240 Requests over 2.0 s)
- Throughput is arrival-rate bounded (~119.7–119.9 req/s across all three schedulers, 0 failures).
- **95th percentile waiting time** drops from **8.21 ms** (FCFS) to **3.74 ms** (RR) and **1.97 ms** (WRR).

### Experiment C: Sustained Load (450 Requests/Scheduler)
- **FCFS:** 1095.88 req/s | Avg Wait: 229.29 ms | Avg Exec Call: 0.8285 ms | 450/450 completed
- **Round Robin:** 1337.75 req/s | Avg Wait: 171.33 ms | Avg Exec Call: 0.6794 ms | 450/450 completed
- **Weighted Round Robin:** 1226.20 req/s | Avg Wait: 176.55 ms | Avg Exec Call: 0.7385 ms | 450/450 completed

### Experiment D: Repeated High-Contention (5 Trials × 1,500 Requests = 22,500 Inferences)
- **FCFS:** 1266.47 ± 84.92 req/s | Wait: 594.06 ± 58.70 ms | 7500/7500 completed
- **Round Robin:** 1243.57 ± 84.15 req/s | Wait: 580.65 ± 43.34 ms | 7500/7500 completed
- **Weighted Round Robin:** 1276.51 ± 86.36 req/s | Wait: 566.66 ± 40.99 ms | 7500/7500 completed

### Experiment E: Sequential vs. Asynchronous (`AsyncInferQueue`, 600 Requests)
- **Sequential (`InferRequest.infer`):** 0.4013 s makespan | **1495.15 req/s** | 0.665 ms avg call
- **Asynchronous (`AsyncInferQueue, jobs=4`):** 0.1831 s makespan | **3276.46 req/s** (**2.19× higher throughput**) | 1.576 ms avg submission-to-callback

---

## 12. Limitations & Future Improvements

### Limitations
- Synthetic MLP models have small matrix footprints, so host Python/driver call overhead constitutes a noticeable portion of per-request duration.
- Sequential scheduler experiments serialize inference calls on one host worker thread and do not issue concurrent multi-stream GPU kernels.
- End-of-batch Jain's index equals `1.0` once balanced finite batches drain completely; windowed stress testing (Experiment A) is needed to reveal transient starvation.

### Future Scope
- Integrate scheduler-aware `AsyncInferQueue` multi-stream GPU dispatching with dynamic queue-depth feedback.
- Benchmark real ONNX/OpenVINO vision and transformer models (e.g., MobileNet, ResNet, BERT-tiny) alongside synthetic workloads.
- Add latency-SLA-aware Deficit Weighted Round Robin (DWRR) and per-model execution-cost weighting.

---

## 13. License

Released under the [MIT License](LICENSE).
