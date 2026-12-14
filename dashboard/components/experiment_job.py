"""Thread-safe background experiment job manager preventing simultaneous runs."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Dict, List, Optional
import pandas as pd

from backend.config import RESULTS_DIR, SCHEDULER_NAMES
from backend.experiments.runner import (
    ExperimentRunner,
    generate_arrival_workload,
    generate_grouped_burst_workload,
    generate_interleaved_workload,
)
from backend.inference.engine import OpenVINOInferenceEngine


_GLOBAL_EXPERIMENT_LOCK = threading.Lock()


@dataclass
class ExperimentJobState:
    """Tracks the lifecycle and outputs of an experiment execution."""

    job_id: str
    experiment_key: str
    experiment_label: str
    scheduler_mode: str
    expected_requests: int
    status: str = "Idle"  # Idle | Running | Completed | Failed
    started_at_monotonic: float = 0.0
    finished_at_monotonic: float = 0.0
    started_utc: str = ""
    completed_requests: int = 0
    failed_requests: int = 0
    progress: float = 0.0
    progress_note: str = ""
    result_files: List[str] = field(default_factory=list)
    summary_df: Optional[pd.DataFrame] = None
    error_message: str = ""
    thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self.status == "Running" and self.thread is not None and self.thread.is_alive()

    @property
    def elapsed_sec(self) -> float:
        end_t = self.finished_at_monotonic if self.finished_at_monotonic > 0 else time.perf_counter()
        return max(0.0, end_t - self.started_at_monotonic) if self.started_at_monotonic > 0 else 0.0


def is_experiment_active(current_job: Optional[ExperimentJobState]) -> bool:
    """Check whether either the global lock or session job is actively running."""
    if current_job is not None and current_job.is_running:
        return True
    if _GLOBAL_EXPERIMENT_LOCK.locked():
        return True
    return False


def start_experiment_job(
    engine: OpenVINOInferenceEngine,
    exp_key: str,
    exp_label: str,
    active_scheduler: str,
    weights: Dict[str, int],
    run_scope: str = "all_schedulers",
    wait_timeout_sec: float = 2.0,
) -> ExperimentJobState:
    """Launch an experiment safely in a background thread guarded by a global lock."""
    if not _GLOBAL_EXPERIMENT_LOCK.acquire(blocking=False):
        raise RuntimeError("An experiment is already running. Please wait for it to finish before starting another.")

    expected_map = {
        "exp_a": 120 if run_scope == "selected_only" else 360,
        "exp_b": 240 if run_scope == "selected_only" else 720,
        "exp_c": 450 if run_scope == "selected_only" else 1350,
        "exp_d": 7500 if run_scope == "selected_only" else 22500,
        "exp_e": 1200,
    }
    job = ExperimentJobState(
        job_id=f"EXP-{int(time.time())}",
        experiment_key=exp_key,
        experiment_label=exp_label,
        scheduler_mode=active_scheduler if run_scope == "selected_only" else "All 3 Schedulers",
        expected_requests=expected_map.get(exp_key, 0),
        status="Running",
        started_at_monotonic=time.perf_counter(),
        started_utc=datetime.now(timezone.utc).isoformat(),
        progress=0.08,
        progress_note="Initializing workload on OpenVINO...",
    )

    def _worker() -> None:
        try:
            runner = ExperimentRunner(engine=engine, results_dir=RESULTS_DIR)

            if run_scope == "selected_only" and exp_key in ("exp_a", "exp_b", "exp_c", "exp_d"):
                # Run strictly the selected algorithm with user-configured weights
                if exp_key == "exp_a":
                    workload = generate_grouped_burst_workload(requests_per_model=40, seed=42)
                    trials = 1
                elif exp_key == "exp_b":
                    workload = generate_arrival_workload(total_requests=240, duration_sec=2.0, seed=123)
                    trials = 1
                elif exp_key == "exp_c":
                    workload = generate_interleaved_workload(total_requests=450, seed=456, burst_size=50)
                    trials = 1
                else:
                    workload = generate_interleaved_workload(total_requests=1500, seed=701, burst_size=100)
                    trials = 5

                rows = []
                total_comp = 0
                total_fail = 0
                for t_idx in range(1, trials + 1):
                    job.progress_note = f"Running {active_scheduler} (trial {t_idx}/{trials})..."
                    job.progress = min(0.95, 0.1 + 0.85 * ((t_idx - 1) / trials))
                    w_run = (
                        generate_interleaved_workload(total_requests=1500, seed=700 + t_idx, burst_size=100)
                        if exp_key == "exp_d"
                        else workload
                    )
                    m, _, _ = runner.execute_workload(
                        scheduler_name=active_scheduler,
                        workload=w_run,
                        weights=weights,
                        trial_id=t_idx if trials > 1 else None,
                    )
                    total_comp += int(m["completed_requests"])
                    total_fail += int(m["failed_requests"])
                    job.completed_requests = total_comp
                    job.failed_requests = total_fail
                    rows.append(
                        {
                            "scheduler_name": m["scheduler_name"],
                            "trial_id": t_idx,
                            "execution_device": m["execution_device"],
                            "completed_requests": m["completed_requests"],
                            "failed_requests": m["failed_requests"],
                            "throughput_req_per_sec": round(float(m["throughput_req_per_sec"]), 3),
                            "avg_waiting_time_ms": round(float(m["avg_waiting_time_ms"]), 4),
                            "avg_execution_call_time_ms": round(float(m["avg_execution_call_time_ms"]), 4),
                            "jains_fairness_index": round(float(m["jains_fairness_index"]), 4),
                            "weighted_fairness_index": round(float(m["weighted_fairness_index"]), 4),
                        }
                    )
                job.summary_df = pd.DataFrame(rows)
                job.result_files = ["Session run (selected scheduler only — CSVs unchanged)"]

            else:
                # Official full comparison via ExperimentRunner (writes results CSVs)
                if exp_key == "exp_a":
                    job.progress_note = "Running Fairness Stress Test across FCFS, RR, WRR..."
                    sum_df, _, _ = runner.run_fairness_stress_test(weights=weights)
                    job.completed_requests = int(sum_df["completed_requests"].sum())
                    job.failed_requests = int(sum_df["failed_requests"].sum())
                    job.summary_df = sum_df
                    job.result_files = [
                        str(RESULTS_DIR / "exp_a_fairness_stress_summary.csv"),
                        str(RESULTS_DIR / "exp_a_fairness_stress_dispatches.csv"),
                        str(RESULTS_DIR / "exp_a_fairness_stress_raw.csv"),
                    ]
                elif exp_key == "exp_b":
                    job.progress_note = "Running Realistic Arrivals (~6s across 3 schedulers)..."
                    sum_df, _ = runner.run_realistic_arrivals(weights=weights)
                    job.completed_requests = int(sum_df["completed_requests"].sum())
                    job.failed_requests = int(sum_df["failed_requests"].sum())
                    job.summary_df = sum_df
                    job.result_files = [
                        str(RESULTS_DIR / "exp_b_realistic_arrivals_summary.csv"),
                        str(RESULTS_DIR / "exp_b_realistic_arrivals_raw.csv"),
                    ]
                elif exp_key == "exp_c":
                    job.progress_note = "Running Sustained Load (1,350 requests across 3 schedulers)..."
                    sum_df, _ = runner.run_sustained_load(weights=weights)
                    job.completed_requests = int(sum_df["completed_requests"].sum())
                    job.failed_requests = int(sum_df["failed_requests"].sum())
                    job.summary_df = sum_df
                    job.result_files = [
                        str(RESULTS_DIR / "exp_c_sustained_load_summary.csv"),
                        str(RESULTS_DIR / "exp_c_sustained_load_raw.csv"),
                    ]
                elif exp_key == "exp_d":
                    job.progress_note = "Running High-Contention Repeated Trials (5 trials x 3 schedulers)..."
                    sum_df, _ = runner.run_high_contention_trials(weights=weights)
                    job.completed_requests = int(sum_df["total_completed"].sum())
                    job.failed_requests = int(sum_df["total_failed"].sum())
                    job.summary_df = sum_df
                    job.result_files = [
                        str(RESULTS_DIR / "exp_d_high_contention_summary.csv"),
                        str(RESULTS_DIR / "exp_d_high_contention_raw.csv"),
                    ]
                else:
                    job.progress_note = "Running Sequential vs. AsyncInferQueue benchmark..."
                    sum_df, _ = runner.run_seq_async_benchmark()
                    job.completed_requests = int(sum_df["completed_requests"].sum())
                    job.failed_requests = int(sum_df["failed_requests"].sum())
                    job.summary_df = sum_df
                    job.result_files = [
                        str(RESULTS_DIR / "exp_e_seq_async_summary.csv"),
                        str(RESULTS_DIR / "exp_e_seq_async_raw.csv"),
                    ]

            job.progress = 1.0
            job.finished_at_monotonic = time.perf_counter()
            if job.failed_requests > 0:
                job.status = "Failed"
                job.error_message = f"{job.failed_requests} request(s) failed during execution."
                job.progress_note = job.error_message
            else:
                job.status = "Completed"
                job.progress_note = f"Completed {job.completed_requests:,} requests with 0 failures."
        except Exception as exc:
            job.finished_at_monotonic = time.perf_counter()
            job.status = "Failed"
            job.error_message = str(exc)
            job.progress_note = f"Failed: {exc}"
        finally:
            _GLOBAL_EXPERIMENT_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True, name=f"exp_{exp_key}")
    job.thread = t
    t.start()
    if wait_timeout_sec > 0:
        t.join(timeout=wait_timeout_sec)
    return job
