"""Tests for experiment execution and CSV generation using a lightweight mock engine."""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from backend.experiments.runner import ExperimentRunner
from backend.queue.request import InferenceRequest, RequestStatus
from backend.queue.request_manager import RequestManager


class _MockEngine:
    """Lightweight mock engine for fast CSV and runner validation without GPU."""

    def get_primary_execution_device_label(self) -> str:
        return "MOCK_DEVICE"

    def infer_sequential(
        self,
        request: InferenceRequest,
        request_manager: RequestManager | None = None,
    ) -> InferenceRequest:
        if request_manager is not None:
            request_manager.mark_running(request, device="MOCK_DEVICE")
            request_manager.mark_completed(
                request,
                output_data=np.zeros((1, 2), dtype=np.float32),
                device="MOCK_DEVICE",
            )
        else:
            request.started_at = time.perf_counter()
            request.completed_at = request.started_at + 0.0001
            request.output_data = np.zeros((1, 2), dtype=np.float32)
            request.status = RequestStatus.COMPLETED
            request.execution_device = "MOCK_DEVICE"
        return request

    def run_sequential_batch(self, requests):
        for r in requests:
            self.infer_sequential(r)
        return {
            "mode": "Sequential (Mock)",
            "execution_device": "MOCK_DEVICE",
            "total_requests": len(requests),
            "completed_requests": len(requests),
            "failed_requests": 0,
            "submission_time_sec": 0.001,
            "completion_time_sec": 0.01,
            "throughput_req_per_sec": len(requests) / 0.01,
            "avg_execution_call_ms": 0.1,
            "avg_waiting_ms": 0.1,
            "num_async_jobs": 1,
        }

    def run_async_benchmark(self, requests, num_jobs: int = 4):
        for r in requests:
            self.infer_sequential(r)
        return {
            "mode": f"Async (Mock, jobs={num_jobs})",
            "execution_device": "MOCK_DEVICE",
            "total_requests": len(requests),
            "completed_requests": len(requests),
            "failed_requests": 0,
            "submission_time_sec": 0.0005,
            "completion_time_sec": 0.005,
            "throughput_req_per_sec": len(requests) / 0.005,
            "avg_execution_call_ms": 0.1,
            "avg_waiting_ms": 0.1,
            "num_async_jobs": num_jobs,
        }


def test_experiment_csv_generation(tmp_path: Path) -> None:
    runner = ExperimentRunner(engine=_MockEngine(), results_dir=tmp_path)  # type: ignore[arg-type]

    sum_a, disp_a, raw_a = runner.run_fairness_stress_test(requests_per_model=20, decision_window=40)
    assert (tmp_path / "exp_a_fairness_stress_summary.csv").exists()
    assert (tmp_path / "exp_a_fairness_stress_dispatches.csv").exists()
    assert (tmp_path / "exp_a_fairness_stress_raw.csv").exists()
    assert len(sum_a) == 3
    assert len(disp_a) == 120
    assert not raw_a.empty

    # Verify WRR exact 2:1:1 dispatch ratio in first 40 decisions
    wrr_row = sum_a[sum_a["scheduler_name"] == "Weighted Round Robin"].iloc[0]
    assert wrr_row["window_model_a_dispatches"] == 20
    assert wrr_row["window_model_b_dispatches"] == 10
    assert wrr_row["window_model_c_dispatches"] == 10

    sum_b, _ = runner.run_realistic_arrivals(total_requests=30, arrival_duration_sec=0.1)
    assert (tmp_path / "exp_b_realistic_arrivals_summary.csv").exists()
    assert all(sum_b["accounting_valid"])

    sum_c, _ = runner.run_sustained_load(requests_per_algorithm=45)
    assert (tmp_path / "exp_c_sustained_load_summary.csv").exists()
    assert all(sum_c["completed_requests"] == 45)

    sum_d, trials_d = runner.run_high_contention_trials(requests_per_trial=30, num_trials=2)
    assert (tmp_path / "exp_d_high_contention_summary.csv").exists()
    assert (tmp_path / "exp_d_high_contention_raw.csv").exists()
    assert len(trials_d) == 6
    assert len(sum_d) == 3

    sum_e, _ = runner.run_seq_async_benchmark(total_requests=30, num_async_jobs=2)
    assert (tmp_path / "exp_e_seq_async_summary.csv").exists()
    assert len(sum_e) == 2

    reloaded = pd.read_csv(tmp_path / "exp_a_fairness_stress_summary.csv")
    assert set(reloaded["scheduler_name"]) == {"FCFS", "Round Robin", "Weighted Round Robin"}
