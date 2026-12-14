"""Reproducible experiment runner executing Experiments A through E on OpenVINO."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from backend.config import (
    DEFAULT_WRR_WEIGHTS,
    MODEL_NAMES,
    RESULTS_DIR,
    SCHEDULER_NAMES,
)
from backend.inference.engine import OpenVINOInferenceEngine
from backend.metrics.calculator import compute_run_metrics
from backend.metrics.fairness import jains_fairness_index, weighted_jains_fairness_index
from backend.models.synthetic_models import generate_model_input
from backend.queue.request import InferenceRequest
from backend.queue.request_manager import RequestManager
from backend.scheduler.factory import create_scheduler


@dataclass(frozen=True)
class WorkloadItem:
    """Deterministic workload entry specifying model, input tensor, and arrival offset."""

    model_name: str
    input_data: np.ndarray
    arrival_offset_sec: float = 0.0


def generate_grouped_burst_workload(
    requests_per_model: int,
    seed: int = 42,
    model_names: Sequence[str] = MODEL_NAMES,
) -> List[WorkloadItem]:
    """Generate grouped per-model requests arriving simultaneously (t=0) for stress tests."""
    rng = np.random.default_rng(seed)
    items: List[WorkloadItem] = []
    for m in model_names:
        for _ in range(requests_per_model):
            items.append(
                WorkloadItem(
                    model_name=m,
                    input_data=generate_model_input(m, rng=rng),
                    arrival_offset_sec=0.0,
                )
            )
    return items


def generate_interleaved_workload(
    total_requests: int,
    seed: int = 42,
    burst_size: int = 25,
    model_names: Sequence[str] = MODEL_NAMES,
) -> List[WorkloadItem]:
    """Generate a high-contention workload alternating model bursts at t=0."""
    rng = np.random.default_rng(seed)
    items: List[WorkloadItem] = []
    n_models = len(model_names)
    per_model_target = total_requests // n_models
    remainder = total_requests % n_models
    remaining = {
        m: per_model_target + (1 if idx < remainder else 0)
        for idx, m in enumerate(model_names)
    }

    idx = 0
    while sum(remaining.values()) > 0:
        m = model_names[idx % n_models]
        take = min(burst_size, remaining[m])
        for _ in range(take):
            items.append(
                WorkloadItem(
                    model_name=m,
                    input_data=generate_model_input(m, rng=rng),
                    arrival_offset_sec=0.0,
                )
            )
        remaining[m] -= take
        idx += 1

    return items


def generate_arrival_workload(
    total_requests: int = 240,
    duration_sec: float = 2.0,
    seed: int = 123,
    model_names: Sequence[str] = MODEL_NAMES,
) -> List[WorkloadItem]:
    """Generate a realistic time-stamped arrival trace with micro-bursts over time."""
    rng = np.random.default_rng(seed)
    n_models = len(model_names)
    per_model = total_requests // n_models
    remainder = total_requests % n_models

    # Create balanced model sequence with realistic mini-bursts
    model_sequence: List[str] = []
    counts = {
        m: per_model + (1 if i < remainder else 0)
        for i, m in enumerate(model_names)
    }
    while sum(counts.values()) > 0:
        chosen = rng.choice([m for m, c in counts.items() if c > 0])
        burst = int(min(counts[chosen], rng.integers(2, 6)))
        model_sequence.extend([str(chosen)] * burst)
        counts[str(chosen)] -= burst

    # Generate clustered arrival offsets so queues build contention naturally
    offsets: List[float] = []
    t = 0.0
    i = 0
    mean_step = duration_sec / max(1, total_requests)
    while i < len(model_sequence):
        # Burst of 2-4 arrivals closely spaced, then a slightly longer gap
        cluster_len = int(min(len(model_sequence) - i, rng.integers(2, 5)))
        for _ in range(cluster_len):
            offsets.append(t)
            t += float(rng.exponential(mean_step * 0.35))
        t += float(rng.exponential(mean_step * 1.8))
        i += cluster_len

    # Normalize total span to fit requested duration_sec
    max_t = max(offsets) if offsets else 1.0
    scale = (duration_sec / max_t) if max_t > 0 else 1.0

    items: List[WorkloadItem] = []
    for m, offset in zip(model_sequence, offsets):
        items.append(
            WorkloadItem(
                model_name=m,
                input_data=generate_model_input(m, rng=rng),
                arrival_offset_sec=offset * scale,
            )
        )
    return items


class ExperimentRunner:
    """Executes all reproducible scheduling and inference experiments and exports CSVs."""

    def __init__(
        self,
        engine: OpenVINOInferenceEngine,
        results_dir: Path = RESULTS_DIR,
    ) -> None:
        self.engine = engine
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _utc_timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def execute_workload(
        self,
        scheduler_name: str,
        workload: Sequence[WorkloadItem],
        weights: Optional[Dict[str, int]] = None,
        trial_id: Optional[int] = None,
        sample_interval_sec: float = 0.005,
    ) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
        """Run a deterministic workload through a specific scheduler and OpenVINO engine."""
        active_weights = dict(DEFAULT_WRR_WEIGHTS if weights is None else weights)
        scheduler = create_scheduler(scheduler_name, weights=active_weights)
        qm = RequestManager()

        queue_samples: List[int] = []
        producer_done = threading.Event()
        execution_done = threading.Event()
        producer_errors: List[str] = []

        has_timed_arrivals = any(item.arrival_offset_sec > 0.0 for item in workload)

        def _producer() -> None:
            try:
                start_t = time.perf_counter()
                for item in workload:
                    if item.arrival_offset_sec > 0.0:
                        target_t = start_t + item.arrival_offset_sec
                        while True:
                            remaining = target_t - time.perf_counter()
                            if remaining <= 0.0:
                                break
                            time.sleep(min(remaining, 0.005))
                    qm.submit_request(
                        model_name=item.model_name,
                        input_data=item.input_data,
                        scheduler_name=scheduler.name,
                        trial_id=trial_id,
                    )
            except Exception as exc:
                producer_errors.append(str(exc))
            finally:
                producer_done.set()
                qm.notify()

        def _sampler() -> None:
            while not execution_done.is_set():
                queue_samples.append(qm.get_total_queued())
                time.sleep(sample_interval_sec)

        run_start = time.perf_counter()

        if not has_timed_arrivals:
            # Pre-populate synchronously before starting worker so t=0 contention is deterministic
            for item in workload:
                qm.submit_request(
                    model_name=item.model_name,
                    input_data=item.input_data,
                    scheduler_name=scheduler.name,
                    trial_id=trial_id,
                )
            producer_done.set()
            queue_samples.append(qm.get_total_queued())
            sampler_thread = threading.Thread(target=_sampler, daemon=True)
            sampler_thread.start()
        else:
            sampler_thread = threading.Thread(target=_sampler, daemon=True)
            sampler_thread.start()
            producer_thread = threading.Thread(target=_producer, daemon=True)
            producer_thread.start()

        while not producer_done.is_set() or qm.has_pending():
            queue_samples.append(qm.get_total_queued())
            req = scheduler.dispatch_next(qm)
            if req is not None:
                self.engine.infer_sequential(req, request_manager=qm)
            else:
                qm.wait_for_requests(timeout=0.005)

        if has_timed_arrivals:
            producer_thread.join(timeout=5.0)

        run_end = time.perf_counter()
        execution_done.set()
        sampler_thread.join(timeout=2.0)

        if producer_errors:
            raise RuntimeError(f"Producer encountered errors: {producer_errors}")

        qm.validate_accounting(expected_requests=len(workload))
        all_requests = qm.get_all_requests()
        metrics = compute_run_metrics(
            requests=all_requests,
            elapsed_sec=run_end - run_start,
            queue_length_samples=queue_samples,
            weights=active_weights,
        )
        metrics["scheduler_name"] = scheduler.name
        metrics["execution_device"] = self.engine.get_primary_execution_device_label()
        metrics["trial_id"] = trial_id if trial_id is not None else 1

        req_records = [r.to_record() for r in all_requests]
        return metrics, req_records, list(scheduler.dispatch_history)

    def run_fairness_stress_test(
        self,
        requests_per_model: int = 40,
        decision_window: int = 40,
        weights: Optional[Dict[str, int]] = None,
        seed: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Experiment A: Compare first 40 scheduling decisions under full queue contention."""
        active_weights = dict(DEFAULT_WRR_WEIGHTS if weights is None else weights)
        workload = generate_grouped_burst_workload(
            requests_per_model=requests_per_model,
            seed=seed,
        )
        timestamp = self._utc_timestamp()

        summary_rows: List[Dict[str, object]] = []
        raw_req_rows: List[Dict[str, object]] = []
        dispatch_rows: List[Dict[str, object]] = []

        for sched_name in SCHEDULER_NAMES:
            metrics, req_recs, disp_recs = self.execute_workload(
                scheduler_name=sched_name,
                workload=workload,
                weights=active_weights,
            )

            window = disp_recs[:decision_window]
            counts = {m: 0 for m in MODEL_NAMES}
            for idx, d in enumerate(window, start=1):
                m = str(d["model_name"])
                counts[m] = counts.get(m, 0) + 1
                dispatch_rows.append(
                    {
                        "experiment": "A_Fairness_Stress_Test",
                        "timestamp_utc": timestamp,
                        "scheduler_name": sched_name,
                        "decision_index": idx,
                        "model_name": m,
                        "request_id": d["request_id"],
                        "arrival_seq": d["arrival_seq"],
                        "q_Model_A_before": d["q_Model_A"],
                        "q_Model_B_before": d["q_Model_B"],
                        "q_Model_C_before": d["q_Model_C"],
                    }
                )

            equal_j = jains_fairness_index([counts[m] for m in MODEL_NAMES])
            weighted_j = weighted_jains_fairness_index(counts, active_weights)

            for r in req_recs:
                r["experiment"] = "A_Fairness_Stress_Test"
                r["seed"] = seed
                raw_req_rows.append(r)

            summary_rows.append(
                {
                    "experiment": "A_Fairness_Stress_Test",
                    "timestamp_utc": timestamp,
                    "scheduler_name": sched_name,
                    "execution_device": metrics["execution_device"],
                    "seed": seed,
                    "decision_window": len(window),
                    "total_workload_requests": len(workload),
                    "completed_requests": metrics["completed_requests"],
                    "failed_requests": metrics["failed_requests"],
                    "accounting_valid": metrics["accounting_valid"],
                    "window_model_a_dispatches": counts["Model A"],
                    "window_model_b_dispatches": counts["Model B"],
                    "window_model_c_dispatches": counts["Model C"],
                    "wrr_weights": f"{active_weights['Model A']}:{active_weights['Model B']}:{active_weights['Model C']}",
                    "jains_fairness_index": round(equal_j, 6),
                    "weighted_fairness_index": round(weighted_j, 6),
                    "full_run_throughput_req_per_sec": round(float(metrics["throughput_req_per_sec"]), 3),
                    "full_run_avg_waiting_ms": round(float(metrics["avg_waiting_time_ms"]), 4),
                    "full_run_avg_exec_call_ms": round(float(metrics["avg_execution_call_time_ms"]), 4),
                }
            )

        raw_df = pd.DataFrame(raw_req_rows)
        dispatches_df = pd.DataFrame(dispatch_rows)
        summary_df = pd.DataFrame(summary_rows)

        raw_df.to_csv(self.results_dir / "exp_a_fairness_stress_raw.csv", index=False)
        dispatches_df.to_csv(self.results_dir / "exp_a_fairness_stress_dispatches.csv", index=False)
        summary_df.to_csv(self.results_dir / "exp_a_fairness_stress_summary.csv", index=False)
        return summary_df, dispatches_df, raw_df

    def run_realistic_arrivals(
        self,
        total_requests: int = 240,
        arrival_duration_sec: float = 2.0,
        weights: Optional[Dict[str, int]] = None,
        seed: int = 123,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Experiment B: Compare schedulers under realistic time-distributed arrivals."""
        active_weights = dict(DEFAULT_WRR_WEIGHTS if weights is None else weights)
        workload = generate_arrival_workload(
            total_requests=total_requests,
            duration_sec=arrival_duration_sec,
            seed=seed,
        )
        timestamp = self._utc_timestamp()
        summary_rows: List[Dict[str, object]] = []
        raw_rows: List[Dict[str, object]] = []

        for sched_name in SCHEDULER_NAMES:
            metrics, req_recs, _ = self.execute_workload(
                scheduler_name=sched_name,
                workload=workload,
                weights=active_weights,
            )
            for r in req_recs:
                r["experiment"] = "B_Realistic_Arrivals"
                r["seed"] = seed
                raw_rows.append(r)

            summary_rows.append(
                {
                    "experiment": "B_Realistic_Arrivals",
                    "timestamp_utc": timestamp,
                    "scheduler_name": sched_name,
                    "execution_device": metrics["execution_device"],
                    "seed": seed,
                    "arrival_duration_sec": arrival_duration_sec,
                    "expected_requests": len(workload),
                    "completed_requests": metrics["completed_requests"],
                    "failed_requests": metrics["failed_requests"],
                    "accounting_valid": metrics["accounting_valid"],
                    "elapsed_sec": round(float(metrics["elapsed_sec"]), 4),
                    "throughput_req_per_sec": round(float(metrics["throughput_req_per_sec"]), 3),
                    "avg_waiting_time_ms": round(float(metrics["avg_waiting_time_ms"]), 4),
                    "p95_waiting_time_ms": round(float(metrics["p95_waiting_time_ms"]), 4),
                    "avg_execution_call_time_ms": round(float(metrics["avg_execution_call_time_ms"]), 4),
                    "max_sampled_queue_length": metrics["max_sampled_queue_length"],
                    "avg_sampled_queue_length": round(float(metrics["avg_sampled_queue_length"]), 3),
                    "jains_fairness_index": round(float(metrics["jains_fairness_index"]), 6),
                    "weighted_fairness_index": round(float(metrics["weighted_fairness_index"]), 6),
                    "dispatches_model_a": metrics["dispatch_counts"]["Model A"],
                    "dispatches_model_b": metrics["dispatch_counts"]["Model B"],
                    "dispatches_model_c": metrics["dispatch_counts"]["Model C"],
                }
            )

        raw_df = pd.DataFrame(raw_rows)
        summary_df = pd.DataFrame(summary_rows)
        raw_df.to_csv(self.results_dir / "exp_b_realistic_arrivals_raw.csv", index=False)
        summary_df.to_csv(self.results_dir / "exp_b_realistic_arrivals_summary.csv", index=False)
        return summary_df, raw_df

    def run_sustained_load(
        self,
        requests_per_algorithm: int = 450,
        weights: Optional[Dict[str, int]] = None,
        seed: int = 456,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Experiment C: Sustained load test (default 450 requests per scheduler)."""
        active_weights = dict(DEFAULT_WRR_WEIGHTS if weights is None else weights)
        workload = generate_interleaved_workload(
            total_requests=requests_per_algorithm,
            seed=seed,
            burst_size=50,
        )
        timestamp = self._utc_timestamp()
        summary_rows: List[Dict[str, object]] = []
        raw_rows: List[Dict[str, object]] = []

        for sched_name in SCHEDULER_NAMES:
            metrics, req_recs, _ = self.execute_workload(
                scheduler_name=sched_name,
                workload=workload,
                weights=active_weights,
            )
            for r in req_recs:
                r["experiment"] = "C_Sustained_Load"
                r["seed"] = seed
                raw_rows.append(r)

            summary_rows.append(
                {
                    "experiment": "C_Sustained_Load",
                    "timestamp_utc": timestamp,
                    "scheduler_name": sched_name,
                    "execution_device": metrics["execution_device"],
                    "seed": seed,
                    "expected_requests": len(workload),
                    "completed_requests": metrics["completed_requests"],
                    "failed_requests": metrics["failed_requests"],
                    "accounting_valid": metrics["accounting_valid"],
                    "elapsed_sec": round(float(metrics["elapsed_sec"]), 4),
                    "throughput_req_per_sec": round(float(metrics["throughput_req_per_sec"]), 3),
                    "avg_waiting_time_ms": round(float(metrics["avg_waiting_time_ms"]), 4),
                    "p95_waiting_time_ms": round(float(metrics["p95_waiting_time_ms"]), 4),
                    "avg_execution_call_time_ms": round(float(metrics["avg_execution_call_time_ms"]), 4),
                    "max_sampled_queue_length": metrics["max_sampled_queue_length"],
                    "avg_sampled_queue_length": round(float(metrics["avg_sampled_queue_length"]), 3),
                    "jains_fairness_index": round(float(metrics["jains_fairness_index"]), 6),
                    "weighted_fairness_index": round(float(metrics["weighted_fairness_index"]), 6),
                    "dispatches_model_a": metrics["dispatch_counts"]["Model A"],
                    "dispatches_model_b": metrics["dispatch_counts"]["Model B"],
                    "dispatches_model_c": metrics["dispatch_counts"]["Model C"],
                }
            )

        raw_df = pd.DataFrame(raw_rows)
        summary_df = pd.DataFrame(summary_rows)
        raw_df.to_csv(self.results_dir / "exp_c_sustained_load_raw.csv", index=False)
        summary_df.to_csv(self.results_dir / "exp_c_sustained_load_summary.csv", index=False)
        return summary_df, raw_df

    def run_high_contention_trials(
        self,
        requests_per_trial: int = 1500,
        num_trials: int = 5,
        weights: Optional[Dict[str, int]] = None,
        base_seed: int = 700,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Experiment D: Repeated high-contention benchmark (5 trials x 3 schedulers = 15 runs)."""
        active_weights = dict(DEFAULT_WRR_WEIGHTS if weights is None else weights)
        timestamp = self._utc_timestamp()
        trial_rows: List[Dict[str, object]] = []

        for trial in range(1, num_trials + 1):
            trial_seed = base_seed + trial
            workload = generate_interleaved_workload(
                total_requests=requests_per_trial,
                seed=trial_seed,
                burst_size=100,
            )
            for sched_name in SCHEDULER_NAMES:
                metrics, _, _ = self.execute_workload(
                    scheduler_name=sched_name,
                    workload=workload,
                    weights=active_weights,
                    trial_id=trial,
                )
                trial_rows.append(
                    {
                        "experiment": "D_Repeated_High_Contention",
                        "timestamp_utc": timestamp,
                        "trial_id": trial,
                        "seed": trial_seed,
                        "scheduler_name": sched_name,
                        "execution_device": metrics["execution_device"],
                        "expected_requests": len(workload),
                        "completed_requests": metrics["completed_requests"],
                        "failed_requests": metrics["failed_requests"],
                        "accounting_valid": metrics["accounting_valid"],
                        "elapsed_sec": round(float(metrics["elapsed_sec"]), 4),
                        "throughput_req_per_sec": round(float(metrics["throughput_req_per_sec"]), 3),
                        "avg_waiting_time_ms": round(float(metrics["avg_waiting_time_ms"]), 4),
                        "avg_execution_call_time_ms": round(float(metrics["avg_execution_call_time_ms"]), 4),
                        "max_sampled_queue_length": metrics["max_sampled_queue_length"],
                        "avg_sampled_queue_length": round(float(metrics["avg_sampled_queue_length"]), 3),
                        "jains_fairness_index": round(float(metrics["jains_fairness_index"]), 6),
                        "weighted_fairness_index": round(float(metrics["weighted_fairness_index"]), 6),
                    }
                )

        trials_df = pd.DataFrame(trial_rows)

        summary_rows: List[Dict[str, object]] = []
        for sched_name in SCHEDULER_NAMES:
            sub = trials_df[trials_df["scheduler_name"] == sched_name]
            summary_rows.append(
                {
                    "experiment": "D_Repeated_High_Contention",
                    "timestamp_utc": timestamp,
                    "scheduler_name": sched_name,
                    "execution_device": sub["execution_device"].iloc[0],
                    "num_trials": int(len(sub)),
                    "requests_per_trial": requests_per_trial,
                    "total_completed": int(sub["completed_requests"].sum()),
                    "total_failed": int(sub["failed_requests"].sum()),
                    "all_trials_accounted": bool(sub["accounting_valid"].all()),
                    "throughput_mean": round(float(sub["throughput_req_per_sec"].mean()), 3),
                    "throughput_std": round(float(sub["throughput_req_per_sec"].std(ddof=1)) if len(sub) > 1 else 0.0, 3),
                    "waiting_ms_mean": round(float(sub["avg_waiting_time_ms"].mean()), 4),
                    "waiting_ms_std": round(float(sub["avg_waiting_time_ms"].std(ddof=1)) if len(sub) > 1 else 0.0, 4),
                    "exec_call_ms_mean": round(float(sub["avg_execution_call_time_ms"].mean()), 4),
                    "exec_call_ms_std": round(float(sub["avg_execution_call_time_ms"].std(ddof=1)) if len(sub) > 1 else 0.0, 4),
                    "max_queue_mean": round(float(sub["max_sampled_queue_length"].mean()), 2),
                    "avg_queue_mean": round(float(sub["avg_sampled_queue_length"].mean()), 2),
                    "jains_fairness_mean": round(float(sub["jains_fairness_index"].mean()), 6),
                    "weighted_fairness_mean": round(float(sub["weighted_fairness_index"].mean()), 6),
                }
            )

        summary_df = pd.DataFrame(summary_rows)
        trials_df.to_csv(self.results_dir / "exp_d_high_contention_raw.csv", index=False)
        summary_df.to_csv(self.results_dir / "exp_d_high_contention_summary.csv", index=False)
        return summary_df, trials_df

    def run_seq_async_benchmark(
        self,
        total_requests: int = 600,
        num_async_jobs: int = 4,
        seed: int = 909,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Experiment E: Compare Sequential InferRequest vs AsyncInferQueue execution."""
        workload = generate_interleaved_workload(
            total_requests=total_requests,
            seed=seed,
            burst_size=1,
        )
        timestamp = self._utc_timestamp()

        def _build_requests(label: str) -> List[InferenceRequest]:
            now = time.perf_counter()
            reqs: List[InferenceRequest] = []
            for idx, item in enumerate(workload, start=1):
                reqs.append(
                    InferenceRequest(
                        request_id=f"{label}-{idx:05d}",
                        model_name=item.model_name,
                        input_data=item.input_data,
                        arrival_seq=idx,
                        created_at=now,
                        scheduler_name=label,
                    )
                )
            return reqs

        seq_requests = _build_requests("Sequential")
        seq_metrics = self.engine.run_sequential_batch(seq_requests)

        async_requests = _build_requests("AsyncInferQueue")
        async_metrics = self.engine.run_async_benchmark(
            async_requests, num_jobs=num_async_jobs
        )

        summary_rows = []
        for res in (seq_metrics, async_metrics):
            summary_rows.append(
                {
                    "experiment": "E_Sequential_vs_Async",
                    "timestamp_utc": timestamp,
                    "mode": res["mode"],
                    "execution_device": res["execution_device"],
                    "seed": seed,
                    "num_async_jobs": res["num_async_jobs"],
                    "total_requests": res["total_requests"],
                    "completed_requests": res["completed_requests"],
                    "failed_requests": res["failed_requests"],
                    "accounting_valid": (res["completed_requests"] + res["failed_requests"]) == res["total_requests"],
                    "submission_time_sec": round(float(res["submission_time_sec"]), 6),
                    "completion_time_sec": round(float(res["completion_time_sec"]), 6),
                    "throughput_req_per_sec": round(float(res["throughput_req_per_sec"]), 3),
                    "avg_call_or_callback_ms": round(float(res["avg_execution_call_ms"]), 4),
                    "avg_waiting_ms": round(float(res["avg_waiting_ms"]), 4),
                }
            )

        raw_records = [r.to_record() for r in seq_requests] + [r.to_record() for r in async_requests]
        for rec in raw_records:
            rec["experiment"] = "E_Sequential_vs_Async"
            rec["seed"] = seed

        raw_df = pd.DataFrame(raw_records)
        summary_df = pd.DataFrame(summary_rows)

        raw_df.to_csv(self.results_dir / "exp_e_seq_async_raw.csv", index=False)
        summary_df.to_csv(self.results_dir / "exp_e_seq_async_summary.csv", index=False)
        return summary_df, raw_df

    def run_all(self) -> Dict[str, pd.DataFrame]:
        """Execute all five experiments sequentially and export CSV artifacts."""
        exp_a_sum, exp_a_disp, _ = self.run_fairness_stress_test()
        exp_b_sum, _ = self.run_realistic_arrivals()
        exp_c_sum, _ = self.run_sustained_load()
        exp_d_sum, exp_d_trials = self.run_high_contention_trials()
        exp_e_sum, _ = self.run_seq_async_benchmark()
        return {
            "exp_a_summary": exp_a_sum,
            "exp_a_dispatches": exp_a_disp,
            "exp_b_summary": exp_b_sum,
            "exp_c_summary": exp_c_sum,
            "exp_d_summary": exp_d_sum,
            "exp_d_trials": exp_d_trials,
            "exp_e_summary": exp_e_sum,
        }
