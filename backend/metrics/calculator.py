"""Aggregated performance and fairness metrics calculator for scheduler runs."""

from typing import Dict, List, Optional, Sequence
import numpy as np

from backend.config import DEFAULT_WRR_WEIGHTS, MODEL_NAMES
from backend.metrics.fairness import jains_fairness_index, weighted_jains_fairness_index
from backend.queue.request import InferenceRequest, RequestStatus


def compute_run_metrics(
    requests: Sequence[InferenceRequest],
    elapsed_sec: float,
    queue_length_samples: Sequence[int],
    weights: Optional[Dict[str, int]] = None,
    model_names: Sequence[str] = MODEL_NAMES,
) -> Dict[str, object]:
    """Compute throughput, latency, queue behavior, accounting, and fairness metrics."""
    total_requests = len(requests)
    completed = [r for r in requests if r.status == RequestStatus.COMPLETED]
    failed = [r for r in requests if r.status == RequestStatus.FAILED]
    completed_count = len(completed)
    failed_count = len(failed)

    safe_elapsed = max(1e-9, float(elapsed_sec))
    throughput = completed_count / safe_elapsed

    wait_ms = [
        r.waiting_time_sec * 1000.0
        for r in requests
        if r.waiting_time_sec is not None and r.status in (RequestStatus.COMPLETED, RequestStatus.FAILED)
    ]
    exec_ms = [
        r.execution_call_time_sec * 1000.0
        for r in completed
        if r.execution_call_time_sec is not None
    ]
    turn_ms = [
        r.turnaround_time_sec * 1000.0
        for r in completed
        if r.turnaround_time_sec is not None
    ]

    q_samples: List[int] = [int(q) for q in queue_length_samples] if queue_length_samples else [0]
    max_q = max(q_samples)
    avg_q = float(np.mean(q_samples))

    dispatch_counts = {m: 0 for m in model_names}
    completed_per_model = {m: 0 for m in model_names}
    failed_per_model = {m: 0 for m in model_names}

    for r in requests:
        if r.dispatch_order is not None:
            dispatch_counts[r.model_name] = dispatch_counts.get(r.model_name, 0) + 1
        if r.status == RequestStatus.COMPLETED:
            completed_per_model[r.model_name] = completed_per_model.get(r.model_name, 0) + 1
        elif r.status == RequestStatus.FAILED:
            failed_per_model[r.model_name] = failed_per_model.get(r.model_name, 0) + 1

    active_weights = weights if weights is not None else DEFAULT_WRR_WEIGHTS
    equal_fairness = jains_fairness_index([dispatch_counts[m] for m in model_names])
    weighted_fairness = weighted_jains_fairness_index(
        dispatch_counts=dispatch_counts,
        weights=active_weights,
        model_names=model_names,
    )

    return {
        "total_requests": total_requests,
        "completed_requests": completed_count,
        "failed_requests": failed_count,
        "accounted_requests": completed_count + failed_count,
        "accounting_valid": (completed_count + failed_count) == total_requests,
        "elapsed_sec": float(elapsed_sec),
        "throughput_req_per_sec": throughput,
        "avg_waiting_time_ms": float(np.mean(wait_ms)) if wait_ms else 0.0,
        "p95_waiting_time_ms": float(np.percentile(wait_ms, 95)) if wait_ms else 0.0,
        "avg_execution_call_time_ms": float(np.mean(exec_ms)) if exec_ms else 0.0,
        "p95_execution_call_time_ms": float(np.percentile(exec_ms, 95)) if exec_ms else 0.0,
        "avg_turnaround_time_ms": float(np.mean(turn_ms)) if turn_ms else 0.0,
        "max_sampled_queue_length": int(max_q),
        "avg_sampled_queue_length": avg_q,
        "jains_fairness_index": equal_fairness,
        "weighted_fairness_index": weighted_fairness,
        "dispatch_counts": dispatch_counts,
        "completed_per_model": completed_per_model,
        "failed_per_model": failed_per_model,
    }
