"""Tests for Jain's fairness index, weighted fairness, and run metric calculations."""

import numpy as np
import pytest

from backend.metrics import (
    compute_run_metrics,
    jains_fairness_index,
    weighted_jains_fairness_index,
)
from backend.queue.request import InferenceRequest, RequestStatus


def test_jains_fairness_index_values() -> None:
    # Perfect equality across 3 models -> 1.0
    assert jains_fairness_index([10, 10, 10]) == pytest.approx(1.0)
    # Single model monopoly across 3 models -> 1/3
    assert jains_fairness_index([40, 0, 0]) == pytest.approx(1.0 / 3.0)
    # 20, 10, 10 -> (40)^2 / (3 * (400 + 100 + 100)) = 1600 / 1800 = 8/9
    assert jains_fairness_index([20, 10, 10]) == pytest.approx(8.0 / 9.0)
    # Empty or zeros
    assert jains_fairness_index([]) == 0.0
    assert jains_fairness_index([0, 0, 0]) == 0.0

    with pytest.raises(ValueError):
        jains_fairness_index([10, -1, 5])


def test_weighted_jains_fairness_index() -> None:
    counts = {"Model A": 20, "Model B": 10, "Model C": 10}
    weights = {"Model A": 2, "Model B": 1, "Model C": 1}
    assert weighted_jains_fairness_index(counts, weights) == pytest.approx(1.0)

    unbalanced = {"Model A": 40, "Model B": 0, "Model C": 0}
    assert weighted_jains_fairness_index(unbalanced, weights) == pytest.approx(1.0 / 3.0)


def test_compute_run_metrics() -> None:
    reqs = []
    # 2 completed, 1 failed
    r1 = InferenceRequest(
        request_id="REQ-1",
        model_name="Model A",
        input_data=np.zeros((1, 4), dtype=np.float32),
        created_at=0.0,
        started_at=0.002,
        completed_at=0.005,
        status=RequestStatus.COMPLETED,
        dispatch_order=1,
    )
    r2 = InferenceRequest(
        request_id="REQ-2",
        model_name="Model B",
        input_data=np.zeros((1, 8), dtype=np.float32),
        created_at=0.0,
        started_at=0.004,
        completed_at=0.010,
        status=RequestStatus.COMPLETED,
        dispatch_order=2,
    )
    r3 = InferenceRequest(
        request_id="REQ-3",
        model_name="Model C",
        input_data=np.zeros((1, 16), dtype=np.float32),
        created_at=0.0,
        started_at=0.006,
        completed_at=0.007,
        status=RequestStatus.FAILED,
        dispatch_order=3,
        error_message="Test error",
    )
    reqs.extend([r1, r2, r3])

    metrics = compute_run_metrics(
        requests=reqs,
        elapsed_sec=0.5,
        queue_length_samples=[3, 2, 1, 0],
    )

    assert metrics["completed_requests"] == 2
    assert metrics["failed_requests"] == 1
    assert metrics["accounting_valid"] is True
    assert metrics["throughput_req_per_sec"] == pytest.approx(4.0)
    assert metrics["avg_waiting_time_ms"] == pytest.approx(4.0)
    assert metrics["avg_execution_call_time_ms"] == pytest.approx(4.5)
    assert metrics["max_sampled_queue_length"] == 3
    assert metrics["avg_sampled_queue_length"] == pytest.approx(1.5)
    assert metrics["jains_fairness_index"] == pytest.approx(1.0)
