"""Tests for FCFS, Round Robin, and Weighted Round Robin schedulers."""

import numpy as np
import pytest

from backend.models.synthetic_models import generate_model_input
from backend.queue.request_manager import RequestManager
from backend.scheduler import (
    FCFSScheduler,
    RoundRobinScheduler,
    WeightedRoundRobinScheduler,
    create_scheduler,
)


def _populate_grouped(qm: RequestManager, per_model: int) -> None:
    rng = np.random.default_rng(10)
    t = 100.0
    for m in ["Model A", "Model B", "Model C"]:
        for _ in range(per_model):
            t += 0.001
            qm.submit_request(m, generate_model_input(m, rng=rng), created_at=t)


def test_fcfs_preserves_global_arrival_order() -> None:
    qm = RequestManager()
    rng = np.random.default_rng(1)
    order = ["Model B", "Model A", "Model C", "Model B", "Model A"]
    for i, m in enumerate(order):
        qm.submit_request(m, generate_model_input(m, rng=rng), created_at=1.0 + i * 0.01)

    sched = FCFSScheduler()
    dispatched_models = []
    while qm.has_pending():
        req = sched.dispatch_next(qm)
        assert req is not None
        dispatched_models.append(req.model_name)
        qm.mark_running(req, "CPU")
        qm.mark_completed(req, np.zeros((1, 2), dtype=np.float32), "CPU")

    assert dispatched_models == order


def test_round_robin_distribution_and_empty_queue_skip() -> None:
    qm = RequestManager()
    _populate_grouped(qm, per_model=10)
    sched = RoundRobinScheduler()

    first_nine = []
    for _ in range(9):
        req = sched.dispatch_next(qm)
        assert req is not None
        first_nine.append(req.model_name)
        qm.mark_running(req, "CPU")
        qm.mark_completed(req, np.zeros((1, 2), dtype=np.float32), "CPU")

    assert first_nine == [
        "Model A", "Model B", "Model C",
        "Model A", "Model B", "Model C",
        "Model A", "Model B", "Model C",
    ]

    # Test skipping empty queues: only Model A and Model C populated
    qm2 = RequestManager()
    rng = np.random.default_rng(2)
    for _ in range(3):
        qm2.submit_request("Model A", generate_model_input("Model A", rng=rng))
        qm2.submit_request("Model C", generate_model_input("Model C", rng=rng))

    sched2 = RoundRobinScheduler()
    seq = []
    while qm2.has_pending():
        req = sched2.dispatch_next(qm2)
        assert req is not None
        seq.append(req.model_name)
    assert seq == ["Model A", "Model C", "Model A", "Model C", "Model A", "Model C"]


def test_weighted_round_robin_proportions_and_validation() -> None:
    qm = RequestManager()
    _populate_grouped(qm, per_model=40)
    sched = WeightedRoundRobinScheduler(weights={"Model A": 2, "Model B": 1, "Model C": 1})

    for _ in range(40):
        req = sched.dispatch_next(qm)
        assert req is not None
        qm.mark_running(req, "CPU")
        qm.mark_completed(req, np.zeros((1, 2), dtype=np.float32), "CPU")

    counts = sched.get_dispatch_counts(limit=40)
    assert counts == {"Model A": 20, "Model B": 10, "Model C": 10}

    # Custom weights 3:2:1 over 12 dispatches
    qm2 = RequestManager()
    _populate_grouped(qm2, per_model=20)
    sched2 = create_scheduler("WRR", weights={"Model A": 3, "Model B": 2, "Model C": 1})
    for _ in range(12):
        sched2.dispatch_next(qm2)
    assert sched2.get_dispatch_counts(limit=12) == {"Model A": 6, "Model B": 4, "Model C": 2}

    # Invalid weights
    with pytest.raises(ValueError):
        WeightedRoundRobinScheduler(weights={"Model A": 0, "Model B": 1, "Model C": 1})
    with pytest.raises(ValueError):
        WeightedRoundRobinScheduler(weights={"Model A": 1, "Model B": 1})
