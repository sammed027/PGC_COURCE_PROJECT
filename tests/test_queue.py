"""Tests for request creation, thread-safe queue operations, error handling, and accounting."""

import threading
import numpy as np
import pytest

from backend.models.synthetic_models import generate_model_input
from backend.queue.request import RequestStatus
from backend.queue.request_manager import RequestManager


def test_request_creation_insertion_and_removal() -> None:
    qm = RequestManager()
    x_a = generate_model_input("Model A", seed=1)
    req = qm.submit_request("Model A", x_a)

    assert req.request_id.startswith("REQ-")
    assert req.model_name == "Model A"
    assert req.status == RequestStatus.PENDING
    assert qm.get_queue_sizes() == {"Model A": 1, "Model B": 0, "Model C": 0}

    popped = qm.pop_from_model("Model A")
    assert popped is req
    assert popped.status == RequestStatus.DISPATCHED
    assert qm.get_queue_sizes()["Model A"] == 0

    qm.mark_running(popped, device="CPU")
    assert popped.status == RequestStatus.RUNNING

    qm.mark_completed(popped, output_data=np.zeros((1, 2), dtype=np.float32), device="CPU")
    assert popped.status == RequestStatus.COMPLETED
    qm.validate_accounting(expected_requests=1)


def test_incomplete_request_detection_and_accounting() -> None:
    qm = RequestManager()
    qm.submit_request("Model A", generate_model_input("Model A", seed=2))

    # Pending request still in queue -> validate_accounting must fail
    with pytest.raises(RuntimeError, match="Incomplete requests"):
        qm.validate_accounting(expected_requests=1)

    # Dispatched but not completed -> still incomplete
    req = qm.pop_from_model("Model A")
    assert req is not None
    with pytest.raises(RuntimeError, match="Incomplete requests"):
        qm.validate_accounting(expected_requests=1)

    # Expected count mismatch
    qm.mark_failed(req, error_message="Simulated device fault", device="GPU.0")
    assert req.status == RequestStatus.FAILED
    qm.validate_accounting(expected_requests=1)
    with pytest.raises(RuntimeError, match="Expected 2 submitted"):
        qm.validate_accounting(expected_requests=2)


def test_concurrent_thread_safety() -> None:
    qm = RequestManager()
    total_per_thread = 100
    num_threads = 4
    models = ["Model A", "Model B", "Model C"]

    def _producer(tid: int) -> None:
        rng = np.random.default_rng(100 + tid)
        for i in range(total_per_thread):
            m = models[(tid + i) % 3]
            qm.submit_request(m, generate_model_input(m, rng=rng))

    threads = [threading.Thread(target=_producer, args=(t,)) for t in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    expected = total_per_thread * num_threads
    snap = qm.get_accounting_snapshot()
    assert snap["submitted"] == expected
    assert snap["queued"] == expected

    # Concurrent consumers draining queues
    consumed = 0
    consume_lock = threading.Lock()

    def _consumer() -> None:
        nonlocal consumed
        while True:
            got_any = False
            for m in models:
                req = qm.pop_from_model(m)
                if req is not None:
                    got_any = True
                    qm.mark_running(req, device="CPU")
                    qm.mark_completed(req, np.ones((1, 2), dtype=np.float32), device="CPU")
                    with consume_lock:
                        consumed += 1
            if not got_any and not qm.has_pending():
                break

    consumers = [threading.Thread(target=_consumer) for _ in range(3)]
    for c in consumers:
        c.start()
    for c in consumers:
        c.join()

    assert consumed == expected
    qm.validate_accounting(expected_requests=expected)


def test_failed_submission_recording() -> None:
    qm = RequestManager()
    failed_req = qm.submit_failed_request("Model B", None, "Invalid payload")
    assert failed_req.status == RequestStatus.FAILED
    snap = qm.get_accounting_snapshot()
    assert snap["submitted"] == 1
    assert snap["failed"] == 1
    qm.validate_accounting(expected_requests=1)
