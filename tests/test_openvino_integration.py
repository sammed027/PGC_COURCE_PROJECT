"""Integration tests executing real OpenVINO compilation and inference on available devices."""

import numpy as np

from backend.config import MODEL_NAMES
from backend.inference.engine import OpenVINOInferenceEngine
from backend.models.synthetic_models import generate_model_input
from backend.queue.request import InferenceRequest, RequestStatus
from backend.queue.request_manager import RequestManager


def test_openvino_device_detection_and_compilation() -> None:
    engine = OpenVINOInferenceEngine(preferred_device="AUTO", warmup_requests=2)
    report = engine.get_device_report()

    assert len(report.available_devices) >= 1
    assert set(engine.compiled_models.keys()) == set(MODEL_NAMES)
    assert engine.warmup_completed is True

    if any(d == "GPU" or d.startswith("GPU.") for d in report.available_devices):
        assert report.selected_device == "GPU"
        for m in MODEL_NAMES:
            assert "GPU" in report.actual_execution_devices[m]


def test_openvino_sequential_and_error_handling() -> None:
    engine = OpenVINOInferenceEngine(preferred_device="AUTO", warmup_requests=1)
    qm = RequestManager()
    rng = np.random.default_rng(11)

    for m in MODEL_NAMES:
        req = qm.submit_request(m, generate_model_input(m, rng=rng))
        popped = qm.pop_from_model(m)
        assert popped is req
        engine.infer_sequential(popped, request_manager=qm)
        assert popped.status == RequestStatus.COMPLETED
        assert popped.output_data is not None
        assert popped.output_data.shape == (1, 2)
        assert popped.execution_call_time_sec is not None

    # Bad input injected with validate=False must fail cleanly via engine error handling
    bad_req = qm.submit_request("Model A", np.ones((1, 99), dtype=np.float32), validate=False)
    popped_bad = qm.pop_from_model("Model A")
    assert popped_bad is bad_req
    engine.infer_sequential(popped_bad, request_manager=qm)
    assert popped_bad.status == RequestStatus.FAILED
    assert popped_bad.error_message
    qm.validate_accounting(expected_requests=4)


def test_openvino_async_infer_queue_path() -> None:
    engine = OpenVINOInferenceEngine(preferred_device="AUTO", warmup_requests=1)
    rng = np.random.default_rng(12)
    reqs = [
        InferenceRequest(
            request_id=f"ASYNC-{i}",
            model_name=MODEL_NAMES[i % 3],
            input_data=generate_model_input(MODEL_NAMES[i % 3], rng=rng),
        )
        for i in range(15)
    ]
    res = engine.run_async_benchmark(reqs, num_jobs=3)
    assert res["completed_requests"] == 15
    assert res["failed_requests"] == 0
    assert res["throughput_req_per_sec"] > 0.0
