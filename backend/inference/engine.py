"""OpenVINO inference engine with automatic GPU detection, sequential inference,
and AsyncInferQueue asynchronous execution.

Technical Measurement Distinction:
1. Sequential Inference Path:
   Executes one request at a time on the scheduler worker thread using
   `InferRequest.infer()`. It does NOT execute multiple GPU kernels concurrently.
   Recorded `execution_call_time` measures host-side call latency (Python binding,
   tensor copy, OpenVINO runtime scheduling, driver submission, and device execution),
   NOT isolated GPU hardware kernel execution time.
2. Asynchronous Inference Path (`AsyncInferQueue`):
   Submits requests via `ov.AsyncInferQueue.start_async()` and awaits callbacks via
   `wait_all()`. Recorded latency reflects host submission-to-callback duration,
   allowing host preparation and device execution pipelining across queue jobs.
"""

from dataclasses import dataclass, field
import threading
import time
from typing import Dict, List, Optional, Sequence
import numpy as np
import openvino as ov

from backend.config import DEFAULT_WARMUP_REQUESTS, MODEL_NAMES, MODEL_SPECS
from backend.models.synthetic_models import (
    build_all_synthetic_models,
    generate_model_input,
    validate_model_input,
)
from backend.queue.request import InferenceRequest, RequestStatus
from backend.queue.request_manager import RequestManager


@dataclass
class DeviceReport:
    """Summary of OpenVINO runtime and selected execution devices."""

    openvino_version: str
    available_devices: List[str]
    device_full_names: Dict[str, str]
    requested_device: str
    selected_device: str
    actual_execution_devices: Dict[str, str] = field(default_factory=dict)
    fallback_used: bool = False
    fallback_reason: str = ""


class OpenVINOInferenceEngine:
    """Manages OpenVINO Core, device detection, model compilation, and inference."""

    def __init__(
        self,
        preferred_device: str = "AUTO",
        allow_cpu_fallback: bool = True,
        warmup_requests: int = DEFAULT_WARMUP_REQUESTS,
    ) -> None:
        self.core = ov.Core()
        self.preferred_device = preferred_device.upper()
        self.allow_cpu_fallback = allow_cpu_fallback
        self.warmup_requests = max(0, int(warmup_requests))

        self.available_devices: List[str] = list(self.core.available_devices)
        self.device_full_names: Dict[str, str] = self._query_device_names()

        self.selected_device: str = ""
        self.fallback_used: bool = False
        self.fallback_reason: str = ""

        self.raw_models: Dict[str, ov.Model] = build_all_synthetic_models()
        self.compiled_models: Dict[str, ov.CompiledModel] = {}
        self.infer_requests: Dict[str, ov.InferRequest] = {}
        self.actual_execution_devices: Dict[str, str] = {}
        self._infer_lock = threading.Lock()
        self.warmup_completed: bool = False

        self._initialize_and_compile()
        if self.warmup_requests > 0:
            self.warmup(self.warmup_requests)

    def _query_device_names(self) -> Dict[str, str]:
        names: Dict[str, str] = {}
        for dev in self.available_devices:
            try:
                names[dev] = str(self.core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                names[dev] = dev
        return names

    def _choose_target_device(self) -> str:
        has_gpu = any(dev == "GPU" or dev.startswith("GPU.") for dev in self.available_devices)
        has_cpu = "CPU" in self.available_devices

        if self.preferred_device in ("AUTO", "GPU"):
            if has_gpu:
                return "GPU"
            if self.allow_cpu_fallback and has_cpu:
                self.fallback_used = True
                self.fallback_reason = "GPU device not detected by OpenVINO; fell back to CPU."
                return "CPU"
            raise RuntimeError(
                f"Requested GPU execution, but available devices are {self.available_devices} "
                "and CPU fallback is disabled."
            )

        if self.preferred_device == "CPU":
            if has_cpu:
                return "CPU"
            raise RuntimeError(f"Requested CPU execution, but available devices are {self.available_devices}.")

        if self.preferred_device in self.available_devices:
            return self.preferred_device

        if self.allow_cpu_fallback and has_cpu:
            self.fallback_used = True
            self.fallback_reason = (
                f"Requested device '{self.preferred_device}' unavailable; fell back to CPU."
            )
            return "CPU"

        raise RuntimeError(
            f"Requested device '{self.preferred_device}' not found in {self.available_devices}."
        )

    def _compile_all_for_device(self, device: str) -> None:
        compiled: Dict[str, ov.CompiledModel] = {}
        requests: Dict[str, ov.InferRequest] = {}
        actual_devs: Dict[str, str] = {}

        for name in MODEL_NAMES:
            cm = self.core.compile_model(self.raw_models[name], device)
            compiled[name] = cm
            requests[name] = cm.create_infer_request()
            try:
                exec_devs = cm.get_property("EXECUTION_DEVICES")
                actual_devs[name] = (
                    ", ".join(str(d) for d in exec_devs)
                    if isinstance(exec_devs, (list, tuple))
                    else str(exec_devs)
                )
            except Exception:
                actual_devs[name] = device

        self.compiled_models = compiled
        self.infer_requests = requests
        self.actual_execution_devices = actual_devs
        self.selected_device = device

    def _initialize_and_compile(self) -> None:
        target_device = self._choose_target_device()
        try:
            self._compile_all_for_device(target_device)
        except Exception as exc:
            if target_device != "CPU" and self.allow_cpu_fallback and "CPU" in self.available_devices:
                self.fallback_used = True
                self.fallback_reason = (
                    f"Compilation on {target_device} failed ({exc}); fell back to CPU."
                )
                self._compile_all_for_device("CPU")
            else:
                raise RuntimeError(
                    f"Failed to compile models on device '{target_device}': {exc}"
                ) from exc

    def warmup(self, requests_per_model: int = DEFAULT_WARMUP_REQUESTS) -> Dict[str, float]:
        """Run warm-up inferences per model to initialize kernels/caches before measurement."""
        timings_ms: Dict[str, float] = {}
        rng = np.random.default_rng(999)
        for name in MODEL_NAMES:
            start = time.perf_counter()
            infer_req = self.infer_requests[name]
            for _ in range(max(1, requests_per_model)):
                sample = generate_model_input(name, rng=rng)
                infer_req.infer({0: sample})
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            timings_ms[name] = elapsed_ms
        self.warmup_completed = True
        return timings_ms

    def get_device_report(self) -> DeviceReport:
        """Return structured metadata on OpenVINO version and actual execution devices."""
        return DeviceReport(
            openvino_version=str(ov.__version__),
            available_devices=list(self.available_devices),
            device_full_names=dict(self.device_full_names),
            requested_device=self.preferred_device,
            selected_device=self.selected_device,
            actual_execution_devices=dict(self.actual_execution_devices),
            fallback_used=self.fallback_used,
            fallback_reason=self.fallback_reason,
        )

    def get_primary_execution_device_label(self) -> str:
        """Human-readable label combining OpenVINO execution device and full hardware name."""
        exec_dev = next(iter(self.actual_execution_devices.values()), self.selected_device)
        base_dev = exec_dev.split(".")[0]
        full_name = self.device_full_names.get(base_dev, self.device_full_names.get(self.selected_device, ""))
        if full_name:
            return f"{exec_dev} ({full_name})"
        return exec_dev

    def infer_sequential(
        self,
        request: InferenceRequest,
        request_manager: Optional[RequestManager] = None,
    ) -> InferenceRequest:
        """Execute a single request sequentially on the compiled model.

        Records host-side execution-call duration (started_at -> completed_at).
        Exceptions are captured onto the request and never silently ignored.
        """
        device_label = self.actual_execution_devices.get(
            request.model_name, self.selected_device
        )

        if request_manager is not None:
            request_manager.mark_running(request, device=device_label)
        else:
            request.status = RequestStatus.RUNNING
            request.started_at = time.perf_counter()
            request.execution_device = device_label

        try:
            validated_input = validate_model_input(request.model_name, request.input_data)
            with self._infer_lock:
                infer_req = self.infer_requests[request.model_name]
                infer_req.infer({0: validated_input})
                output = np.array(infer_req.get_output_tensor(0).data, copy=True)

            if request_manager is not None:
                request_manager.mark_completed(request, output_data=output, device=device_label)
            else:
                request.completed_at = time.perf_counter()
                request.output_data = output
                request.status = RequestStatus.COMPLETED
        except Exception as exc:
            if request_manager is not None:
                request_manager.mark_failed(request, error_message=str(exc), device=device_label)
            else:
                request.completed_at = time.perf_counter()
                request.error_message = str(exc)
                request.status = RequestStatus.FAILED

        return request

    def run_sequential_batch(self, requests: Sequence[InferenceRequest]) -> Dict[str, object]:
        """Run a pre-built list of requests sequentially and return benchmark metrics."""
        start = time.perf_counter()
        submit_start = start
        for req in requests:
            if req.created_at <= 0:
                req.created_at = start
        submit_end = time.perf_counter()

        for req in requests:
            self.infer_sequential(req, request_manager=None)
        end = time.perf_counter()

        completed = sum(1 for r in requests if r.status == RequestStatus.COMPLETED)
        failed = sum(1 for r in requests if r.status == RequestStatus.FAILED)
        total_time = max(1e-9, end - start)
        exec_times_ms = [
            r.execution_call_time_sec * 1000.0
            for r in requests
            if r.execution_call_time_sec is not None
        ]
        wait_times_ms = [
            r.waiting_time_sec * 1000.0
            for r in requests
            if r.waiting_time_sec is not None
        ]

        return {
            "mode": "Sequential (InferRequest.infer)",
            "execution_device": self.get_primary_execution_device_label(),
            "total_requests": len(requests),
            "completed_requests": completed,
            "failed_requests": failed,
            "submission_time_sec": submit_end - submit_start,
            "completion_time_sec": total_time,
            "throughput_req_per_sec": completed / total_time,
            "avg_execution_call_ms": float(np.mean(exec_times_ms)) if exec_times_ms else 0.0,
            "avg_waiting_ms": float(np.mean(wait_times_ms)) if wait_times_ms else 0.0,
            "num_async_jobs": 1,
        }

    def run_async_benchmark(
        self,
        requests: Sequence[InferenceRequest],
        num_jobs: int = 4,
    ) -> Dict[str, object]:
        """Execute requests through OpenVINO AsyncInferQueue and capture submission/completion times.

        Each model gets an AsyncInferQueue(compiled_model, jobs=num_jobs).
        Callbacks capture completion timestamp and output tensor copy or error details.
        """
        async_queues: Dict[str, ov.AsyncInferQueue] = {}
        callback_lock = threading.Lock()

        def make_callback(model_name: str):
            device_label = self.actual_execution_devices.get(model_name, self.selected_device)

            def _on_complete(infer_request: ov.InferRequest, req_obj: InferenceRequest) -> None:
                done_ts = time.perf_counter()
                try:
                    out = np.array(infer_request.get_output_tensor(0).data, copy=True)
                    with callback_lock:
                        req_obj.completed_at = done_ts
                        req_obj.output_data = out
                        req_obj.execution_device = device_label
                        req_obj.status = RequestStatus.COMPLETED
                except Exception as exc:
                    with callback_lock:
                        req_obj.completed_at = done_ts
                        req_obj.error_message = str(exc)
                        req_obj.execution_device = device_label
                        req_obj.status = RequestStatus.FAILED

            return _on_complete

        for name in MODEL_NAMES:
            q = ov.AsyncInferQueue(self.compiled_models[name], jobs=max(1, int(num_jobs)))
            q.set_callback(make_callback(name))
            async_queues[name] = q

        overall_start = time.perf_counter()
        submission_start = overall_start

        for req in requests:
            device_label = self.actual_execution_devices.get(req.model_name, self.selected_device)
            req.execution_device = device_label
            try:
                validated = validate_model_input(req.model_name, req.input_data)
                req.started_at = time.perf_counter()
                req.status = RequestStatus.RUNNING
                async_queues[req.model_name].start_async({0: validated}, userdata=req)
            except Exception as exc:
                req.completed_at = time.perf_counter()
                req.error_message = str(exc)
                req.status = RequestStatus.FAILED

        submission_end = time.perf_counter()

        for q in async_queues.values():
            q.wait_all()

        overall_end = time.perf_counter()

        completed = sum(1 for r in requests if r.status == RequestStatus.COMPLETED)
        failed = sum(1 for r in requests if r.status == RequestStatus.FAILED)
        total_time = max(1e-9, overall_end - overall_start)

        sub_to_cb_ms = [
            (r.completed_at - r.started_at) * 1000.0
            for r in requests
            if r.started_at is not None and r.completed_at is not None
        ]
        wait_ms = [
            (r.started_at - r.created_at) * 1000.0
            for r in requests
            if r.started_at is not None and r.created_at is not None
        ]

        return {
            "mode": f"Asynchronous (AsyncInferQueue, jobs={max(1, int(num_jobs))})",
            "execution_device": self.get_primary_execution_device_label(),
            "total_requests": len(requests),
            "completed_requests": completed,
            "failed_requests": failed,
            "submission_time_sec": submission_end - submission_start,
            "completion_time_sec": total_time,
            "throughput_req_per_sec": completed / total_time,
            "avg_execution_call_ms": float(np.mean(sub_to_cb_ms)) if sub_to_cb_ms else 0.0,
            "avg_waiting_ms": float(np.mean(wait_ms)) if wait_ms else 0.0,
            "num_async_jobs": max(1, int(num_jobs)),
        }
