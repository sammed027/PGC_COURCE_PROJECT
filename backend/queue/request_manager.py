"""Thread-safe multi-model request queue manager with strict request accounting."""

from collections import deque
import threading
import time
from typing import Callable, Deque, Dict, List, Optional
import numpy as np

from backend.config import MODEL_NAMES
from backend.models.synthetic_models import validate_model_input
from backend.queue.request import InferenceRequest, RequestStatus


class RequestManager:
    """Manages separate thread-safe FIFO queues for Model A, Model B, and Model C.

    Ensures zero silent request loss via atomic queue operations and full lifecycle
    accounting across PENDING, DISPATCHED, RUNNING, COMPLETED, and FAILED states.
    """

    def __init__(self, model_names: tuple[str, ...] = MODEL_NAMES) -> None:
        self.model_names: tuple[str, ...] = tuple(model_names)
        self._lock = threading.RLock()
        self._not_empty = threading.Condition(self._lock)
        self._queues: Dict[str, Deque[InferenceRequest]] = {
            name: deque() for name in self.model_names
        }
        self._all_requests: Dict[str, InferenceRequest] = {}
        self._seq_counter: int = 0
        self._dispatch_counter: int = 0
        self._submitted_counts: Dict[str, int] = {name: 0 for name in self.model_names}
        self._dispatched_counts: Dict[str, int] = {name: 0 for name in self.model_names}
        self._completed_counts: Dict[str, int] = {name: 0 for name in self.model_names}
        self._failed_counts: Dict[str, int] = {name: 0 for name in self.model_names}
        self._in_flight: int = 0

    def submit_request(
        self,
        model_name: str,
        input_data: np.ndarray,
        validate: bool = True,
        created_at: Optional[float] = None,
        scheduler_name: str = "",
        trial_id: Optional[int] = None,
    ) -> InferenceRequest:
        """Create and enqueue a validated request into its model-specific queue."""
        if model_name not in self._queues:
            raise ValueError(
                f"Unknown model '{model_name}'. Expected one of {self.model_names}."
            )

        prepared_input = (
            validate_model_input(model_name, input_data)
            if validate
            else np.asarray(input_data, dtype=np.float32)
        )

        with self._lock:
            self._seq_counter += 1
            seq = self._seq_counter
            req_id = f"REQ-{seq:06d}"
            req = InferenceRequest(
                request_id=req_id,
                model_name=model_name,
                input_data=prepared_input,
                arrival_seq=seq,
                created_at=created_at if created_at is not None else time.perf_counter(),
                scheduler_name=scheduler_name,
                trial_id=trial_id,
            )
            self._queues[model_name].append(req)
            self._all_requests[req_id] = req
            self._submitted_counts[model_name] += 1
            self._not_empty.notify_all()
            return req

    def submit_failed_request(
        self,
        model_name: str,
        raw_input: object,
        error_message: str,
        scheduler_name: str = "",
        trial_id: Optional[int] = None,
    ) -> InferenceRequest:
        """Record a malformed or rejected request explicitly so no submission is lost."""
        target_model = model_name if model_name in self._queues else self.model_names[0]
        with self._lock:
            self._seq_counter += 1
            seq = self._seq_counter
            req_id = f"REQ-{seq:06d}"
            now = time.perf_counter()
            req = InferenceRequest(
                request_id=req_id,
                model_name=model_name,
                input_data=np.empty((0,), dtype=np.float32)
                if raw_input is None
                else np.asarray(raw_input, dtype=np.float32)
                if isinstance(raw_input, np.ndarray)
                else np.empty((0,), dtype=np.float32),
                arrival_seq=seq,
                created_at=now,
                completed_at=now,
                status=RequestStatus.FAILED,
                error_message=error_message,
                scheduler_name=scheduler_name,
                trial_id=trial_id,
            )
            self._all_requests[req_id] = req
            self._submitted_counts.setdefault(target_model, 0)
            self._failed_counts.setdefault(target_model, 0)
            self._submitted_counts[target_model] += 1
            self._failed_counts[target_model] += 1
            return req

    def pop_from_model(self, model_name: str) -> Optional[InferenceRequest]:
        """Atomically pop the oldest pending request from a specific model queue."""
        with self._lock:
            queue = self._queues.get(model_name)
            if not queue:
                return None
            req = queue.popleft()
            self._dispatch_counter += 1
            req.dispatch_order = self._dispatch_counter
            req.dispatched_at = time.perf_counter()
            req.status = RequestStatus.DISPATCHED
            self._dispatched_counts[model_name] += 1
            self._in_flight += 1
            return req

    def select_and_pop(
        self,
        selector_fn: Callable[[Dict[str, Deque[InferenceRequest]]], Optional[str]],
    ) -> Optional[InferenceRequest]:
        """Atomically inspect non-empty queues, pick a model name, and pop its head."""
        with self._lock:
            chosen_model = selector_fn(self._queues)
            if chosen_model is None:
                return None
            return self.pop_from_model(chosen_model)

    def mark_running(self, request: InferenceRequest, device: str = "") -> None:
        """Transition a dispatched request to RUNNING state."""
        with self._lock:
            request.status = RequestStatus.RUNNING
            request.started_at = time.perf_counter()
            if device:
                request.execution_device = device

    def mark_completed(
        self,
        request: InferenceRequest,
        output_data: np.ndarray,
        device: str,
        completed_at: Optional[float] = None,
    ) -> None:
        """Transition an in-flight request to COMPLETED state with output capture."""
        with self._lock:
            request.completed_at = (
                completed_at if completed_at is not None else time.perf_counter()
            )
            request.output_data = np.array(output_data, copy=True)
            request.execution_device = device
            request.status = RequestStatus.COMPLETED
            self._completed_counts[request.model_name] += 1
            self._in_flight = max(0, self._in_flight - 1)

    def mark_failed(
        self,
        request: InferenceRequest,
        error_message: str,
        device: str = "",
        completed_at: Optional[float] = None,
    ) -> None:
        """Transition an in-flight or queued request to FAILED state with diagnostics."""
        with self._lock:
            was_pending = request.status == RequestStatus.PENDING
            if was_pending and request in self._queues.get(request.model_name, ()):
                self._queues[request.model_name].remove(request)
            else:
                self._in_flight = max(0, self._in_flight - 1)

            request.completed_at = (
                completed_at if completed_at is not None else time.perf_counter()
            )
            request.error_message = str(error_message)
            if device:
                request.execution_device = device
            request.status = RequestStatus.FAILED
            self._failed_counts[request.model_name] += 1

    def get_queue_sizes(self) -> Dict[str, int]:
        """Return current pending request count for each model queue."""
        with self._lock:
            return {name: len(self._queues[name]) for name in self.model_names}

    def get_total_queued(self) -> int:
        """Return total number of currently queued requests across all models."""
        with self._lock:
            return sum(len(q) for q in self._queues.values())

    def has_pending(self) -> bool:
        """Return True if at least one model queue has pending requests."""
        with self._lock:
            return any(len(q) > 0 for q in self._queues.values())

    def wait_for_requests(self, timeout: float = 0.05) -> bool:
        """Block until a request is available or timeout expires."""
        with self._not_empty:
            if self.has_pending():
                return True
            self._not_empty.wait(timeout=timeout)
            return self.has_pending()

    def notify(self) -> None:
        """Wake up waiting consumer threads."""
        with self._not_empty:
            self._not_empty.notify_all()

    def get_all_requests(self) -> List[InferenceRequest]:
        """Return all tracked requests in insertion order."""
        with self._lock:
            return list(self._all_requests.values())

    def get_accounting_snapshot(self) -> Dict[str, object]:
        """Return exact request lifecycle counts and conservation validation."""
        with self._lock:
            submitted = sum(self._submitted_counts.values())
            dispatched = sum(self._dispatched_counts.values())
            completed = sum(self._completed_counts.values())
            failed = sum(self._failed_counts.values())
            queued = sum(len(q) for q in self._queues.values())
            in_flight = self._in_flight
            accounted = completed + failed + queued + in_flight
            return {
                "submitted": submitted,
                "dispatched": dispatched,
                "completed": completed,
                "failed": failed,
                "queued": queued,
                "in_flight": in_flight,
                "accounted_total": accounted,
                "is_accounted": submitted == accounted,
                "all_finished": (submitted == completed + failed) and queued == 0 and in_flight == 0,
                "per_model_submitted": dict(self._submitted_counts),
                "per_model_dispatched": dict(self._dispatched_counts),
                "per_model_completed": dict(self._completed_counts),
                "per_model_failed": dict(self._failed_counts),
                "per_model_queued": {n: len(self._queues[n]) for n in self.model_names},
            }

    def validate_accounting(self, expected_requests: Optional[int] = None) -> None:
        """Raise RuntimeError if any request was silently dropped or unaccounted for."""
        snap = self.get_accounting_snapshot()
        if not snap["is_accounted"]:
            raise RuntimeError(
                f"Request accounting mismatch: submitted={snap['submitted']} "
                f"!= accounted={snap['accounted_total']}"
            )
        if expected_requests is not None and snap["submitted"] != expected_requests:
            raise RuntimeError(
                f"Expected {expected_requests} submitted requests, got {snap['submitted']}."
            )
        if not snap["all_finished"]:
            raise RuntimeError(
                f"Incomplete requests detected: completed={snap['completed']}, "
                f"failed={snap['failed']}, queued={snap['queued']}, in_flight={snap['in_flight']}."
            )
