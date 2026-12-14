"""Abstract base class for multi-model inference schedulers."""

from abc import ABC, abstractmethod
from collections import deque
from typing import Deque, Dict, List, Optional

from backend.config import MODEL_NAMES
from backend.queue.request import InferenceRequest
from backend.queue.request_manager import RequestManager


class BaseScheduler(ABC):
    """Base interface for scheduling algorithms operating on per-model queues."""

    name: str = "Base"

    def __init__(self, model_names: tuple[str, ...] = MODEL_NAMES) -> None:
        self.model_names: tuple[str, ...] = tuple(model_names)
        self.dispatch_history: List[Dict[str, object]] = []

    @abstractmethod
    def select_next_model(
        self, queues: Dict[str, Deque[InferenceRequest]]
    ) -> Optional[str]:
        """Select the next model name whose queue head should be dispatched."""

    def dispatch_next(
        self, request_manager: RequestManager
    ) -> Optional[InferenceRequest]:
        """Atomically select and pop the next request, logging the dispatch decision."""
        captured_snapshot: Dict[str, int] = {}

        def _selector(queues: Dict[str, Deque[InferenceRequest]]) -> Optional[str]:
            nonlocal captured_snapshot
            captured_snapshot = {m: len(queues[m]) for m in self.model_names}
            return self.select_next_model(queues)

        req = request_manager.select_and_pop(_selector)
        if req is not None:
            req.scheduler_name = self.name
            self.dispatch_history.append(
                {
                    "dispatch_order": req.dispatch_order,
                    "request_id": req.request_id,
                    "model_name": req.model_name,
                    "arrival_seq": req.arrival_seq,
                    "scheduler_name": self.name,
                    **{f"q_{m.replace(' ', '_')}": captured_snapshot[m] for m in self.model_names},
                }
            )
        return req

    def reset(self) -> None:
        """Reset scheduler internal state and dispatch history."""
        self.dispatch_history.clear()

    def get_dispatch_counts(self, limit: Optional[int] = None) -> Dict[str, int]:
        """Count dispatched requests per model, optionally limited to first N decisions."""
        records = self.dispatch_history[:limit] if limit is not None else self.dispatch_history
        counts = {m: 0 for m in self.model_names}
        for rec in records:
            m = str(rec["model_name"])
            counts[m] = counts.get(m, 0) + 1
        return counts
