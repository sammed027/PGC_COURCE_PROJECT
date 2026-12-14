"""Round Robin (RR) scheduler rotating fairly across populated model queues."""

from typing import Deque, Dict, Optional

from backend.config import MODEL_NAMES
from backend.queue.request import InferenceRequest
from backend.scheduler.base import BaseScheduler


class RoundRobinScheduler(BaseScheduler):
    """Cycles across Model A, Model B, and Model C, skipping empty queues."""

    name: str = "Round Robin"

    def __init__(self, model_names: tuple[str, ...] = MODEL_NAMES) -> None:
        super().__init__(model_names=model_names)
        self._next_index: int = 0

    def select_next_model(
        self, queues: Dict[str, Deque[InferenceRequest]]
    ) -> Optional[str]:
        n = len(self.model_names)
        if n == 0:
            return None

        for offset in range(n):
            idx = (self._next_index + offset) % n
            candidate = self.model_names[idx]
            if queues.get(candidate):
                self._next_index = (idx + 1) % n
                return candidate

        return None

    def reset(self) -> None:
        super().reset()
        self._next_index = 0
