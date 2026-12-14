"""First Come First Served (FCFS) scheduler preserving global FIFO arrival order."""

from typing import Deque, Dict, Optional

from backend.config import MODEL_NAMES
from backend.queue.request import InferenceRequest
from backend.scheduler.base import BaseScheduler


class FCFSScheduler(BaseScheduler):
    """Selects the globally earliest arriving request across all non-empty model queues."""

    name: str = "FCFS"

    def __init__(self, model_names: tuple[str, ...] = MODEL_NAMES) -> None:
        super().__init__(model_names=model_names)

    def select_next_model(
        self, queues: Dict[str, Deque[InferenceRequest]]
    ) -> Optional[str]:
        earliest_model: Optional[str] = None
        earliest_key: Optional[tuple[float, int]] = None

        for model_name in self.model_names:
            q = queues.get(model_name)
            if not q:
                continue
            head = q[0]
            key = (head.created_at, head.arrival_seq)
            if earliest_key is None or key < earliest_key:
                earliest_key = key
                earliest_model = model_name

        return earliest_model
