"""Weighted Round Robin (WRR) scheduler supporting configurable per-model weights."""

from typing import Deque, Dict, Optional

from backend.config import DEFAULT_WRR_WEIGHTS, MODEL_NAMES
from backend.queue.request import InferenceRequest
from backend.scheduler.base import BaseScheduler


class WeightedRoundRobinScheduler(BaseScheduler):
    """Dispatches requests proportionally to configured positive integer model weights."""

    name: str = "Weighted Round Robin"

    def __init__(
        self,
        weights: Optional[Dict[str, int]] = None,
        model_names: tuple[str, ...] = MODEL_NAMES,
    ) -> None:
        super().__init__(model_names=model_names)
        configured = dict(DEFAULT_WRR_WEIGHTS if weights is None else weights)
        self.weights: Dict[str, int] = self._validate_weights(configured)
        self._current_index: int = 0
        self._remaining_quota: int = (
            self.weights[self.model_names[0]] if self.model_names else 0
        )

    def _validate_weights(self, weights: Dict[str, int]) -> Dict[str, int]:
        validated: Dict[str, int] = {}
        for model_name in self.model_names:
            if model_name not in weights:
                raise ValueError(f"Missing WRR weight for '{model_name}'.")
            w = weights[model_name]
            if not isinstance(w, int) or isinstance(w, bool) or w < 1:
                raise ValueError(
                    f"WRR weight for '{model_name}' must be an integer >= 1, got {w!r}."
                )
            validated[model_name] = w
        return validated

    def update_weights(self, new_weights: Dict[str, int]) -> None:
        """Update model weights and reset cycle state."""
        self.weights = self._validate_weights(new_weights)
        self.reset()

    def select_next_model(
        self, queues: Dict[str, Deque[InferenceRequest]]
    ) -> Optional[str]:
        n = len(self.model_names)
        if n == 0:
            return None

        for _ in range(n):
            candidate = self.model_names[self._current_index]
            if queues.get(candidate) and self._remaining_quota > 0:
                self._remaining_quota -= 1
                if self._remaining_quota == 0:
                    self._current_index = (self._current_index + 1) % n
                    self._remaining_quota = self.weights[self.model_names[self._current_index]]
                return candidate

            self._current_index = (self._current_index + 1) % n
            self._remaining_quota = self.weights[self.model_names[self._current_index]]

        return None

    def reset(self) -> None:
        super().reset()
        self._current_index = 0
        self._remaining_quota = (
            self.weights[self.model_names[0]] if self.model_names else 0
        )
