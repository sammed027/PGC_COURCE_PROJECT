"""Factory helper for instantiating schedulers by name."""

from typing import Dict, Optional

from backend.config import MODEL_NAMES
from backend.scheduler.base import BaseScheduler
from backend.scheduler.fcfs import FCFSScheduler
from backend.scheduler.round_robin import RoundRobinScheduler
from backend.scheduler.weighted_round_robin import WeightedRoundRobinScheduler


def create_scheduler(
    scheduler_name: str,
    weights: Optional[Dict[str, int]] = None,
    model_names: tuple[str, ...] = MODEL_NAMES,
) -> BaseScheduler:
    """Create a scheduler instance for 'FCFS', 'Round Robin', or 'Weighted Round Robin'."""
    normalized = scheduler_name.strip().lower()
    if normalized in ("fcfs", "first come first served"):
        return FCFSScheduler(model_names=model_names)
    if normalized in ("rr", "round robin", "round_robin"):
        return RoundRobinScheduler(model_names=model_names)
    if normalized in ("wrr", "weighted round robin", "weighted_round_robin"):
        return WeightedRoundRobinScheduler(weights=weights, model_names=model_names)
    raise ValueError(f"Unsupported scheduler name: '{scheduler_name}'.")
