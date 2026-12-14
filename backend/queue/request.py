"""Inference request data structures and lifecycle state definitions."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional
import time
import numpy as np


class RequestStatus(str, Enum):
    """Lifecycle states of an inference request."""

    PENDING = "PENDING"
    DISPATCHED = "DISPATCHED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class InferenceRequest:
    """Represents a single inference request routed through the scheduler."""

    request_id: str
    model_name: str
    input_data: np.ndarray
    arrival_seq: int = 0
    created_at: float = field(default_factory=time.perf_counter)
    created_wall_iso: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    dispatched_at: Optional[float] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    status: RequestStatus = RequestStatus.PENDING
    execution_device: str = ""
    output_data: Optional[np.ndarray] = None
    error_message: Optional[str] = None
    scheduler_name: str = ""
    dispatch_order: Optional[int] = None
    trial_id: Optional[int] = None

    @property
    def waiting_time_sec(self) -> Optional[float]:
        """Time from request creation to execution start (seconds)."""
        if self.started_at is None:
            return None
        return max(0.0, self.started_at - self.created_at)

    @property
    def execution_call_time_sec(self) -> Optional[float]:
        """Host-side inference-call duration from execution start to completion (seconds)."""
        if self.started_at is None or self.completed_at is None:
            return None
        return max(0.0, self.completed_at - self.started_at)

    @property
    def turnaround_time_sec(self) -> Optional[float]:
        """Total time from request creation to completion (seconds)."""
        if self.completed_at is None:
            return None
        return max(0.0, self.completed_at - self.created_at)

    def to_record(self) -> Dict[str, Any]:
        """Convert request metrics and metadata into a flat dictionary for CSV export."""
        wait_ms = self.waiting_time_sec * 1000.0 if self.waiting_time_sec is not None else None
        exec_ms = (
            self.execution_call_time_sec * 1000.0
            if self.execution_call_time_sec is not None
            else None
        )
        turn_ms = (
            self.turnaround_time_sec * 1000.0
            if self.turnaround_time_sec is not None
            else None
        )
        out_shape = str(tuple(self.output_data.shape)) if self.output_data is not None else ""
        out_mean = float(np.mean(self.output_data)) if self.output_data is not None else None

        return {
            "request_id": self.request_id,
            "model_name": self.model_name,
            "arrival_seq": self.arrival_seq,
            "dispatch_order": self.dispatch_order,
            "scheduler_name": self.scheduler_name,
            "trial_id": self.trial_id,
            "status": self.status.value,
            "execution_device": self.execution_device,
            "created_wall_iso": self.created_wall_iso,
            "created_at_s": self.created_at,
            "dispatched_at_s": self.dispatched_at,
            "started_at_s": self.started_at,
            "completed_at_s": self.completed_at,
            "waiting_time_ms": wait_ms,
            "execution_call_time_ms": exec_ms,
            "turnaround_time_ms": turn_ms,
            "output_shape": out_shape,
            "output_mean": out_mean,
            "error_message": self.error_message or "",
        }
