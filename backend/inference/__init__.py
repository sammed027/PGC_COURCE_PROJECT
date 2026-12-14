"""OpenVINO multi-model inference engine supporting sequential and AsyncInferQueue paths."""

from backend.inference.engine import DeviceReport, OpenVINOInferenceEngine

__all__ = ["DeviceReport", "OpenVINOInferenceEngine"]
