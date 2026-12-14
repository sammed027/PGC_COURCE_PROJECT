"""Synthetic OpenVINO neural network models for benchmarking."""

from backend.models.synthetic_models import (
    build_all_synthetic_models,
    build_synthetic_mlp,
    generate_model_input,
    get_all_model_architectures,
    get_model_architecture_info,
    validate_model_input,
)

__all__ = [
    "build_all_synthetic_models",
    "build_synthetic_mlp",
    "generate_model_input",
    "get_all_model_architectures",
    "get_model_architecture_info",
    "validate_model_input",
]
