"""Deterministic synthetic feed-forward neural network models built with OpenVINO.

Note:
    These models are synthetic benchmark workloads designed exclusively to evaluate
    inference scheduling, queueing, and device execution behavior. They are not
    pretrained on real datasets and do not represent classification or prediction accuracy.
"""

from typing import Dict, List, Optional
import numpy as np
import openvino as ov
from openvino import opset13 as ops

from backend.config import MODEL_NAMES, MODEL_SPECS, ModelSpec


def build_synthetic_mlp(spec: ModelSpec) -> ov.Model:
    """Build a deterministic feed-forward MLP model using OpenVINO opset13.

    Architecture:
        Input [1, input_size] -> (MatMul + Add + ReLU) per hidden layer
        -> (MatMul + Add) output layer [1, output_size].
    """
    rng = np.random.default_rng(spec.seed)
    input_node = ops.parameter([1, spec.input_size], ov.Type.f32, name=f"{spec.name}_input")
    current = input_node
    prev_dim = spec.input_size

    for idx, hidden_dim in enumerate(spec.hidden_layers, start=1):
        scale = np.sqrt(2.0 / prev_dim)
        weights = (rng.standard_normal((prev_dim, hidden_dim)) * scale).astype(np.float32)
        biases = rng.normal(0.0, 0.05, size=(1, hidden_dim)).astype(np.float32)

        w_const = ops.constant(weights, name=f"{spec.name}_w{idx}")
        b_const = ops.constant(biases, name=f"{spec.name}_b{idx}")
        linear = ops.add(ops.matmul(current, w_const, False, False), b_const)
        current = ops.relu(linear, name=f"{spec.name}_relu{idx}")
        prev_dim = hidden_dim

    out_scale = np.sqrt(1.0 / prev_dim)
    out_weights = (rng.standard_normal((prev_dim, spec.output_size)) * out_scale).astype(np.float32)
    out_biases = rng.normal(0.0, 0.05, size=(1, spec.output_size)).astype(np.float32)

    out_w_const = ops.constant(out_weights, name=f"{spec.name}_w_out")
    out_b_const = ops.constant(out_biases, name=f"{spec.name}_b_out")
    output_tensor = ops.add(ops.matmul(current, out_w_const, False, False), out_b_const)
    result = ops.result(output_tensor, name=f"{spec.name}_output")

    safe_name = spec.name.replace(" ", "_")
    return ov.Model([result], [input_node], safe_name)


def build_all_synthetic_models() -> Dict[str, ov.Model]:
    """Construct all configured synthetic models keyed by model name."""
    return {name: build_synthetic_mlp(MODEL_SPECS[name]) for name in MODEL_NAMES}


def validate_model_input(model_name: str, input_data: np.ndarray) -> np.ndarray:
    """Validate and normalize input data for the specified model.

    Accepts 1D array of shape (input_size,) or 2D array of shape (1, input_size).
    Raises ValueError on unknown model, incompatible shape, non-numeric data, or NaN/Inf.
    """
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_name}'. Expected one of {MODEL_NAMES}.")

    if input_data is None:
        raise ValueError(f"Input data for '{model_name}' cannot be None.")

    arr = np.asarray(input_data)
    if arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"Input data for '{model_name}' must be numeric, got dtype {arr.dtype}.")

    arr = arr.astype(np.float32, copy=False)
    expected_dim = MODEL_SPECS[model_name].input_size

    if arr.ndim == 1 and arr.shape == (expected_dim,):
        arr = arr.reshape(1, expected_dim)
    elif arr.ndim == 2 and arr.shape == (1, expected_dim):
        pass
    else:
        raise ValueError(
            f"Invalid input shape {arr.shape} for '{model_name}'. "
            f"Expected (1, {expected_dim}) or ({expected_dim},)."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Input data for '{model_name}' contains NaN or Inf values.")

    return np.ascontiguousarray(arr, dtype=np.float32)


def generate_model_input(
    model_name: str,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a valid deterministic float32 input tensor for the specified model."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_name}'. Expected one of {MODEL_NAMES}.")

    generator = rng if rng is not None else np.random.default_rng(seed)
    dim = MODEL_SPECS[model_name].input_size
    sample = generator.standard_normal((1, dim)).astype(np.float32)
    return validate_model_input(model_name, sample)


def get_model_architecture_info(spec: ModelSpec) -> Dict[str, object]:
    """Return structured architectural details for reporting and dashboard display."""
    layer_dims = [spec.input_size, *spec.hidden_layers, spec.output_size]
    total_params = 0
    for i in range(len(layer_dims) - 1):
        in_d, out_d = layer_dims[i], layer_dims[i + 1]
        total_params += (in_d * out_d) + out_d

    return {
        "model_name": spec.name,
        "input_size": spec.input_size,
        "hidden_layers": list(spec.hidden_layers),
        "hidden_layers_str": ", ".join(str(x) for x in spec.hidden_layers),
        "output_size": spec.output_size,
        "input_shape": f"(1, {spec.input_size})",
        "output_shape": f"(1, {spec.output_size})",
        "layer_flow": " -> ".join(str(x) for x in layer_dims),
        "total_parameters": total_params,
        "init_seed": spec.seed,
        "activation": "ReLU (hidden), Linear (output)",
        "model_type": "Synthetic Feed-Forward MLP Benchmark (Not Pretrained)",
        "description": spec.description,
    }


def get_all_model_architectures() -> List[Dict[str, object]]:
    """Return architecture metadata for all configured models."""
    return [get_model_architecture_info(MODEL_SPECS[name]) for name in MODEL_NAMES]
