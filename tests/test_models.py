"""Tests for deterministic synthetic OpenVINO models and input validation."""

import numpy as np
import pytest

from backend.config import MODEL_NAMES, MODEL_SPECS
from backend.models.synthetic_models import (
    build_all_synthetic_models,
    build_synthetic_mlp,
    generate_model_input,
    get_all_model_architectures,
    validate_model_input,
)


def test_build_all_synthetic_models_shapes() -> None:
    models = build_all_synthetic_models()
    assert tuple(models.keys()) == MODEL_NAMES

    for name in MODEL_NAMES:
        spec = MODEL_SPECS[name]
        model = models[name]
        assert list(model.input().shape) == [1, spec.input_size]
        assert list(model.output().shape) == [1, spec.output_size]


def test_deterministic_model_construction() -> None:
    spec = MODEL_SPECS["Model A"]
    m1 = build_synthetic_mlp(spec)
    m2 = build_synthetic_mlp(spec)
    ops1 = [op.get_type_name() for op in m1.get_ordered_ops()]
    ops2 = [op.get_type_name() for op in m2.get_ordered_ops()]
    assert ops1 == ops2
    assert "MatMul" in ops1 and "Relu" in ops1


def test_input_validation_valid_and_invalid() -> None:
    # 1D and 2D valid shapes
    arr_1d = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    out_1d = validate_model_input("Model A", arr_1d)
    assert out_1d.shape == (1, 4)
    assert out_1d.dtype == np.float32

    arr_2d = np.ones((1, 16), dtype=np.float64)
    out_2d = validate_model_input("Model C", arr_2d)
    assert out_2d.shape == (1, 16)
    assert out_2d.dtype == np.float32

    # Wrong shape
    with pytest.raises(ValueError):
        validate_model_input("Model A", np.ones((1, 8), dtype=np.float32))

    # NaN / Inf
    with pytest.raises(ValueError):
        validate_model_input("Model B", np.array([np.nan] * 8, dtype=np.float32))
    with pytest.raises(ValueError):
        validate_model_input("Model B", np.array([np.inf] * 8, dtype=np.float32))

    # Unknown model & None
    with pytest.raises(ValueError):
        validate_model_input("Model Z", np.ones((1, 4)))
    with pytest.raises(ValueError):
        validate_model_input("Model A", None)  # type: ignore[arg-type]


def test_generate_model_input_reproducibility() -> None:
    x1 = generate_model_input("Model B", seed=77)
    x2 = generate_model_input("Model B", seed=77)
    assert np.allclose(x1, x2)


def test_architecture_metadata() -> None:
    arch = get_all_model_architectures()
    assert len(arch) == 3
    assert arch[0]["input_size"] == 4
    assert arch[0]["hidden_layers"] == [8, 4]
    assert arch[1]["input_size"] == 8
    assert arch[1]["hidden_layers"] == [32, 16, 8]
    assert arch[2]["input_size"] == 16
    assert arch[2]["hidden_layers"] == [64, 32, 16]
