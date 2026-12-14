"""Project-wide configuration, metadata, and model specifications."""

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple

# Base directories
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
ARCH_DOCS_DIR: Path = DOCS_DIR / "architecture"
SCREENSHOTS_DIR: Path = DOCS_DIR / "screenshots"
REPORT_DIR: Path = DOCS_DIR / "report"
PRESENTATION_DIR: Path = DOCS_DIR / "presentation"

# Ensure key output directories exist when imported
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


PROJECT_INFO: Dict[str, object] = {
    "title": "Multi-Model GPU Inference with Fair Scheduling",
    "course": "PGC",
    "institution": "KLE TECHNOLOGICAL UNIVERSITY",
    "team_members": [
        "Chanabasappa Metgud",
        "Jayapal Mukre",
        "Amyogh Loni",
        "Sammed Patil",
    ],
    "project_guide": "Shrusti Mam",
    "hardware": {
        "laptop": "HP Pavilion x360",
        "processor": "Intel Core i7-1355U",
        "ram": "16 GB",
        "gpu": "Intel Iris Xe Graphics",
    },
    "software": {
        "os": "Windows 11",
        "python": "Python 3.13",
        "inference_runtime": "OpenVINO 2026.x",
        "ui_framework": "Streamlit",
    },
}


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a synthetic feed-forward neural network benchmark model."""

    name: str
    input_size: int
    hidden_layers: Tuple[int, ...]
    output_size: int
    seed: int
    description: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "Model A": ModelSpec(
        name="Model A",
        input_size=4,
        hidden_layers=(8, 4),
        output_size=2,
        seed=101,
        description="Lightweight 4 -> [8, 4] -> 2 synthetic MLP benchmark model",
    ),
    "Model B": ModelSpec(
        name="Model B",
        input_size=8,
        hidden_layers=(32, 16, 8),
        output_size=2,
        seed=202,
        description="Medium 8 -> [32, 16, 8] -> 2 synthetic MLP benchmark model",
    ),
    "Model C": ModelSpec(
        name="Model C",
        input_size=16,
        hidden_layers=(64, 32, 16),
        output_size=2,
        seed=303,
        description="Larger 16 -> [64, 32, 16] -> 2 synthetic MLP benchmark model",
    ),
}

MODEL_NAMES: Tuple[str, ...] = ("Model A", "Model B", "Model C")

DEFAULT_WRR_WEIGHTS: Dict[str, int] = {
    "Model A": 2,
    "Model B": 1,
    "Model C": 1,
}

SCHEDULER_NAMES: Tuple[str, ...] = ("FCFS", "Round Robin", "Weighted Round Robin")

DEFAULT_WARMUP_REQUESTS: int = 5
