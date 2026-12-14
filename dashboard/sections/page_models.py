"""Models Page: simple model specifications, architecture diagrams, and plain-English purpose."""

from typing import Dict, List
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from backend.models.synthetic_models import get_all_model_architectures
from dashboard.components.styling import (
    render_callout,
    render_info_card,
    render_page_header,
)


def _build_model_svg(input_size: int, hidden_layers: List[int], output_size: int) -> str:
    """Create a clean, minimal horizontal block diagram SVG for a model's layers."""
    layers = [("Input", input_size)]
    for idx, h in enumerate(hidden_layers, start=1):
        layers.append((f"H{idx}", h))
    layers.append(("Output", output_size))

    box_w = 54
    gap = 18
    pad_x = 8
    width = pad_x * 2 + len(layers) * box_w + (len(layers) - 1) * gap
    height = 84

    max_dim = max(dim for _, dim in layers)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="96" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Model architecture diagram">'
    ]

    for i, (label, dim) in enumerate(layers):
        x = pad_x + i * (box_w + gap)
        # Scale box height subtly by layer size while keeping text easily readable
        ratio = max(0.48, min(1.0, (dim / max_dim) ** 0.45))
        box_h = int(52 * ratio)
        y = 12 + (52 - box_h) // 2

        fill = "#EFF6FF" if label in ("Input", "Output") else "#FFFFFF"
        stroke = "#2563EB" if label in ("Input", "Output") else "#94A3B8"
        parts.append(
            f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="6" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x + box_w / 2}" y="{y + box_h / 2 + 4}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12" font-weight="700" fill="#0F172A">{dim}</text>'
        )
        parts.append(
            f'<text x="{x + box_w / 2}" y="78" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" fill="#475569">{label}</text>'
        )

        if i < len(layers) - 1:
            ax1 = x + box_w + 3
            ax2 = x + box_w + gap - 4
            ay = 38
            parts.append(
                f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" '
                f'stroke="#2563EB" stroke-width="1.6"/>'
            )
            parts.append(
                f'<polygon points="{ax2},{ay - 3.5} {ax2 + 4},{ay} {ax2},{ay + 3.5}" fill="#2563EB"/>'
            )

    parts.append("</svg>")
    return "".join(parts)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Models page."""
    render_page_header(
        "Inference Models",
        "Three neural network models of increasing size used to test fair GPU scheduling.",
    )

    render_callout(
        "What does a model do in this project?",
        "In this project, each model is a lightweight test neural network that takes a small list of numbers as input "
        "and produces 2 output values on the GPU. We use three different model sizes—small, medium, and large—to test how "
        "fairly the scheduler shares GPU time when multiple models send requests together.",
    )

    report = engine.get_device_report()
    arch_list = get_all_model_architectures()
    size_tags: Dict[str, str] = {
        "Model A": "Small Network",
        "Model B": "Medium Network",
        "Model C": "Large Network",
    }

    cols = st.columns(3)
    for col, info in zip(cols, arch_list):
        name = str(info["model_name"])
        tag = size_tags.get(name, "Test Network")
        dev = report.actual_execution_devices.get(name, report.selected_device)

        with col:
            render_info_card(
                f"{name} ({tag})",
                f"Input: {info['input_size']}  |  Output: {info['output_size']}",
                f"Hidden layers: {info['hidden_layers_str']}  •  Parameters: {info['total_parameters']:,}  •  Device: {dev}",
            )
            svg_html = _build_model_svg(
                input_size=int(info["input_size"]),
                hidden_layers=[int(x) for x in info["hidden_layers"]],
                output_size=int(info["output_size"]),
            )
            st.markdown(
                f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; '
                f'padding:0.65rem 0.6rem 0.45rem 0.6rem; margin-bottom:0.75rem;">'
                f'<div style="font-size:0.82rem; font-weight:600; color:#475569; margin-bottom:0.25rem;">'
                f'Architecture Diagram ({info["layer_flow"]})</div>'
                f'{svg_html}</div>',
                unsafe_allow_html=True,
            )

    render_callout(
        "What does this mean?",
        "Model A is the smallest and fastest to process, Model B is medium-sized, and Model C is the largest. "
        "These are synthetic benchmark networks built with OpenVINO purely to measure scheduling speed and fairness—they "
        "are not trained on real-world images or text datasets.",
    )
