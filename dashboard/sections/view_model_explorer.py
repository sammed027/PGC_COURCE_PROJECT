"""Page 2: Model Explorer — Minimal OpenVINO model cards and neural network architecture visuals."""

from typing import List
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from backend.models.synthetic_models import get_all_model_architectures
from dashboard.components.icons import lucide_svg
from dashboard.components.styling import (
    badge_html,
    render_note,
    render_page_header,
)


def _nn_architecture_svg(input_size: int, hidden_layers: List[int], output_size: int) -> str:
    """Render a sleek dark-theme SVG neural network layer diagram."""
    layers = [("In", input_size, "#8B7CFF")] + [
        (f"H{idx}", h, "#39C6A5") for idx, h in enumerate(hidden_layers, start=1)
    ] + [("Out", output_size, "#8B7CFF")]

    width = 340
    height = 128
    pad_x = 28
    step_x = (width - 2 * pad_x) / max(1, len(layers) - 1)

    # Compute node positions per layer (cap visual dots at 5 for clarity, show exact count label)
    layer_points: List[List[tuple[float, float]]] = []
    for i, (_, dim, _) in enumerate(layers):
        cx = pad_x + i * step_x
        vis_nodes = min(5, max(2, 2 + (dim.bit_length() // 2)))
        if dim <= 4:
            vis_nodes = min(dim, 4)
        span_y = min(76, (vis_nodes - 1) * 16)
        start_y = 52 - span_y / 2
        pts = [(cx, start_y + (j * (span_y / max(1, vis_nodes - 1)))) for j in range(vis_nodes)]
        layer_points.append(pts)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="132" xmlns="http://www.w3.org/2000/svg">'
    ]

    # Connections between adjacent layers
    for i in range(len(layer_points) - 1):
        for x1, y1 in layer_points[i]:
            for x2, y2 in layer_points[i + 1]:
                parts.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="#272D39" stroke-width="1"/>'
                )

    # Nodes + layer size labels
    for i, ((lbl, dim, color), pts) in enumerate(zip(layers, layer_points)):
        cx = pts[0][0]
        for x, y in pts:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="#151922" stroke="{color}" stroke-width="1.8"/>'
            )
        parts.append(
            f'<text x="{cx:.1f}" y="109" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="10.5" font-weight="600" fill="#F1F3F8">{dim}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="122" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="9.5" fill="#929AAA">{lbl}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Model Explorer page."""
    report = engine.get_device_report()
    render_page_header(
        "Model Explorer",
        "Inspect synthetic OpenVINO MLP architectures, tensor dimensions, and compilation status.",
        right_html=badge_html(f"OpenVINO {report.openvino_version.split('-')[0]}", "muted"),
    )

    arch_list = get_all_model_architectures()
    cols = st.columns(3)

    for col, info in zip(cols, arch_list):
        name = str(info["model_name"])
        is_compiled = name in engine.compiled_models
        exec_dev = report.actual_execution_devices.get(name, report.selected_device)
        comp_badge = badge_html("Compiled", "green", dot=True) if is_compiled else badge_html("Not Compiled", "red", dot=True)
        svg_visual = _nn_architecture_svg(
            input_size=int(info["input_size"]),
            hidden_layers=[int(x) for x in info["hidden_layers"]],
            output_size=int(info["output_size"]),
        )

        with col:
            st.markdown(
                f"""
                <div class="saas-card">
                    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.75rem;">
                        <div style="display:flex; align-items:center; gap:0.5rem;">
                            <span class="kpi-icon">{lucide_svg('box', size=15, color='#8B7CFF')}</span>
                            <span style="font-size:1.02rem; font-weight:650; color:#F1F3F8;">{name.upper()}</span>
                        </div>
                        {comp_badge}
                    </div>
                    <div style="background:#10131A; border:1px solid #272D39; border-radius:8px; padding:0.45rem; margin-bottom:0.85rem;">
                        {svg_visual}
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.55rem 0.75rem; font-size:0.82rem;">
                        <div>
                            <div style="color:#929AAA; font-size:0.73rem;">Architecture</div>
                            <div style="color:#F1F3F8; font-weight:600;">{info['layer_flow']}</div>
                        </div>
                        <div>
                            <div style="color:#929AAA; font-size:0.73rem;">Input Dimensions</div>
                            <div style="color:#F1F3F8; font-weight:600;">{info['input_size']} &nbsp;({info['input_shape']})</div>
                        </div>
                        <div>
                            <div style="color:#929AAA; font-size:0.73rem;">Hidden Layers</div>
                            <div style="color:#F1F3F8; font-weight:600;">{info['hidden_layers_str']} (ReLU)</div>
                        </div>
                        <div>
                            <div style="color:#929AAA; font-size:0.73rem;">Parameters</div>
                            <div style="color:#F1F3F8; font-weight:600;">{info['total_parameters']:,}</div>
                        </div>
                        <div style="grid-column:span 2; padding-top:0.35rem; border-top:1px solid #272D39; display:flex; justify-content:space-between;">
                            <span style="color:#929AAA;">Execution Device</span>
                            <span style="color:#39C6A5; font-weight:600;">{exec_dev}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_note(
        "Benchmark Scope:",
        "Models A, B, and C are deterministic OpenVINO opset13 MLPs (MatMul + Add + ReLU) constructed to benchmark multi-model "
        "queue scheduling and device latency across small, medium, and large parameter footprints. They are not pretrained for prediction accuracy.",
    )
