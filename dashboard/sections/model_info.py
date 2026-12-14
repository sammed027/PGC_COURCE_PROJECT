"""Section 2: Model Information — Synthetic MLP architectures and parameter profiles."""

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from backend.models.synthetic_models import get_all_model_architectures
from dashboard.components.charts import MODEL_COLOR_MAP, _apply_dark_layout
from dashboard.components.styling import (
    render_info_panel,
    render_kpi_card,
    render_section_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Synthetic Benchmark Model Architectures",
        "Deterministic feed-forward OpenVINO neural networks (Model A, Model B, Model C)",
    )

    arch_list = get_all_model_architectures()
    report = engine.get_device_report()

    cols = st.columns(3)
    for col, info in zip(cols, arch_list):
        with col:
            render_kpi_card(
                info["model_name"],
                info["layer_flow"],
                f"Params: {info['total_parameters']} | Seed: {info['init_seed']} | Dev: {report.actual_execution_devices.get(info['model_name'], report.selected_device)}",
            )

    arch_df = pd.DataFrame(arch_list)[
        [
            "model_name",
            "input_size",
            "hidden_layers_str",
            "output_size",
            "input_shape",
            "output_shape",
            "total_parameters",
            "init_seed",
            "activation",
        ]
    ].rename(
        columns={
            "model_name": "Model",
            "input_size": "Input Size",
            "hidden_layers_str": "Hidden Layers",
            "output_size": "Output Size",
            "input_shape": "Input Tensor Shape",
            "output_shape": "Output Tensor Shape",
            "total_parameters": "Parameters",
            "init_seed": "Init Seed",
            "activation": "Activations",
        }
    )
    st.subheader("Architecture Specification Table")
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    param_df = pd.DataFrame(arch_list)
    fig = px.bar(
        param_df,
        x="model_name",
        y="total_parameters",
        color="model_name",
        color_discrete_map=MODEL_COLOR_MAP,
        text_auto=True,
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_title="Model", yaxis_title="Trainable-Shape Parameters", showlegend=False)
    st.plotly_chart(_apply_dark_layout(fig, "Model Parameter Footprint Comparison"), use_container_width=True)

    render_info_panel(
        "<strong>Synthetic Workload Disclaimer:</strong> Model A, Model B, and Model C are deterministic synthetic "
        "feed-forward networks initialized with fixed NumPy random seeds (101, 202, 303). They validate input tensor "
        "dimensions and measure scheduling, queueing, and OpenVINO execution behavior—they do not represent pretrained "
        "production AI models or classification/prediction accuracy."
    )
