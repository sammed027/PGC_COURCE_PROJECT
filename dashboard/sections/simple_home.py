"""Page 1: Home & Models — Simple project overview, live GPU status, and the 3 models."""

import pandas as pd
import streamlit as st

from backend.config import MODEL_NAMES, PROJECT_INFO
from backend.inference.engine import OpenVINOInferenceEngine
from backend.models.synthetic_models import get_all_model_architectures
from dashboard.components.styling import (
    render_clean_table,
    render_info_panel,
    render_kpi_card,
    render_section_header,
    render_viva_box,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Multi-Model GPU Inference with Fair Scheduling",
        f"{PROJECT_INFO['institution']}  •  Course: {PROJECT_INFO['course']}  •  Guide: {PROJECT_INFO['project_guide']}",
    )

    report = engine.get_device_report()

    # 4 simple top status cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Execution Device",
            report.selected_device,
            engine.get_primary_execution_device_label(),
        )
    with c2:
        render_kpi_card(
            "Models Ready",
            f"{len(engine.compiled_models)} / {len(MODEL_NAMES)}",
            "Compiled & Warmed Up",
        )
    with c3:
        render_kpi_card(
            "Schedulers Built",
            "3 Algorithms",
            "FCFS, Round Robin, Weighted RR",
        )
    with c4:
        render_kpi_card(
            "Detected Hardware",
            ", ".join(report.available_devices),
            f"OpenVINO {report.openvino_version.split('-')[0]}",
        )

    st.subheader("1. How Our System Works")
    flow_steps = [
        ("1. Model Requests", "Models A, B & C send inputs", "#38BDF8"),
        ("2. Separate Queues", "Thread-safe FIFO queues (zero loss)", "#818CF8"),
        ("3. Fair Scheduler", "Picks next model (FCFS / RR / WRR)", "#F59E0B"),
        ("4. OpenVINO GPU", "Runs on Intel Iris Xe (GPU.0)", "#10B981"),
        ("5. Live Metrics", "Speed, wait time & fairness score", "#A78BFA"),
    ]
    step_cards = []
    for idx, (title, desc, color) in enumerate(flow_steps):
        step_cards.append(
            f'<div style="flex:1; min-width:155px; background:#111827; border:1px solid #1E293B; '
            f'border-top:3px solid {color}; border-radius:10px; padding:0.85rem 0.9rem;">'
            f'<div style="font-weight:700; font-size:0.95rem; color:#F8FAFC; margin-bottom:0.25rem;">{title}</div>'
            f'<div style="font-size:0.82rem; color:#94A3B8; line-height:1.35;">{desc}</div>'
            f'</div>'
        )
        if idx < len(flow_steps) - 1:
            step_cards.append(
                '<div style="display:flex; align-items:center; color:#38BDF8; font-size:1.3rem; font-weight:700;">&#8594;</div>'
            )
    st.markdown(
        f'<div style="display:flex; flex-wrap:wrap; gap:0.55rem; align-items:stretch; margin:0.4rem 0 1.2rem 0;">{"".join(step_cards)}</div>',
        unsafe_allow_html=True,
    )

    st.subheader("2. The Three Synthetic Benchmark Models")
    arch_list = get_all_model_architectures()
    cols = st.columns(3)
    labels = ["Small Model", "Medium Model", "Large Model"]
    for col, info, tag in zip(cols, arch_list, labels):
        with col:
            render_kpi_card(
                f"{info['model_name']} ({tag})",
                info["layer_flow"],
                f"Input: {info['input_size']}  |  Params: {info['total_parameters']}  |  Device: {report.actual_execution_devices.get(info['model_name'], report.selected_device)}",
            )

    model_df = pd.DataFrame(
        [
            {
                "Model": info["model_name"],
                "Input Size": info["input_size"],
                "Hidden Layers": info["hidden_layers_str"],
                "Output Size": info["output_size"],
                "Parameters": info["total_parameters"],
                "Compiled On": report.actual_execution_devices.get(info["model_name"], report.selected_device),
            }
            for info in arch_list
        ]
    )
    render_clean_table(model_df)

    st.subheader("3. Project Team")
    team_df = pd.DataFrame(
        [
            {"Field": "Team Members", "Details": ", ".join(PROJECT_INFO["team_members"])},
            {"Field": "Project Guide", "Details": PROJECT_INFO["project_guide"]},
            {"Field": "Department / Course", "Details": f"{PROJECT_INFO['institution']} — {PROJECT_INFO['course']}"},
        ]
    )
    render_clean_table(team_df)

    render_viva_box(
        "How to Explain This Page in Your Evaluation (30 Seconds):",
        [
            "Three neural network models (Model A, B, and C) send inference requests to one shared Intel Iris Xe GPU via OpenVINO.",
            "Each model has its own thread-safe queue so no request is ever lost.",
            "Our scheduler decides which model goes next: FCFS (arrival order), Round Robin (equal turns), or Weighted Round Robin (priority turns 2:1:1).",
            "Note: These are synthetic benchmark networks to test scheduling speed and fairness—not pretrained accuracy models.",
        ],
    )
