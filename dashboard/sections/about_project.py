"""Section 12: About Project — Architecture, problem statement, objectives, tech stack, and team."""

import pandas as pd
import streamlit as st

from backend.config import ARCH_DOCS_DIR, PROJECT_INFO
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.styling import render_info_panel, render_section_header


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "About the Project",
        f"{PROJECT_INFO['title']} — {PROJECT_INFO['institution']}",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Problem Statement")
        st.write(
            "When multiple neural network models share a single integrated GPU or host inference runtime, "
            "naive arrival-order execution (FCFS) allows bursty workloads from one model to monopolize "
            "execution and starve other models. Conversely, purely strict equal sharing ignores service-level "
            "priority weights. This project implements and benchmarks FCFS, Round Robin, and Weighted Round Robin "
            "on Intel Iris Xe Graphics using OpenVINO."
        )

        st.subheader("Core Objectives")
        st.markdown(
            """
            - Build three deterministic synthetic OpenVINO feed-forward neural networks (Models A, B, C).
            - Implement a thread-safe per-model request queue manager with zero silent request drops.
            - Compare FCFS, Round Robin, and Weighted Round Robin under burst, timed, sustained, and repeated high-contention loads.
            - Quantify performance vs. fairness trade-offs using throughput, waiting time, queue depth, and Jain's Fairness Index.
            - Benchmark sequential (`InferRequest.infer`) vs. asynchronous (`AsyncInferQueue`) OpenVINO execution paths.
            """
        )

    with c2:
        st.subheader("Technology Stack")
        tech_df = pd.DataFrame(
            [
                {"Layer": "Inference Runtime", "Technology": "Intel OpenVINO 2026.x (GPU & CPU plugins)"},
                {"Layer": "Backend & Concurrency", "Technology": "Python 3.13, threading, collections.deque"},
                {"Layer": "Numerical & Data", "Technology": "NumPy, Pandas"},
                {"Layer": "Visualization & UI", "Technology": "Streamlit, Plotly, Matplotlib"},
                {"Layer": "Testing & Quality", "Technology": "Pytest (unit + live OpenVINO integration)"},
                {"Layer": "Target Hardware", "Technology": "HP Pavilion x360, Intel Core i7-1355U, 16 GB RAM, Intel Iris Xe Graphics"},
            ]
        )
        st.dataframe(tech_df, use_container_width=True, hide_index=True)

        st.subheader("Team & Guidance")
        team_df = pd.DataFrame(
            [{"Member #": i, "Name": name} for i, name in enumerate(PROJECT_INFO["team_members"], start=1)]
        )
        st.dataframe(team_df, use_container_width=True, hide_index=True)
        st.caption(f"**Project Guide:** {PROJECT_INFO['project_guide']} | **Course:** {PROJECT_INFO['course']}")

    arch_img = ARCH_DOCS_DIR / "system_architecture.png"
    if arch_img.exists():
        st.subheader("System Architecture Diagram")
        st.image(str(arch_img), use_container_width=True)
    else:
        render_info_panel(
            "<strong>Request Pipeline:</strong> Model Requests → Thread-Safe Per-Model Queues → Scheduler (FCFS / RR / WRR) "
            "→ OpenVINO Inference Engine → Intel Iris Xe GPU / CPU → Metrics & Fairness Calculator → Streamlit Dashboard."
        )
