"""Page 10: About Project — Problem statement, objectives, stack, team, and technical scope."""

import pandas as pd
import streamlit as st

from backend.config import PROJECT_INFO
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_note,
    render_page_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render About Project page."""
    render_page_header(
        "About Project",
        f"{PROJECT_INFO['title']} — {PROJECT_INFO['institution']} ({PROJECT_INFO['course']})",
        right_html=badge_html(f"Guide: {PROJECT_INFO['project_guide']}", "purple"),
    )

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.markdown(
            """
            <div class="saas-card">
                <div style="font-size:0.95rem; font-weight:650; color:#F1F3F8; margin-bottom:0.45rem;">Problem Statement</div>
                <div style="font-size:0.86rem; color:#929AAA; line-height:1.55;">
                    When multiple neural network models share one integrated GPU inference runtime, simple arrival-order
                    scheduling (FCFS) lets a request burst from one model monopolize execution and starve other models.
                    Conversely, strict equal sharing ignores priority requirements. This system benchmarks FCFS, Round Robin,
                    and Weighted Round Robin on Intel Iris Xe Graphics using OpenVINO.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="saas-card">
                <div style="font-size:0.95rem; font-weight:650; color:#F1F3F8; margin-bottom:0.45rem;">Project Objectives</div>
                <ul style="margin:0; padding-left:1.15rem; font-size:0.86rem; color:#929AAA; line-height:1.6;">
                    <li>Compile and warm up three deterministic OpenVINO MLP models (Model A, Model B, Model C).</li>
                    <li>Manage incoming requests in thread-safe per-model FIFO queues with zero silent request loss.</li>
                    <li>Compare FCFS, Round Robin, and Weighted Round Robin (2:1:1 default) across reproducible experiments.</li>
                    <li>Quantify throughput, waiting time, execution-call latency, queue length, and Jain's Fairness Index.</li>
                    <li>Evaluate sequential blocking calls against pipelined <code>AsyncInferQueue</code> execution.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="saas-card">
                <div style="font-size:0.95rem; font-weight:650; color:#F1F3F8; margin-bottom:0.45rem;">Technical Scope & Limitations</div>
                <ul style="margin:0; padding-left:1.15rem; font-size:0.86rem; color:#929AAA; line-height:1.6;">
                    <li><strong style="color:#F1F3F8;">Synthetic Benchmark Models:</strong> Models A, B, and C evaluate scheduling and runtime latency rather than prediction accuracy.</li>
                    <li><strong style="color:#F1F3F8;">Sequential Scheduler Loop:</strong> Scheduler experiments execute one <code>InferRequest.infer()</code> call at a time on the host worker thread; pipelined execution is benchmarked separately via <code>AsyncInferQueue</code>.</li>
                    <li><strong style="color:#F1F3F8;">Host-Side Latency:</strong> Recorded execution-call time captures Python/OpenVINO submission overhead plus device execution, not isolated GPU kernel-only time.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown('<div class="section-kicker">Technology Stack & Reference System</div>', unsafe_allow_html=True)
        hw = PROJECT_INFO["hardware"]
        sw = PROJECT_INFO["software"]
        stack_df = pd.DataFrame(
            [
                {"Layer": "Inference Engine", "Details": f"Intel {sw['inference_runtime']} (GPU / CPU)"},
                {"Layer": "Backend & Queues", "Details": f"{sw['python']}, threading, collections.deque"},
                {"Layer": "Analytics & UI", "Details": f"{sw['ui_framework']}, Plotly, Pandas, NumPy"},
                {"Layer": "Reference Laptop", "Details": f"{hw['laptop']} ({hw['processor']})"},
                {"Layer": "Memory & GPU", "Details": f"{hw['ram']} RAM • {hw['gpu']}"},
                {"Layer": "Operating System", "Details": sw["os"]},
            ]
        )
        render_clean_table(stack_df)

        st.markdown('<div class="section-kicker">Team Members & Guidance</div>', unsafe_allow_html=True)
        team_df = pd.DataFrame(
            [{"Role": f"Member {i}", "Name": name} for i, name in enumerate(PROJECT_INFO["team_members"], start=1)]
            + [
                {"Role": "Project Guide", "Name": str(PROJECT_INFO["project_guide"])},
                {"Role": "Institution", "Name": f"{PROJECT_INFO['institution']} ({PROJECT_INFO['course']})"},
            ]
        )
        render_clean_table(team_df)

    render_note(
        "Architecture Pipeline:",
        "Models (A, B, C) -> Thread-Safe RequestManager Queues -> Scheduler (FCFS / RR / WRR) -> OpenVINO Engine (GPU / CPU) -> Metrics & Fairness -> Dashboard.",
    )
