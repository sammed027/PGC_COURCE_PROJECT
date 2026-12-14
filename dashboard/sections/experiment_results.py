"""Section 5: Experiment Results — Unified cross-experiment comparison charts."""

import pandas as pd
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import bar_comparison_chart, fairness_comparison_chart
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import render_info_panel, render_section_header


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Experiment Results Overview",
        "Cross-experiment performance, latency, queue length, and fairness comparisons from real CSV outputs",
    )

    exp_a = load_csv_if_exists("exp_a_fairness_stress_summary.csv")
    exp_b = load_csv_if_exists("exp_b_realistic_arrivals_summary.csv")
    exp_c = load_csv_if_exists("exp_c_sustained_load_summary.csv")
    exp_d = load_csv_if_exists("exp_d_high_contention_summary.csv")

    if exp_c is None and exp_d is None:
        render_info_panel(
            "Experiment CSVs not found in <code>results/</code>. Run <code>python -m experiments.run_all_experiments</code> "
            "or trigger experiments from <strong>4. Scheduler Configuration</strong>."
        )
        return

    if exp_c is not None:
        st.subheader("Sustained Load Comparison (Experiment C — 450 Requests/Scheduler)")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                bar_comparison_chart(
                    exp_c,
                    x="scheduler_name",
                    y="throughput_req_per_sec",
                    title="Throughput Comparison (req/s)",
                    y_label="Throughput (req/s)",
                ),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                bar_comparison_chart(
                    exp_c,
                    x="scheduler_name",
                    y="avg_waiting_time_ms",
                    title="Average Waiting Time (ms)",
                    y_label="Avg Waiting Time (ms)",
                ),
                use_container_width=True,
            )

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                bar_comparison_chart(
                    exp_c,
                    x="scheduler_name",
                    y="avg_execution_call_time_ms",
                    title="Average Execution-Call Time (ms)",
                    y_label="Host Execution-Call Time (ms)",
                ),
                use_container_width=True,
            )
        with c4:
            st.plotly_chart(
                bar_comparison_chart(
                    exp_c,
                    x="scheduler_name",
                    y="avg_sampled_queue_length",
                    title="Average Sampled Queue Length",
                    y_label="Avg Queued Requests",
                ),
                use_container_width=True,
            )

    if exp_a is not None:
        st.subheader("Windowed Fairness Comparison (Experiment A — First 40 Scheduling Decisions)")
        st.plotly_chart(
            fairness_comparison_chart(
                exp_a,
                "Equal vs Weighted Jain's Fairness Index (First 40 Decisions)",
            ),
            use_container_width=True,
        )

    if exp_d is not None:
        st.subheader("Repeated High-Contention Mean ± Std (Experiment D — 5 Trials x 1,500 Requests)")
        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(
                bar_comparison_chart(
                    exp_d,
                    x="scheduler_name",
                    y="throughput_mean",
                    error_y="throughput_std",
                    title="Mean Throughput ± Std Dev (req/s)",
                    y_label="Throughput (req/s)",
                ),
                use_container_width=True,
            )
        with d2:
            st.plotly_chart(
                bar_comparison_chart(
                    exp_d,
                    x="scheduler_name",
                    y="waiting_ms_mean",
                    error_y="waiting_ms_std",
                    title="Mean Waiting Time ± Std Dev (ms)",
                    y_label="Waiting Time (ms)",
                ),
                use_container_width=True,
            )
