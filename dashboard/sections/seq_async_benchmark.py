"""Section 10: Sequential vs Asynchronous (AsyncInferQueue) Benchmark."""

import plotly.express as px
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import _apply_dark_layout
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import (
    render_info_panel,
    render_kpi_card,
    render_section_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Experiment E: Sequential vs Asynchronous (AsyncInferQueue) Benchmark",
        "Comparing blocking InferRequest.infer() against pipelined AsyncInferQueue execution on identical workloads",
    )

    df = load_csv_if_exists("exp_e_seq_async_summary.csv")
    if df is None or df.empty:
        render_info_panel("Sequential vs Async CSV not found. Run Experiment E from Scheduler Configuration.")
        return

    cols = st.columns(len(df))
    for col, (_, row) in zip(cols, df.iterrows()):
        with col:
            render_kpi_card(
                str(row["mode"]),
                f"{row['throughput_req_per_sec']:.1f} req/s",
                f"Makespan: {row['completion_time_sec']:.4f} s | Submit: {row['submission_time_sec']:.4f} s | Failures: {int(row['failed_requests'])}",
            )

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.bar(
            df,
            x="mode",
            y="throughput_req_per_sec",
            color="mode",
            color_discrete_sequence=["#F59E0B", "#10B981"],
            text_auto=".1f",
        )
        fig1.update_traces(textposition="outside", cliponaxis=False)
        fig1.update_layout(xaxis_title="", yaxis_title="Throughput (req/s)", showlegend=False)
        st.plotly_chart(_apply_dark_layout(fig1, "Throughput: Sequential vs AsyncInferQueue"), use_container_width=True)

    with c2:
        fig2 = px.bar(
            df,
            x="mode",
            y="completion_time_sec",
            color="mode",
            color_discrete_sequence=["#F59E0B", "#10B981"],
            text_auto=".4f",
        )
        fig2.update_traces(textposition="outside", cliponaxis=False)
        fig2.update_layout(xaxis_title="", yaxis_title="Total Completion Time (sec)", showlegend=False)
        st.plotly_chart(_apply_dark_layout(fig2, "Total Batch Completion Makespan (Lower is Better)"), use_container_width=True)

    st.subheader("Sequential vs Asynchronous Comparison Table")
    st.dataframe(df, use_container_width=True, hide_index=True)

    render_info_panel(
        "<strong>Measurement Methodology Clarification:</strong><br>"
        "• <strong>Sequential (<code>InferRequest.infer</code>):</strong> Executes one request at a time synchronously on the host thread. "
        "It does not overlap host preparation with device execution and does not execute multiple GPU kernels concurrently.<br>"
        "• <strong>Asynchronous (<code>AsyncInferQueue</code>):</strong> Pipelining multiple in-flight jobs overlaps Python/driver submission "
        "with device execution, significantly increasing batch throughput. Individual <code>avg_call_or_callback_ms</code> measures "
        "host-side submission-to-callback span (including queue residency alongside other in-flight jobs), NOT isolated GPU kernel time."
    )
