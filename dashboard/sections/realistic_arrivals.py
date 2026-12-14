"""Section 7: Realistic Request Arrivals — Time-distributed arrival evaluation."""

import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import bar_comparison_chart
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import (
    render_info_panel,
    render_kpi_card,
    render_section_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Experiment B: Realistic Request Arrivals",
        "Evaluating scheduler behavior when requests arrive in micro-bursts over time rather than all at t=0",
    )

    df = load_csv_if_exists("exp_b_realistic_arrivals_summary.csv")
    if df is None or df.empty:
        render_info_panel("Realistic Request Arrivals CSV not found. Run Experiment B from Scheduler Configuration.")
        return

    cols = st.columns(3)
    for col, (_, row) in zip(cols, df.iterrows()):
        with col:
            render_kpi_card(
                str(row["scheduler_name"]),
                f"{row['avg_waiting_time_ms']:.3f} ms avg wait",
                f"p95 Wait: {row['p95_waiting_time_ms']:.3f} ms | Throughput: {row['throughput_req_per_sec']:.1f} req/s",
            )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            bar_comparison_chart(
                df,
                x="scheduler_name",
                y="avg_waiting_time_ms",
                title="Average Waiting Time (ms)",
                y_label="Avg Waiting Time (ms)",
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            bar_comparison_chart(
                df,
                x="scheduler_name",
                y="p95_waiting_time_ms",
                title="95th Percentile Waiting Time (ms)",
                y_label="p95 Waiting Time (ms)",
            ),
            use_container_width=True,
        )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            bar_comparison_chart(
                df,
                x="scheduler_name",
                y="throughput_req_per_sec",
                title="Effective Arrival-Bounded Throughput (req/s)",
                y_label="Throughput (req/s)",
            ),
            use_container_width=True,
        )
    with c4:
        st.plotly_chart(
            bar_comparison_chart(
                df,
                x="scheduler_name",
                y="avg_execution_call_time_ms",
                title="Average Execution-Call Time (ms)",
                y_label="Execution-Call Time (ms)",
            ),
            use_container_width=True,
        )

    st.subheader("Realistic Arrivals Summary Table")
    st.dataframe(df, use_container_width=True, hide_index=True)

    render_info_panel(
        "<strong>Observation:</strong> Under timed arrivals, overall throughput is bounded by the arrival rate, "
        "while scheduling policy still directly impacts burst tail latency (p95 waiting time) and queue depth."
    )
