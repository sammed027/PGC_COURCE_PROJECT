"""Section 8: Sustained Load — Throughput, queue behavior, and request accounting."""

import pandas as pd
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import bar_comparison_chart, grouped_dispatch_chart
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import (
    render_info_panel,
    render_kpi_card,
    render_section_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Experiment C: Sustained Load",
        "450-request multi-model burst workload evaluating throughput, queue saturation, and zero request loss",
    )

    df = load_csv_if_exists("exp_c_sustained_load_summary.csv")
    if df is None or df.empty:
        render_info_panel("Sustained Load CSV not found. Run Experiment C from Scheduler Configuration.")
        return

    cols = st.columns(3)
    for col, (_, row) in zip(cols, df.iterrows()):
        with col:
            render_kpi_card(
                str(row["scheduler_name"]),
                f"{row['throughput_req_per_sec']:.1f} req/s",
                f"Completed: {int(row['completed_requests'])}/{int(row['expected_requests'])} | Failed: {int(row['failed_requests'])} | Max Q: {int(row['max_sampled_queue_length'])}",
            )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            bar_comparison_chart(
                df,
                x="scheduler_name",
                y="throughput_req_per_sec",
                title="Sustained Load Throughput (req/s)",
                y_label="Throughput (req/s)",
            ),
            use_container_width=True,
        )
    with c2:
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

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            bar_comparison_chart(
                df,
                x="scheduler_name",
                y="avg_sampled_queue_length",
                title="Average Sampled Queue Length",
                y_label="Avg Queue Length",
            ),
            use_container_width=True,
        )
    with c4:
        disp_rows = []
        for _, row in df.iterrows():
            disp_rows.extend(
                [
                    {"scheduler_name": row["scheduler_name"], "model_name": "Model A", "dispatches": int(row["dispatches_model_a"])},
                    {"scheduler_name": row["scheduler_name"], "model_name": "Model B", "dispatches": int(row["dispatches_model_b"])},
                    {"scheduler_name": row["scheduler_name"], "model_name": "Model C", "dispatches": int(row["dispatches_model_c"])},
                ]
            )
        st.plotly_chart(
            grouped_dispatch_chart(pd.DataFrame(disp_rows), "Completed Requests per Model"),
            use_container_width=True,
        )

    st.subheader("Sustained Load Summary Table")
    st.dataframe(df, use_container_width=True, hide_index=True)
