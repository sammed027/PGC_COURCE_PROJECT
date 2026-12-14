"""Section 9: Repeated High-Contention Experiment — 5 trials x 1,500 requests x 3 schedulers."""

import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import bar_comparison_chart, trial_trend_chart
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import (
    render_info_panel,
    render_kpi_card,
    render_section_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Experiment D: Repeated High-Contention Benchmark",
        "15 independent runs (5 trials x 3 schedulers x 1,500 requests) reporting mean and standard deviation",
    )

    summary_df = load_csv_if_exists("exp_d_high_contention_summary.csv")
    trials_df = load_csv_if_exists("exp_d_high_contention_raw.csv")

    if summary_df is None or trials_df is None:
        render_info_panel("High-Contention CSVs not found. Run Experiment D from Scheduler Configuration.")
        return

    cols = st.columns(3)
    for col, (_, row) in zip(cols, summary_df.iterrows()):
        with col:
            render_kpi_card(
                str(row["scheduler_name"]),
                f"{row['throughput_mean']:.1f} ± {row['throughput_std']:.1f} req/s",
                f"Wait: {row['waiting_ms_mean']:.1f} ± {row['waiting_ms_std']:.1f} ms | Completed: {int(row['total_completed'])}",
            )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            bar_comparison_chart(
                summary_df,
                x="scheduler_name",
                y="throughput_mean",
                error_y="throughput_std",
                title="Mean Throughput ± Std Dev (req/s)",
                y_label="Throughput (req/s)",
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            bar_comparison_chart(
                summary_df,
                x="scheduler_name",
                y="waiting_ms_mean",
                error_y="waiting_ms_std",
                title="Mean Waiting Time ± Std Dev (ms)",
                y_label="Waiting Time (ms)",
            ),
            use_container_width=True,
        )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            trial_trend_chart(
                trials_df,
                y_col="throughput_req_per_sec",
                title="Per-Trial Throughput Stability (Trials 1-5)",
                y_label="Throughput (req/s)",
            ),
            use_container_width=True,
        )
    with c4:
        st.plotly_chart(
            trial_trend_chart(
                trials_df,
                y_col="avg_waiting_time_ms",
                title="Per-Trial Average Waiting Time (Trials 1-5)",
                y_label="Avg Waiting Time (ms)",
            ),
            use_container_width=True,
        )

    st.subheader("Aggregated Summary (Mean & Standard Deviation)")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Individual Trial Records (15 Independent Runs)")
    st.dataframe(trials_df, use_container_width=True, hide_index=True)
