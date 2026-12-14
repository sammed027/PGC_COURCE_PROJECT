"""Section 6: Fairness Stress Test — First 40 scheduling decisions under contention."""

import pandas as pd
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import (
    dispatch_timeline_chart,
    fairness_comparison_chart,
    grouped_dispatch_chart,
)
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import (
    render_info_panel,
    render_kpi_card,
    render_section_header,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Experiment A: Fairness Stress Test",
        "Analyzing the first 40 scheduling decisions while Model A, B, and C queues remain simultaneously populated",
    )

    summary_df = load_csv_if_exists("exp_a_fairness_stress_summary.csv")
    disp_df = load_csv_if_exists("exp_a_fairness_stress_dispatches.csv")

    if summary_df is None or summary_df.empty:
        render_info_panel("Fairness Stress Test CSV not found. Run Experiment A from Scheduler Configuration.")
        return

    cols = st.columns(3)
    for col, (_, row) in zip(cols, summary_df.iterrows()):
        with col:
            render_kpi_card(
                str(row["scheduler_name"]),
                f"J={row['jains_fairness_index']:.4f} | J_w={row['weighted_fairness_index']:.4f}",
                f"Dispatches (A/B/C): {int(row['window_model_a_dispatches'])} / {int(row['window_model_b_dispatches'])} / {int(row['window_model_c_dispatches'])}",
            )

    melted_rows = []
    for _, row in summary_df.iterrows():
        melted_rows.extend(
            [
                {"scheduler_name": row["scheduler_name"], "model_name": "Model A", "dispatches": int(row["window_model_a_dispatches"])},
                {"scheduler_name": row["scheduler_name"], "model_name": "Model B", "dispatches": int(row["window_model_b_dispatches"])},
                {"scheduler_name": row["scheduler_name"], "model_name": "Model C", "dispatches": int(row["window_model_c_dispatches"])},
            ]
        )
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            grouped_dispatch_chart(pd.DataFrame(melted_rows), "First 40 Dispatches per Model"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            fairness_comparison_chart(summary_df, "Equal Fairness vs Weighted Fairness"),
            use_container_width=True,
        )

    if disp_df is not None and not disp_df.empty:
        st.plotly_chart(
            dispatch_timeline_chart(disp_df, "Dispatch Sequence Timeline (Decisions 1 to 40)"),
            use_container_width=True,
        )

    st.subheader("Fairness Stress Test Summary Table")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    render_info_panel(
        "<strong>Equal vs Weighted Fairness:</strong><br>"
        "• <strong>FCFS</strong> strictly serves arrival order, so when Model A requests arrive ahead of B and C, "
        "all 40 initial dispatches go to Model A (Jain's Index = <code>0.3333</code>, temporary starvation of B and C).<br>"
        "• <strong>Round Robin</strong> rotates across populated queues, yielding near-equal parity "
        "(14 / 13 / 13, Equal Jain's Index = <code>0.9988</code>).<br>"
        "• <strong>Weighted Round Robin (2:1:1)</strong> intentionally allocates 20 / 10 / 10 dispatches. Equal Jain's "
        "Index drops slightly (<code>0.8889</code>) because counts are unequal by design, while "
        "<strong>Weighted Jain's Index = 1.0000</strong> confirms exact adherence to configured priorities."
    )
