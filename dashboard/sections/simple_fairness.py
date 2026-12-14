"""Page 3: Fairness Explained — Visual proof of FCFS starvation vs RR & WRR fairness."""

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
    render_clean_table,
    render_kpi_card,
    render_section_header,
    render_viva_box,
)


def render(engine: OpenVINOInferenceEngine) -> None:
    render_section_header(
        "Fairness Comparison (Experiment A)",
        "Who gets the GPU first when all 3 models have waiting requests? (First 40 scheduling turns)",
    )

    summary_df = load_csv_if_exists("exp_a_fairness_stress_summary.csv")
    disp_df = load_csv_if_exists("exp_a_fairness_stress_dispatches.csv")

    if summary_df is None or summary_df.empty:
        st.info("Experiment A results not found. Run it from Live Demo -> Advanced Settings.")
        return

    # 3 simple summary cards
    cols = st.columns(3)
    notes = {
        "FCFS": "Only serves Model A first (starves B & C)",
        "Round Robin": "Equal turns for everyone (14 / 13 / 13)",
        "Weighted Round Robin": "Follows 2:1:1 priority (20 / 10 / 10)",
    }
    for col, (_, row) in zip(cols, summary_df.iterrows()):
        sname = str(row["scheduler_name"])
        with col:
            render_kpi_card(
                sname,
                f"{int(row['window_model_a_dispatches'])} / {int(row['window_model_b_dispatches'])} / {int(row['window_model_c_dispatches'])}",
                f"Fairness: {row['jains_fairness_index']:.2f}  •  {notes.get(sname, '')}",
            )

    melted = []
    for _, row in summary_df.iterrows():
        melted.extend(
            [
                {"scheduler_name": row["scheduler_name"], "model_name": "Model A", "dispatches": int(row["window_model_a_dispatches"])},
                {"scheduler_name": row["scheduler_name"], "model_name": "Model B", "dispatches": int(row["window_model_b_dispatches"])},
                {"scheduler_name": row["scheduler_name"], "model_name": "Model C", "dispatches": int(row["window_model_c_dispatches"])},
            ]
        )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            grouped_dispatch_chart(pd.DataFrame(melted), "Turns Given to Each Model (Out of First 40)"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            fairness_comparison_chart(summary_df, "Equal Fairness vs. Weighted Fairness Score"),
            use_container_width=True,
        )

    if disp_df is not None and not disp_df.empty:
        st.plotly_chart(
            dispatch_timeline_chart(disp_df, "Turn-by-Turn Timeline (1 to 40): Watch FCFS vs RR vs WRR"),
            use_container_width=True,
        )

    clean_summary = summary_df[
        [
            "scheduler_name",
            "window_model_a_dispatches",
            "window_model_b_dispatches",
            "window_model_c_dispatches",
            "jains_fairness_index",
            "weighted_fairness_index",
            "full_run_throughput_req_per_sec",
        ]
    ].rename(
        columns={
            "scheduler_name": "Scheduler",
            "window_model_a_dispatches": "Model A (1st 40)",
            "window_model_b_dispatches": "Model B (1st 40)",
            "window_model_c_dispatches": "Model C (1st 40)",
            "jains_fairness_index": "Equal Fairness",
            "weighted_fairness_index": "Weighted Fairness",
            "full_run_throughput_req_per_sec": "Throughput (req/s)",
        }
    )
    render_clean_table(clean_summary)

    render_viva_box(
        "Simple Viva Explanation (Equal vs. Weighted Fairness):",
        [
            "FCFS serves requests strictly by arrival time: since Model A arrived first, it took all 40 initial turns (Fairness = 0.33, starving Models B & C).",
            "Round Robin rotates A -> B -> C equally (14 / 13 / 13), achieving 0.999 equal fairness.",
            "Weighted Round Robin (2:1:1) gives Model A twice as many turns (20 / 10 / 10), achieving 1.000 Weighted Fairness.",
        ],
    )
