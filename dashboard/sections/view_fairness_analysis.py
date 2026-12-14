"""Page 7: Fairness Analysis — Equal vs. Weighted Jain's Fairness Index and model distribution."""

import pandas as pd
import streamlit as st

from backend.inference.engine import OpenVINOInferenceEngine
from backend.metrics.fairness import FAIRNESS_DOCUMENTATION
from dashboard.components.charts import (
    dispatch_timeline_chart,
    fairness_comparison_chart,
    model_dispatch_grouped_chart,
)
from dashboard.components.data_loader import load_validated_csv
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_empty_state,
    render_kpi_card,
    render_note,
    render_page_header,
)


FAIRNESS_EXPERIMENTS = [
    "Fairness Stress Test (Exp A — First 40 Turns)",
    "Realistic Arrivals (Exp B — Full Run)",
    "Sustained Load (Exp C — Full Run)",
    "Repeated High-Contention (Exp D — 5-Trial Mean)",
]


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Fairness Analysis page."""
    render_page_header(
        "Fairness Analysis",
        "Quantify Equal vs. Weighted Jain's Fairness Index and per-model dispatch allocation.",
        right_html=badge_html("Jain's Index (0 to 1)", "purple"),
    )

    exp_choice = st.selectbox("Experiment Dataset (Recorded CSV Benchmarks)", options=FAIRNESS_EXPERIMENTS, index=0)
    st.markdown(
        f"<div style='margin-bottom:0.75rem;'>{badge_html('Source: Recorded Experiment CSV', 'purple')}</div>",
        unsafe_allow_html=True,
    )

    if exp_choice.startswith("Fairness Stress Test"):
        res_sum = load_validated_csv(
            "exp_a_summary",
            required_columns=(
                "scheduler_name",
                "window_model_a_dispatches",
                "window_model_b_dispatches",
                "window_model_c_dispatches",
                "jains_fairness_index",
                "weighted_fairness_index",
                "wrr_weights",
            ),
        )
        res_disp = load_validated_csv(
            "exp_a_dispatches",
            required_columns=("decision_index", "scheduler_name", "model_name", "request_id", "arrival_seq"),
        )
        if not res_sum.ok or res_sum.df is None:
            render_empty_state("Fairness Stress Test data unavailable", res_sum.error)
            return

        exp_a_sum = res_sum.df
        k_cols = st.columns(3)
        for col, (_, row) in zip(k_cols, exp_a_sum.iterrows()):
            sname = str(row["scheduler_name"])
            eq_j = float(row["jains_fairness_index"])
            wt_j = float(row["weighted_fairness_index"])
            turns = f"{int(row['window_model_a_dispatches'])} / {int(row['window_model_b_dispatches'])} / {int(row['window_model_c_dispatches'])}"
            with col:
                render_kpi_card(
                    f"{sname} (1st 40 Turns: {turns})",
                    f"Equal: {eq_j:.3f}",
                    f"Weighted Fairness: {wt_j:.3f}  •  WRR Weights: {row['wrr_weights']}",
                    icon="scale",
                    accent_color="#39C6A5" if wt_j >= 0.99 else "#8B7CFF",
                )

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                fairness_comparison_chart(exp_a_sum, "Equal vs. Weighted Fairness Index Comparison"),
                width="stretch",
            )
        with c2:
            melted = []
            for _, r in exp_a_sum.iterrows():
                melted.extend(
                    [
                        {"scheduler_name": r["scheduler_name"], "model_name": "Model A", "dispatches": int(r["window_model_a_dispatches"])},
                        {"scheduler_name": r["scheduler_name"], "model_name": "Model B", "dispatches": int(r["window_model_b_dispatches"])},
                        {"scheduler_name": r["scheduler_name"], "model_name": "Model C", "dispatches": int(r["window_model_c_dispatches"])},
                    ]
                )
            st.plotly_chart(
                model_dispatch_grouped_chart(pd.DataFrame(melted), "Model-Wise Request Distribution (First 40 Turns)"),
                width="stretch",
            )

        if res_disp.ok and res_disp.df is not None:
            st.plotly_chart(
                dispatch_timeline_chart(res_disp.df, "Scheduler Decision Sequence (Turns 1 to 40)"),
                width="stretch",
            )

        summary_table = pd.DataFrame(
            {
                "Scheduler": exp_a_sum["scheduler_name"],
                "Model A (1st 40)": exp_a_sum["window_model_a_dispatches"],
                "Model B (1st 40)": exp_a_sum["window_model_b_dispatches"],
                "Model C (1st 40)": exp_a_sum["window_model_c_dispatches"],
                "Equal Fairness Index": exp_a_sum["jains_fairness_index"].map(lambda v: f"{float(v):.4f}"),
                "Weighted Fairness Index": exp_a_sum["weighted_fairness_index"].map(lambda v: f"{float(v):.4f}"),
            }
        )

    elif exp_choice.startswith("Repeated High-Contention"):
        res_sum = load_validated_csv(
            "exp_d_summary",
            required_columns=("scheduler_name", "jains_fairness_mean", "weighted_fairness_mean", "total_completed"),
        )
        if not res_sum.ok or res_sum.df is None:
            render_empty_state("High-Contention summary unavailable", res_sum.error)
            return

        df_norm = res_sum.df.rename(
            columns={
                "jains_fairness_mean": "jains_fairness_index",
                "weighted_fairness_mean": "weighted_fairness_index",
            }
        )
        k_cols = st.columns(3)
        for col, (_, row) in zip(k_cols, df_norm.iterrows()):
            with col:
                render_kpi_card(
                    str(row["scheduler_name"]),
                    f"Equal: {float(row['jains_fairness_index']):.3f}",
                    f"Weighted: {float(row['weighted_fairness_index']):.3f}  •  Completed: {int(row['total_completed']):,}",
                    icon="scale",
                )
        st.plotly_chart(
            fairness_comparison_chart(df_norm, "Equal vs. Weighted Fairness Index (5-Trial Mean)"),
            width="stretch",
        )
        summary_table = pd.DataFrame(
            {
                "Scheduler": df_norm["scheduler_name"],
                "Total Completed": df_norm["total_completed"].map(lambda v: f"{int(v):,}"),
                "Equal Fairness Index": df_norm["jains_fairness_index"].map(lambda v: f"{float(v):.4f}"),
                "Weighted Fairness Index": df_norm["weighted_fairness_index"].map(lambda v: f"{float(v):.4f}"),
            }
        )

    else:
        key = "exp_b_summary" if exp_choice.startswith("Realistic") else "exp_c_summary"
        res_sum = load_validated_csv(
            key,
            required_columns=(
                "scheduler_name",
                "jains_fairness_index",
                "weighted_fairness_index",
                "dispatches_model_a",
                "dispatches_model_b",
                "dispatches_model_c",
            ),
        )
        if not res_sum.ok or res_sum.df is None:
            render_empty_state("Fairness dataset unavailable", res_sum.error)
            return

        df_s = res_sum.df
        k_cols = st.columns(3)
        for col, (_, row) in zip(k_cols, df_s.iterrows()):
            with col:
                render_kpi_card(
                    str(row["scheduler_name"]),
                    f"Equal: {float(row['jains_fairness_index']):.3f}",
                    f"Weighted: {float(row['weighted_fairness_index']):.3f}  •  A/B/C: {int(row['dispatches_model_a'])}/{int(row['dispatches_model_b'])}/{int(row['dispatches_model_c'])}",
                    icon="scale",
                )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                fairness_comparison_chart(df_s, "Equal vs. Weighted Fairness Index (Full Run)"),
                width="stretch",
            )
        with c2:
            melted = []
            for _, r in df_s.iterrows():
                melted.extend(
                    [
                        {"scheduler_name": r["scheduler_name"], "model_name": "Model A", "dispatches": int(r["dispatches_model_a"])},
                        {"scheduler_name": r["scheduler_name"], "model_name": "Model B", "dispatches": int(r["dispatches_model_b"])},
                        {"scheduler_name": r["scheduler_name"], "model_name": "Model C", "dispatches": int(r["dispatches_model_c"])},
                    ]
                )
            st.plotly_chart(
                model_dispatch_grouped_chart(pd.DataFrame(melted), "Model-Wise Request Distribution (Full Run)"),
                width="stretch",
            )
        summary_table = pd.DataFrame(
            {
                "Scheduler": df_s["scheduler_name"],
                "Model A": df_s["dispatches_model_a"],
                "Model B": df_s["dispatches_model_b"],
                "Model C": df_s["dispatches_model_c"],
                "Equal Fairness Index": df_s["jains_fairness_index"].map(lambda v: f"{float(v):.4f}"),
                "Weighted Fairness Index": df_s["weighted_fairness_index"].map(lambda v: f"{float(v):.4f}"),
            }
        )

    col_e, col_w = st.columns(2)
    with col_e:
        render_note(
            "Equal Allocation (Equal Jain's Index):",
            "Evaluates raw dispatch counts (x_i = count_i). Round Robin scores near 1.000 because every waiting model receives "
            "the same number of turns under contention, preventing starvation.",
        )
    with col_w:
        render_note(
            "Weighted Allocation (Weighted Jain's Index):",
            "Evaluates weight-normalized counts (x_i = count_i / weight_i). Weighted Round Robin achieves 1.000 when dispatches "
            "match configured weights (e.g., 20 / 10 / 10 for 2:1:1).",
        )

    st.markdown('<div class="section-kicker">Scheduler Fairness Comparison (Recorded CSV)</div>', unsafe_allow_html=True)
    render_clean_table(summary_table)

    live_m = st.session_state.get("last_live_metrics")
    if isinstance(live_m, dict):
        st.markdown('<div class="section-kicker">Live Session Fairness Snapshot (Separate from Recorded CSVs)</div>', unsafe_allow_html=True)
        render_clean_table(
            pd.DataFrame(
                [
                    {
                        "Source": "Live Session Run",
                        "Scheduler": live_m["scheduler_name"],
                        "Model A / B / C": f"{live_m['dispatch_counts'].get('Model A', 0)} / {live_m['dispatch_counts'].get('Model B', 0)} / {live_m['dispatch_counts'].get('Model C', 0)}",
                        "Equal Jain's Index": f"{float(live_m['jains_fairness_index']):.4f}",
                        "Weighted Fairness Index": f"{float(live_m['weighted_fairness_index']):.4f}",
                    }
                ]
            )
        )

    with st.expander("Metric Definition & Scope (from backend/metrics/fairness.py)"):
        st.caption(FAIRNESS_DOCUMENTATION)
