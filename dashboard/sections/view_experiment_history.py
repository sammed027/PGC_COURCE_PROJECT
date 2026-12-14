"""Page 8: Experiment History — Actual records, algorithm filtering, trial comparison, CSV export."""

from typing import Dict, List
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.config import RESULTS_DIR
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import SCHEDULER_COLORS, _apply_saas_layout
from dashboard.components.data_loader import load_validated_csv
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_empty_state,
    render_page_header,
)


def _collect_real_history() -> List[Dict[str, str]]:
    """Build experiment history rows strictly from existing CSV files and session runs."""
    rows: List[Dict[str, str]] = []

    specs = [
        ("exp_a_summary", "Experiment A: Fairness Stress Test", "scheduler_name", "completed_requests", "failed_requests", "full_run_throughput_req_per_sec"),
        ("exp_b_summary", "Experiment B: Realistic Arrivals", "scheduler_name", "completed_requests", "failed_requests", "throughput_req_per_sec"),
        ("exp_c_summary", "Experiment C: Sustained Load", "scheduler_name", "completed_requests", "failed_requests", "throughput_req_per_sec"),
        ("exp_d_summary", "Experiment D: Repeated High-Contention (5 Trials)", "scheduler_name", "total_completed", "total_failed", "throughput_mean"),
        ("exp_e_summary", "Experiment E: Sequential vs. AsyncInferQueue", "mode", "completed_requests", "failed_requests", "throughput_req_per_sec"),
    ]

    for key, exp_label, sched_col, comp_col, fail_col, thr_col in specs:
        res = load_validated_csv(key, required_columns=(sched_col, comp_col, fail_col, thr_col, "timestamp_utc"))
        if not res.ok or res.df is None:
            continue
        for _, r in res.df.iterrows():
            failed = int(r[fail_col])
            status = "Completed" if failed == 0 else f"Failed ({failed})"
            ts = str(r["timestamp_utc"])[:19].replace("T", " ") + " UTC"
            rows.append(
                {
                    "Experiment Name": exp_label,
                    "Scheduler": str(r[sched_col]),
                    "Requests": f"{int(r[comp_col]):,}",
                    "Status": status,
                    "Throughput": f"{float(r[thr_col]):.1f} req/s",
                    "Date & Time": ts,
                }
            )

    for idx, rec in enumerate(st.session_state.get("live_run_history", []), start=1):
        failed = int(rec.get("failed", 0))
        rows.append(
            {
                "Experiment Name": f"Session Live Batch #{idx}",
                "Scheduler": str(rec.get("scheduler_name", "")),
                "Requests": f"{int(rec.get('completed', 0)):,}",
                "Status": "Completed" if failed == 0 else f"Failed ({failed})",
                "Throughput": f"{float(rec.get('throughput_req_per_sec', 0.0)):.1f} req/s",
                "Date & Time": "Current Session",
            }
        )

    return rows


def _trial_comparison_chart(trials_df: pd.DataFrame, y_col: str, title: str, y_label: str) -> go.Figure:
    fig = go.Figure()
    for sname in trials_df["scheduler_name"].unique().tolist():
        sub = trials_df[trials_df["scheduler_name"] == sname].sort_values("trial_id")
        color = SCHEDULER_COLORS.get(str(sname), "#8B7CFF")
        fig.add_trace(
            go.Scatter(
                x=sub["trial_id"],
                y=sub[y_col],
                name=str(sname),
                mode="lines+markers",
                line=dict(color=color, width=2.2),
                marker=dict(size=7, color=color),
                hovertemplate=f"{sname}<br>Trial %{{x}}<br>{y_label}: %{{y:.2f}}<extra></extra>",
            )
        )
    fig.update_layout(xaxis_title="Trial Number", yaxis_title=y_label)
    fig.update_xaxes(dtick=1)
    return _apply_saas_layout(fig, title, height=320)


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Experiment History page."""
    history_rows = _collect_real_history()
    render_page_header(
        "Experiment History",
        "Audit recorded benchmark runs, filter by algorithm, compare trials, and export CSV files.",
        right_html=badge_html(f"{len(history_rows)} Recorded Runs", "muted"),
    )

    if not history_rows:
        render_empty_state(
            "No recorded experiments found",
            "Run any experiment from Scheduler Configuration or Live Monitor to populate experiment history.",
        )
        return

    hist_df = pd.DataFrame(history_rows)
    all_algos = sorted(hist_df["Scheduler"].unique().tolist())
    selected_algos = st.multiselect("Filter by Algorithm", options=all_algos, default=all_algos)

    filtered_hist = hist_df[hist_df["Scheduler"].isin(selected_algos)] if selected_algos else hist_df.iloc[0:0]
    if filtered_hist.empty:
        render_empty_state("No matching experiment records", "Select at least one algorithm in the filter above.")
    else:
        render_clean_table(filtered_hist, max_rows=50)

    # Trial Comparison Section (Experiment D repeated trials)
    st.markdown("---")
    st.markdown('<div class="section-kicker">Trial-by-Trial Comparison (High-Contention Repeated Trials)</div>', unsafe_allow_html=True)
    trials_res = load_validated_csv(
        "exp_d_raw",
        required_columns=("trial_id", "scheduler_name", "throughput_req_per_sec", "avg_waiting_time_ms"),
    )
    if trials_res.ok and trials_res.df is not None:
        t_df = trials_res.df
        if selected_algos:
            t_filtered = t_df[t_df["scheduler_name"].isin(selected_algos)]
        else:
            t_filtered = t_df.iloc[0:0]
        if not t_filtered.empty:
            tc1, tc2 = st.columns(2)
            with tc1:
                st.plotly_chart(
                    _trial_comparison_chart(t_filtered, "throughput_req_per_sec", "Throughput Across Trials", "Throughput (req/s)"),
                    width="stretch",
                )
            with tc2:
                st.plotly_chart(
                    _trial_comparison_chart(t_filtered, "avg_waiting_time_ms", "Average Waiting Time Across Trials", "Avg Wait (ms)"),
                    width="stretch",
                )
        else:
            render_empty_state("No matching trial data", "Include FCFS, Round Robin, or Weighted Round Robin in the filter above to compare trials.")
    else:
        render_empty_state("Trial dataset unavailable", trials_res.error)

    # Detailed Results View: inspect individual trials & summary statistics
    st.markdown("---")
    st.markdown('<div class="section-kicker">Detailed Experiment Inspector & CSV Downloads</div>', unsafe_allow_html=True)

    inspect_options = {
        "Experiment D — Individual Trials & Summary": ("exp_d_summary", "exp_d_raw"),
        "Experiment A — Fairness Stress Summary & Dispatch Window": ("exp_a_summary", "exp_a_dispatches"),
        "Experiment B — Realistic Arrivals Summary & Raw Requests": ("exp_b_summary", "exp_b_raw"),
        "Experiment C — Sustained Load Summary & Raw Requests": ("exp_c_summary", "exp_c_raw"),
        "Experiment E — Sequential vs. Async Summary & Raw Requests": ("exp_e_summary", "exp_e_raw"),
    }

    selected_detail = st.selectbox("Select Dataset to Inspect", options=list(inspect_options.keys()))
    sum_key, detail_key = inspect_options[selected_detail]
    sum_res = load_validated_csv(sum_key)
    det_res = load_validated_csv(detail_key)

    tab_sum, tab_trials = st.tabs(["Summary Statistics", "Individual Trials / Raw Records"])
    with tab_sum:
        if sum_res.ok and sum_res.df is not None:
            render_clean_table(sum_res.df, max_rows=20)
            if sum_res.path.exists():
                st.download_button(
                    f"Download {sum_res.filename}",
                    data=sum_res.path.read_bytes(),
                    file_name=sum_res.filename,
                    mime="text/csv",
                )
        else:
            render_empty_state("Summary CSV unavailable", sum_res.error)

    with tab_trials:
        if det_res.ok and det_res.df is not None:
            df_det = det_res.df
            if selected_algos and "scheduler_name" in df_det.columns:
                df_det = df_det[df_det["scheduler_name"].isin(selected_algos)]
            st.caption(f"Showing up to 30 rows from {det_res.filename} ({len(df_det):,} matching rows).")
            render_clean_table(df_det, max_rows=30)
            if det_res.path.exists():
                st.download_button(
                    f"Download {det_res.filename}",
                    data=det_res.path.read_bytes(),
                    file_name=det_res.filename,
                    mime="text/csv",
                )
        else:
            render_empty_state("Detail CSV unavailable", det_res.error)
