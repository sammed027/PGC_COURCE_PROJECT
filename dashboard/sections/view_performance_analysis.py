"""Page 6: Performance Analysis — 5 metric comparison charts, filters, table, and CSV exports."""

from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
import streamlit as st

from backend.config import RESULTS_DIR, SCHEDULER_NAMES
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import SCHEDULER_COLORS, _apply_saas_layout, scheduler_bar_chart
from dashboard.components.data_loader import load_validated_csv
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)
import plotly.graph_objects as go


EXPERIMENT_CHOICES = [
    "Repeated High-Contention (Exp D — 5 Trials)",
    "Sustained Load (Exp C — 450 Reqs)",
    "Realistic Arrivals (Exp B — 240 Reqs)",
    "Fairness Stress Test (Exp A — 120 Reqs)",
]


def _exp_a_queue_from_raw(raw_df: pd.DataFrame | None) -> Dict[str, Tuple[float, int]]:
    out: Dict[str, Tuple[float, int]] = {}
    if raw_df is None or raw_df.empty:
        return out
    req_cols = {"scheduler_name", "created_at_s", "dispatched_at_s", "completed_at_s"}
    if not req_cols.issubset(raw_df.columns):
        return out
    for sname in SCHEDULER_NAMES:
        sub = raw_df[raw_df["scheduler_name"] == sname]
        if sub.empty:
            continue
        t0 = float(sub["created_at_s"].min())
        t1 = float(sub["completed_at_s"].max())
        area = float((sub["dispatched_at_s"] - sub["created_at_s"]).clip(lower=0.0).sum())
        out[sname] = (area / max(1e-9, t1 - t0), int(len(sub)))
    return out


def _load_perf_data(exp_label: str) -> tuple[pd.DataFrame, str, str, bool, str]:
    """Load and validate performance metrics from actual saved CSV files."""
    if exp_label.startswith("Repeated High-Contention"):
        res_sum = load_validated_csv(
            "exp_d_summary",
            required_columns=(
                "scheduler_name",
                "total_completed",
                "total_failed",
                "throughput_mean",
                "throughput_std",
                "waiting_ms_mean",
                "waiting_ms_std",
                "exec_call_ms_mean",
                "exec_call_ms_std",
                "max_queue_mean",
                "avg_queue_mean",
                "execution_device",
                "timestamp_utc",
            ),
        )
        res_raw = load_validated_csv("exp_d_raw")
        if not res_sum.ok or res_sum.df is None:
            return pd.DataFrame(), res_sum.filename, res_raw.filename, False, res_sum.error

        sum_df = res_sum.df
        q_std, maxq_std = {}, {}
        if res_raw.ok and res_raw.df is not None and {"scheduler_name", "avg_sampled_queue_length", "max_sampled_queue_length"}.issubset(res_raw.df.columns):
            for sname, grp in res_raw.df.groupby("scheduler_name"):
                q_std[str(sname)] = float(grp["avg_sampled_queue_length"].std(ddof=1)) if len(grp) > 1 else 0.0
                maxq_std[str(sname)] = float(grp["max_sampled_queue_length"].std(ddof=1)) if len(grp) > 1 else 0.0

        rows = []
        for _, r in sum_df.iterrows():
            sname = str(r["scheduler_name"])
            rows.append(
                {
                    "scheduler_name": sname,
                    "completed": int(r["total_completed"]),
                    "failed": int(r["total_failed"]),
                    "throughput": float(r["throughput_mean"]),
                    "throughput_std": float(r["throughput_std"]),
                    "waiting_ms": float(r["waiting_ms_mean"]),
                    "waiting_ms_std": float(r["waiting_ms_std"]),
                    "exec_ms": float(r["exec_call_ms_mean"]),
                    "exec_ms_std": float(r["exec_call_ms_std"]),
                    "max_queue": float(r["max_queue_mean"]),
                    "max_queue_std": maxq_std.get(sname, 0.0),
                    "avg_queue": float(r["avg_queue_mean"]),
                    "avg_queue_std": q_std.get(sname, 0.0),
                    "device": str(r["execution_device"]),
                    "timestamp": str(r["timestamp_utc"]),
                }
            )
        return pd.DataFrame(rows), res_sum.filename, res_raw.filename, True, ""

    if exp_label.startswith("Fairness Stress Test"):
        res_sum = load_validated_csv(
            "exp_a_summary",
            required_columns=(
                "scheduler_name",
                "completed_requests",
                "failed_requests",
                "full_run_throughput_req_per_sec",
                "full_run_avg_waiting_ms",
                "full_run_avg_exec_call_ms",
                "execution_device",
                "timestamp_utc",
            ),
        )
        res_raw = load_validated_csv("exp_a_raw")
        if not res_sum.ok or res_sum.df is None:
            return pd.DataFrame(), res_sum.filename, res_raw.filename, False, res_sum.error
        sum_df = res_sum.df
        q_stats = _exp_a_queue_from_raw(res_raw.df)
        rows = []
        for _, r in sum_df.iterrows():
            sname = str(r["scheduler_name"])
            avg_q = float(r["avg_sampled_queue_length"]) if "avg_sampled_queue_length" in sum_df.columns else q_stats.get(sname, (0.0, 0))[0]
            max_q = float(r["max_sampled_queue_length"]) if "max_sampled_queue_length" in sum_df.columns else float(q_stats.get(sname, (0.0, int(r["total_workload_requests"])))[1])
            rows.append(
                {
                    "scheduler_name": sname,
                    "completed": int(r["completed_requests"]),
                    "failed": int(r["failed_requests"]),
                    "throughput": float(r["full_run_throughput_req_per_sec"]),
                    "throughput_std": 0.0,
                    "waiting_ms": float(r["full_run_avg_waiting_ms"]),
                    "waiting_ms_std": 0.0,
                    "exec_ms": float(r["full_run_avg_exec_call_ms"]),
                    "exec_ms_std": 0.0,
                    "max_queue": max_q,
                    "max_queue_std": 0.0,
                    "avg_queue": avg_q,
                    "avg_queue_std": 0.0,
                    "device": str(r["execution_device"]),
                    "timestamp": str(r["timestamp_utc"]),
                }
            )
        return pd.DataFrame(rows), res_sum.filename, res_raw.filename, False, ""

    sum_key, raw_key = ("exp_b_summary", "exp_b_raw") if exp_label.startswith("Realistic Arrivals") else ("exp_c_summary", "exp_c_raw")
    res_sum = load_validated_csv(
        sum_key,
        required_columns=(
            "scheduler_name",
            "completed_requests",
            "failed_requests",
            "throughput_req_per_sec",
            "avg_waiting_time_ms",
            "avg_execution_call_time_ms",
            "max_sampled_queue_length",
            "avg_sampled_queue_length",
            "execution_device",
            "timestamp_utc",
        ),
    )
    res_raw = load_validated_csv(raw_key)
    if not res_sum.ok or res_sum.df is None:
        return pd.DataFrame(), res_sum.filename, res_raw.filename, False, res_sum.error

    sum_df = res_sum.df
    rows = [
        {
            "scheduler_name": str(r["scheduler_name"]),
            "completed": int(r["completed_requests"]),
            "failed": int(r["failed_requests"]),
            "throughput": float(r["throughput_req_per_sec"]),
            "throughput_std": 0.0,
            "waiting_ms": float(r["avg_waiting_time_ms"]),
            "waiting_ms_std": 0.0,
            "exec_ms": float(r["avg_execution_call_time_ms"]),
            "exec_ms_std": 0.0,
            "max_queue": float(r["max_sampled_queue_length"]),
            "max_queue_std": 0.0,
            "avg_queue": float(r["avg_sampled_queue_length"]),
            "avg_queue_std": 0.0,
            "device": str(r["execution_device"]),
            "timestamp": str(r["timestamp_utc"]),
        }
        for _, r in sum_df.iterrows()
    ]
    return pd.DataFrame(rows), res_sum.filename, res_raw.filename, False, ""


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Performance Analysis page."""
    render_page_header(
        "Performance Analysis",
        "Compare throughput, latency, and queue depth across schedulers from saved CSV results.",
    )

    # Filters
    f1, f2 = st.columns([1.4, 1.3])
    with f1:
        exp_choice = st.selectbox("Experiment Type", options=EXPERIMENT_CHOICES, index=0)
    with f2:
        selected_scheds = st.multiselect(
            "Filter Schedulers",
            options=list(SCHEDULER_NAMES),
            default=list(SCHEDULER_NAMES),
        )

    df, sum_file, raw_file, has_std, err_msg = _load_perf_data(exp_choice)
    if df.empty:
        render_empty_state(
            "Experiment data unavailable",
            err_msg or f"Run '{exp_choice}' from Scheduler Configuration to generate {sum_file}.",
        )
        return

    if selected_scheds:
        df = df[df["scheduler_name"].isin(selected_scheds)].copy()

    if df.empty:
        render_empty_state("No matching scheduler rows", "Select at least one scheduler in the filter above.")
        return

    st.markdown(
        f"<div style='margin-bottom:0.85rem; display:flex; flex-wrap:wrap; gap:0.5rem; align-items:center;'>"
        f"{badge_html(f'Source: Recorded CSV ({sum_file})', 'purple')} "
        f"{badge_html(df['device'].iloc[0], 'green', dot=True)} "
        f"<span style='font-size:0.8rem; color:#929AAA;'>Recorded: {df['timestamp'].iloc[0]}</span></div>",
        unsafe_allow_html=True,
    )

    total_comp = int(df["completed"].sum())
    total_fail = int(df["failed"].sum())
    best_thr_row = df.loc[df["throughput"].idxmax()]
    best_wait_row = df.loc[df["waiting_ms"].idxmin()]

    pk1, pk2, pk3, pk4 = st.columns(4)
    with pk1:
        render_kpi_card("Completed Requests", f"{total_comp:,}", f"Across {len(df)} scheduler(s)", icon="check-circle-2", accent_color="#39C6A5")
    with pk2:
        render_kpi_card("Failed Requests", f"{total_fail:,}", "Zero silent drops" if total_fail == 0 else "Check raw CSV", icon="alert-triangle", accent_color="#39C6A5" if total_fail == 0 else "#EF4444")
    with pk3:
        render_kpi_card("Highest Throughput", f"{float(best_thr_row['throughput']):.1f} req/s", str(best_thr_row["scheduler_name"]), icon="zap", accent_color="#39C6A5")
    with pk4:
        render_kpi_card("Lowest Avg Wait", f"{float(best_wait_row['waiting_ms']):.2f} ms", str(best_wait_row["scheduler_name"]), icon="clock")

    # Row 1: Throughput & Average Waiting Time
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            scheduler_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="throughput",
                error_col="throughput_std" if has_std else None,
                title="Throughput (req/s)",
                y_label="Requests / Second",
                value_fmt=".1f",
            ),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            scheduler_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="waiting_ms",
                error_col="waiting_ms_std" if has_std else None,
                title="Average Waiting Time (ms)",
                y_label="Waiting Time (ms)",
                value_fmt=".2f",
            ),
            width="stretch",
        )

    # Row 2: Average Execution-Call Time & Maximum Queue Length
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            scheduler_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="exec_ms",
                error_col="exec_ms_std" if has_std else None,
                title="Average Execution-Call Time (ms)",
                y_label="Execution-Call Time (ms)",
                value_fmt=".3f",
            ),
            width="stretch",
        )
    with c4:
        st.plotly_chart(
            scheduler_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="max_queue",
                error_col="max_queue_std" if has_std else None,
                title="Maximum Queue Length (requests)",
                y_label="Max Queue Length",
                value_fmt=".0f",
            ),
            width="stretch",
        )

    # Row 3: Average Sampled Queue Length + Seq vs Async snapshot if available
    c5, c6 = st.columns([1.0, 1.0])
    with c5:
        st.plotly_chart(
            scheduler_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="avg_queue",
                error_col="avg_queue_std" if has_std else None,
                title="Average Sampled Queue Length (requests)",
                y_label="Avg Sampled Queue Length",
                value_fmt=".1f",
            ),
            width="stretch",
        )
    with c6:
        exp_e_res = load_validated_csv("exp_e_summary", required_columns=("mode", "throughput_req_per_sec"))
        if exp_e_res.ok and exp_e_res.df is not None:
            st.plotly_chart(
                scheduler_bar_chart(
                    exp_e_res.df,
                    x_col="mode",
                    y_col="throughput_req_per_sec",
                    title="Sequential vs. AsyncInferQueue Throughput (Exp E)",
                    y_label="Throughput (req/s)",
                    x_label="Execution Mode",
                    value_fmt=".1f",
                ),
                width="stretch",
            )

    # Repeated-trial comparison when Exp D is selected
    if exp_choice.startswith("Repeated High-Contention"):
        trials_res = load_validated_csv(
            "exp_d_raw",
            required_columns=("trial_id", "scheduler_name", "throughput_req_per_sec", "avg_waiting_time_ms"),
        )
        if trials_res.ok and trials_res.df is not None:
            t_df = trials_res.df[trials_res.df["scheduler_name"].isin(selected_scheds)] if selected_scheds else trials_res.df
            if not t_df.empty:
                st.markdown('<div class="section-kicker">Comparison Across Repeated Trials (Trials 1 to 5)</div>', unsafe_allow_html=True)
                tc1, tc2 = st.columns(2)
                for col, metric_col, m_title, m_unit in (
                    (tc1, "throughput_req_per_sec", "Trial-by-Trial Throughput (req/s)", "Throughput (req/s)"),
                    (tc2, "avg_waiting_time_ms", "Trial-by-Trial Average Waiting Time (ms)", "Avg Wait (ms)"),
                ):
                    fig_t = go.Figure()
                    for sname in t_df["scheduler_name"].unique().tolist():
                        sub = t_df[t_df["scheduler_name"] == sname].sort_values("trial_id")
                        fig_t.add_trace(
                            go.Scatter(
                                x=sub["trial_id"],
                                y=sub[metric_col],
                                name=str(sname),
                                mode="lines+markers",
                                line=dict(color=SCHEDULER_COLORS.get(str(sname), "#8B7CFF"), width=2.1),
                                marker=dict(size=7),
                            )
                        )
                    fig_t.update_layout(xaxis_title="Trial Number", yaxis_title=m_unit)
                    fig_t.update_xaxes(dtick=1)
                    with col:
                        st.plotly_chart(_apply_saas_layout(fig_t, m_title, height=300), width="stretch")

    # Comparison Table with exact required columns
    st.markdown('<div class="section-kicker">Performance Comparison Table</div>', unsafe_allow_html=True)
    comp_df = pd.DataFrame(
        {
            "Algorithm": df["scheduler_name"],
            "Completed": df["completed"].map(lambda x: f"{int(x):,}"),
            "Failed": df["failed"].map(lambda x: f"{int(x):,}"),
            "Throughput": [
                f"{r['throughput']:.1f} ± {r['throughput_std']:.1f} req/s" if has_std else f"{r['throughput']:.1f} req/s"
                for _, r in df.iterrows()
            ],
            "Waiting Time": [
                f"{r['waiting_ms']:.2f} ± {r['waiting_ms_std']:.2f} ms" if has_std else f"{r['waiting_ms']:.2f} ms"
                for _, r in df.iterrows()
            ],
            "Execution Time": [
                f"{r['exec_ms']:.3f} ± {r['exec_ms_std']:.3f} ms" if has_std else f"{r['exec_ms']:.3f} ms"
                for _, r in df.iterrows()
            ],
            "Maximum Queue": df["max_queue"].map(lambda x: f"{float(x):.0f}"),
        }
    )
    render_clean_table(comp_df)

    # Clearly separate any live session batch from recorded CSV benchmarks
    live_m = st.session_state.get("last_live_metrics")
    if isinstance(live_m, dict):
        st.markdown("---")
        st.markdown('<div class="section-kicker">Live Session Measurement (Separate from Recorded CSVs)</div>', unsafe_allow_html=True)
        live_row = pd.DataFrame(
            [
                {
                    "Source": "Current Live Session",
                    "Algorithm": live_m["scheduler_name"],
                    "Device": live_m["execution_device"],
                    "Completed": live_m["completed_requests"],
                    "Failed": live_m["failed_requests"],
                    "Throughput": f"{float(live_m['throughput_req_per_sec']):.1f} req/s",
                    "Avg Wait": f"{float(live_m['avg_waiting_time_ms']):.2f} ms",
                    "Avg Exec Call": f"{float(live_m['avg_execution_call_time_ms']):.3f} ms",
                    "Max Queue": live_m["max_sampled_queue_length"],
                }
            ]
        )
        render_clean_table(live_row)

    # CSV Downloads
    d1, d2 = st.columns(2)
    for col, fname, label in (
        (d1, sum_file, f"Download Summary CSV ({sum_file})"),
        (d2, raw_file, f"Download Raw CSV ({raw_file})"),
    ):
        fpath: Path = RESULTS_DIR / fname
        with col:
            if fpath.exists():
                st.download_button(label=label, data=fpath.read_bytes(), file_name=fname, mime="text/csv", width="stretch")
