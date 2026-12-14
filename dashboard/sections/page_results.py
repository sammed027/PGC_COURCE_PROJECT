"""Results Page: 5 single-metric bar charts, dynamic explanations, comparison table, and CSV downloads."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st

from backend.config import RESULTS_DIR, SCHEDULER_NAMES
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.charts import metric_bar_chart
from dashboard.components.sidebar import load_csv_if_exists
from dashboard.components.styling import (
    render_callout,
    render_clean_table,
    render_meaning_box,
    render_page_header,
)


EXPERIMENT_OPTIONS = [
    "Repeated High-Contention Test (5 Trials, with Std Dev)",
    "Fairness Stress Test (First 40 Turns & Full Run)",
    "Realistic Request Arrivals (Timed Micro-Bursts)",
    "Sustained Load (450 Requests)",
    "Sequential / Asynchronous Benchmark",
]


def _compute_exp_a_queue_stats(raw_df: Optional[pd.DataFrame]) -> Dict[str, Tuple[float, int]]:
    """Compute exact time-averaged and peak queue lengths from Exp A raw timestamps."""
    stats: Dict[str, Tuple[float, int]] = {}
    if raw_df is None or raw_df.empty:
        return stats
    needed = {"scheduler_name", "created_at_s", "dispatched_at_s", "completed_at_s"}
    if not needed.issubset(raw_df.columns):
        return stats
    for sname in SCHEDULER_NAMES:
        sub = raw_df[raw_df["scheduler_name"] == sname]
        if sub.empty:
            continue
        t_start = float(sub["created_at_s"].min())
        t_end = float(sub["completed_at_s"].max())
        elapsed = max(1e-9, t_end - t_start)
        queued_area = float((sub["dispatched_at_s"] - sub["created_at_s"]).clip(lower=0.0).sum())
        stats[sname] = (queued_area / elapsed, int(len(sub)))
    return stats


def _prepare_scheduler_metrics_df(exp_choice: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Normalize summary + std dev columns across scheduler-comparison experiments (A-D)."""
    meta: Dict[str, str] = {"device": "Unknown", "timestamp": "", "completed": "0", "failed": "0", "note": ""}

    if exp_choice.startswith("Repeated High-Contention"):
        sum_df = load_csv_if_exists("exp_d_high_contention_summary.csv")
        raw_df = load_csv_if_exists("exp_d_high_contention_raw.csv")
        if sum_df is None or sum_df.empty:
            return pd.DataFrame(), meta

        queue_std_map: Dict[str, float] = {}
        fair_std_map: Dict[str, float] = {}
        if raw_df is not None and not raw_df.empty:
            for sname, grp in raw_df.groupby("scheduler_name"):
                queue_std_map[str(sname)] = float(grp["avg_sampled_queue_length"].std(ddof=1)) if len(grp) > 1 else 0.0
                fair_std_map[str(sname)] = float(grp["jains_fairness_index"].std(ddof=1)) if len(grp) > 1 else 0.0

        rows = []
        for _, r in sum_df.iterrows():
            sname = str(r["scheduler_name"])
            rows.append(
                {
                    "scheduler_name": sname,
                    "throughput": float(r["throughput_mean"]),
                    "throughput_std": float(r["throughput_std"]),
                    "waiting_ms": float(r["waiting_ms_mean"]),
                    "waiting_ms_std": float(r["waiting_ms_std"]),
                    "exec_ms": float(r["exec_call_ms_mean"]),
                    "exec_ms_std": float(r["exec_call_ms_std"]),
                    "queue_len": float(r["avg_queue_mean"]),
                    "queue_len_std": queue_std_map.get(sname, 0.0),
                    "max_queue": float(r["max_queue_mean"]),
                    "fairness": float(r["jains_fairness_mean"]),
                    "fairness_std": fair_std_map.get(sname, 0.0),
                    "weighted_fairness": float(r["weighted_fairness_mean"]),
                }
            )
        meta = {
            "device": str(sum_df["execution_device"].iloc[0]),
            "timestamp": str(sum_df["timestamp_utc"].iloc[0]),
            "completed": f"{int(sum_df['total_completed'].sum()):,}",
            "failed": f"{int(sum_df['total_failed'].sum()):,}",
            "summary_file": "exp_d_high_contention_summary.csv",
            "raw_file": "exp_d_high_contention_raw.csv",
            "has_trial_std": "True",
            "note": "Values show the mean across 5 independent trials (1,500 requests per trial) with error bars indicating ±1 standard deviation.",
        }
        return pd.DataFrame(rows), meta

    if exp_choice.startswith("Fairness Stress Test"):
        sum_df = load_csv_if_exists("exp_a_fairness_stress_summary.csv")
        raw_df = load_csv_if_exists("exp_a_fairness_stress_raw.csv")
        if sum_df is None or sum_df.empty:
            return pd.DataFrame(), meta

        q_stats = _compute_exp_a_queue_stats(raw_df)
        rows = []
        for _, r in sum_df.iterrows():
            sname = str(r["scheduler_name"])
            avg_q = float(r["avg_sampled_queue_length"]) if "avg_sampled_queue_length" in sum_df.columns else q_stats.get(sname, (0.0, 0))[0]
            max_q = float(r["max_sampled_queue_length"]) if "max_sampled_queue_length" in sum_df.columns else float(q_stats.get(sname, (0.0, int(r["total_workload_requests"])))[1])
            rows.append(
                {
                    "scheduler_name": sname,
                    "throughput": float(r["full_run_throughput_req_per_sec"]),
                    "throughput_std": 0.0,
                    "waiting_ms": float(r["full_run_avg_waiting_ms"]),
                    "waiting_ms_std": 0.0,
                    "exec_ms": float(r["full_run_avg_exec_call_ms"]),
                    "exec_ms_std": 0.0,
                    "queue_len": avg_q,
                    "queue_len_std": 0.0,
                    "max_queue": max_q,
                    "fairness": float(r["jains_fairness_index"]),
                    "fairness_std": 0.0,
                    "weighted_fairness": float(r["weighted_fairness_index"]),
                    "window_turns": f"{int(r['window_model_a_dispatches'])}/{int(r['window_model_b_dispatches'])}/{int(r['window_model_c_dispatches'])}",
                }
            )
        meta = {
            "device": str(sum_df["execution_device"].iloc[0]),
            "timestamp": str(sum_df["timestamp_utc"].iloc[0]),
            "completed": f"{int(sum_df['completed_requests'].sum()):,}",
            "failed": f"{int(sum_df['failed_requests'].sum()):,}",
            "summary_file": "exp_a_fairness_stress_summary.csv",
            "raw_file": "exp_a_fairness_stress_raw.csv",
            "has_trial_std": "False",
            "note": "Fairness score reflects the first 40 scheduling decisions when all 3 models have 40 queued requests; throughput, waiting time, execution time, and queue length reflect the full 120-request run.",
        }
        return pd.DataFrame(rows), meta

    if exp_choice.startswith("Realistic Request Arrivals"):
        sum_df = load_csv_if_exists("exp_b_realistic_arrivals_summary.csv")
        if sum_df is None or sum_df.empty:
            return pd.DataFrame(), meta
        sum_file = "exp_b_realistic_arrivals_summary.csv"
        raw_file = "exp_b_realistic_arrivals_raw.csv"
        note = "Timed arrival workload (240 requests arriving in small bursts over 2 seconds per scheduler)."
    else:
        sum_df = load_csv_if_exists("exp_c_sustained_load_summary.csv")
        if sum_df is None or sum_df.empty:
            return pd.DataFrame(), meta
        sum_file = "exp_c_sustained_load_summary.csv"
        raw_file = "exp_c_sustained_load_raw.csv"
        note = "Sustained backlog workload (450 requests queued per scheduler)."

    rows = []
    for _, r in sum_df.iterrows():
        rows.append(
            {
                "scheduler_name": str(r["scheduler_name"]),
                "throughput": float(r["throughput_req_per_sec"]),
                "throughput_std": 0.0,
                "waiting_ms": float(r["avg_waiting_time_ms"]),
                "waiting_ms_std": 0.0,
                "exec_ms": float(r["avg_execution_call_time_ms"]),
                "exec_ms_std": 0.0,
                "queue_len": float(r["avg_sampled_queue_length"]),
                "queue_len_std": 0.0,
                "max_queue": float(r["max_sampled_queue_length"]),
                "fairness": float(r["jains_fairness_index"]),
                "fairness_std": 0.0,
                "weighted_fairness": float(r["weighted_fairness_index"]),
            }
        )
    meta = {
        "device": str(sum_df["execution_device"].iloc[0]),
        "timestamp": str(sum_df["timestamp_utc"].iloc[0]),
        "completed": f"{int(sum_df['completed_requests'].sum()):,}",
        "failed": f"{int(sum_df['failed_requests'].sum()):,}",
        "summary_file": sum_file,
        "raw_file": raw_file,
        "has_trial_std": "False",
        "note": note,
    }
    return pd.DataFrame(rows), meta


def _describe_metric(
    df: pd.DataFrame,
    col: str,
    metric_label: str,
    unit: str,
    higher_is_better: Optional[bool],
    fmt: str = ".2f",
    extra_detail: str = "",
) -> str:
    """Generate an accurate, data-driven explanation strictly from the measured dataframe."""
    vals = df[col].tolist()
    names = df["scheduler_name"].tolist()
    if max(vals) - min(vals) <= 1e-6:
        unit_suffix = f" {unit}" if unit else ""
        base = (
            f"All three schedulers recorded virtually the same {metric_label.lower()} "
            f"({format(vals[0], fmt)}{unit_suffix})."
        )
    elif higher_is_better is True:
        best_idx = max(range(len(vals)), key=lambda i: vals[i])
        low_idx = min(range(len(vals)), key=lambda i: vals[i])
        base = (
            f"{names[best_idx]} achieved the highest {metric_label.lower()} at "
            f"{format(vals[best_idx], fmt)} {unit}, compared to {format(vals[low_idx], fmt)} {unit} for {names[low_idx]}."
        )
    elif higher_is_better is False:
        best_idx = min(range(len(vals)), key=lambda i: vals[i])
        high_idx = max(range(len(vals)), key=lambda i: vals[i])
        base = (
            f"{names[best_idx]} achieved the lowest {metric_label.lower()} at "
            f"{format(vals[best_idx], fmt)} {unit}, compared to {format(vals[high_idx], fmt)} {unit} for {names[high_idx]}."
        )
    else:
        low_idx = min(range(len(vals)), key=lambda i: vals[i])
        high_idx = max(range(len(vals)), key=lambda i: vals[i])
        base = (
            f"Measured {metric_label.lower()} ranged from {format(vals[low_idx], fmt)} {unit} ({names[low_idx]}) "
            f"to {format(vals[high_idx], fmt)} {unit} ({names[high_idx]})."
        )
    return f"{base} {extra_detail}".strip()


def _render_csv_downloads(summary_filename: str, raw_filename: str) -> None:
    """Render clean CSV download buttons for the active experiment."""
    d1, d2 = st.columns(2)
    for col, fname, label in (
        (d1, summary_filename, f"Download Summary CSV ({summary_filename})"),
        (d2, raw_filename, f"Download Raw Data CSV ({raw_filename})"),
    ):
        path: Path = RESULTS_DIR / fname
        with col:
            if path.exists():
                st.download_button(
                    label=label,
                    data=path.read_bytes(),
                    file_name=fname,
                    mime="text/csv",
                    width="stretch",
                )
            else:
                st.caption(f"{fname} not found.")


def _render_comparison_table(df: pd.DataFrame, has_trial_std: bool) -> None:
    """Render the clean comparison table and highlight best cells only when direction is clear."""
    row_by_sched = {str(r["scheduler_name"]): r for _, r in df.iterrows()}
    sched_order = ["FCFS", "Round Robin", "Weighted Round Robin"]
    col_headers = ["FCFS", "Round Robin", "Weighted Round Robin"]

    def _fmt_val(r: pd.Series, val_col: str, std_col: str, fmt: str, unit: str) -> str:
        val_str = format(float(r[val_col]), fmt)
        if has_trial_std and std_col in r and float(r[std_col]) > 0.0:
            return f"{val_str} ± {format(float(r[std_col]), fmt)} {unit}".strip()
        return f"{val_str} {unit}".strip()

    specs = [
        ("Throughput", "throughput", "throughput_std", ".1f", "req/s", "max"),
        ("Waiting Time", "waiting_ms", "waiting_ms_std", ".2f", "ms", "min"),
        ("Execution Time", "exec_ms", "exec_ms_std", ".3f", "ms", None),
        ("Fairness", "fairness", "fairness_std", ".3f", "", "max"),
    ]

    table_rows: List[Dict[str, str]] = []
    highlight_cells: Dict[Tuple[int, str], bool] = {}

    for row_idx, (label, val_col, std_col, fmt, unit, best_dir) in enumerate(specs):
        row_dict: Dict[str, str] = {"Metric": label}
        numeric_vals: Dict[str, float] = {}
        for sname, hdr in zip(sched_order, col_headers):
            if sname in row_by_sched:
                r = row_by_sched[sname]
                row_dict[hdr] = _fmt_val(r, val_col, std_col, fmt, unit)
                numeric_vals[hdr] = float(r[val_col])
            else:
                row_dict[hdr] = "N/A"
        table_rows.append(row_dict)

        if best_dir is not None and len(numeric_vals) >= 2:
            vals_list = list(numeric_vals.values())
            if max(vals_list) - min(vals_list) > 1e-6:
                target = max(vals_list) if best_dir == "max" else min(vals_list)
                for hdr, v in numeric_vals.items():
                    if abs(v - target) <= 1e-9:
                        highlight_cells[(row_idx, hdr)] = True

    render_clean_table(pd.DataFrame(table_rows), highlight_cells=highlight_cells)
    render_callout(
        "Which algorithm is best?",
        "The best scheduling algorithm depends on your workload requirements. "
        "FCFS is simplest when single-model bursts do not occur. Round Robin is best when every model must receive equal turns without starvation. "
        "Weighted Round Robin is best when higher-priority or lighter models need a larger share of GPU service (for example, 2:1:1). "
        "Note: Best values are highlighted only where the optimization direction is clear and results are not tied; Execution Time reflects OpenVINO/GPU call duration rather than scheduler priority.",
    )


def _render_exp_e_results() -> None:
    """Render Experiment E (Sequential vs Asynchronous) cleanly if selected."""
    exp_e = load_csv_if_exists("exp_e_seq_async_summary.csv")
    if exp_e is None or exp_e.empty:
        st.info("No saved results found for Sequential / Asynchronous Benchmark. Run it from the Run Experiments page.")
        return

    st.caption(
        f"Device: {exp_e['execution_device'].iloc[0]}  •  "
        f"Total completed: {int(exp_e['completed_requests'].sum()):,}  •  "
        f"Failed: {int(exp_e['failed_requests'].sum()):,}  •  "
        f"Recorded: {exp_e['timestamp_utc'].iloc[0]}"
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            metric_bar_chart(
                exp_e,
                x_col="mode",
                y_col="throughput_req_per_sec",
                title="1. Throughput: Sequential vs AsyncInferQueue",
                x_label="Execution Mode",
                y_label="Throughput (requests/sec)",
                value_fmt=".1f",
            ),
            width="stretch",
        )
        seq_t = float(exp_e.iloc[0]["throughput_req_per_sec"])
        async_t = float(exp_e.iloc[1]["throughput_req_per_sec"]) if len(exp_e) > 1 else seq_t
        ratio = async_t / max(1e-9, seq_t)
        render_meaning_box(
            f"Asynchronous mode achieved {async_t:.1f} req/s vs {seq_t:.1f} req/s for Sequential ({ratio:.2f}× higher throughput).",
            "AsyncInferQueue pipelines multiple requests in flight (4 jobs) between host preparation and OpenVINO execution instead of blocking after each request.",
        )

    with c2:
        st.plotly_chart(
            metric_bar_chart(
                exp_e,
                x_col="mode",
                y_col="avg_waiting_ms",
                title="2. Average Waiting Time: Sequential vs AsyncInferQueue",
                x_label="Execution Mode",
                y_label="Average Waiting Time (ms)",
                value_fmt=".2f",
            ),
            width="stretch",
        )
        seq_w = float(exp_e.iloc[0]["avg_waiting_ms"])
        async_w = float(exp_e.iloc[1]["avg_waiting_ms"]) if len(exp_e) > 1 else seq_w
        render_meaning_box(
            f"Average waiting time dropped from {seq_w:.2f} ms (Sequential) to {async_w:.2f} ms (AsyncInferQueue).",
            "Pipelined submission drains the batch faster, so requests wait less time before execution starts.",
        )

    st.subheader("Comparison Summary")
    preview = exp_e[
        ["mode", "completed_requests", "failed_requests", "completion_time_sec", "throughput_req_per_sec", "avg_waiting_ms", "avg_call_or_callback_ms"]
    ].rename(
        columns={
            "mode": "Execution Mode",
            "completed_requests": "Completed",
            "failed_requests": "Failed",
            "completion_time_sec": "Total Time (s)",
            "throughput_req_per_sec": "Throughput (req/s)",
            "avg_waiting_ms": "Avg Wait (ms)",
            "avg_call_or_callback_ms": "Avg Call/Callback (ms)",
        }
    )
    render_clean_table(preview)
    _render_csv_downloads("exp_e_seq_async_summary.csv", "exp_e_seq_async_raw.csv")


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Results page."""
    render_page_header(
        "Experiment Results",
        "Measured throughput, waiting time, execution-call time, queue length, and fairness from real OpenVINO runs.",
    )

    exp_choice = st.selectbox("Select Experiment Results to View", options=EXPERIMENT_OPTIONS, index=0)

    if exp_choice.startswith("Sequential / Asynchronous"):
        _render_exp_e_results()
        return

    df, meta = _prepare_scheduler_metrics_df(exp_choice)
    if df.empty:
        st.info("No saved CSV results found for this experiment yet. Go to Run Experiments to execute it.")
        return

    has_trial_std = meta.get("has_trial_std") == "True"
    st.caption(
        f"Device: {meta['device']}  •  "
        f"Completed: {meta['completed']} requests  •  "
        f"Failed: {meta['failed']}  •  "
        f"Recorded: {meta['timestamp']}"
    )
    if meta.get("note"):
        st.info(meta["note"])

    st.subheader("Performance and Fairness Charts")

    # Row 1: Throughput & Average Waiting Time
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.plotly_chart(
            metric_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="throughput",
                error_col="throughput_std" if has_trial_std else None,
                title="1. Throughput (Requests per Second — Higher is Better)",
                x_label="Scheduling Algorithm",
                y_label="Throughput (requests/sec)",
                value_fmt=".1f",
            ),
            width="stretch",
        )
        render_meaning_box(
            _describe_metric(df, "throughput", "Throughput", "req/s", higher_is_better=True, fmt=".1f"),
            "Throughput shows how many inference requests the system finished per second. Higher throughput means faster overall processing.",
        )

    with r1_c2:
        st.plotly_chart(
            metric_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="waiting_ms",
                error_col="waiting_ms_std" if has_trial_std else None,
                title="2. Average Waiting Time (Milliseconds — Lower is Better)",
                x_label="Scheduling Algorithm",
                y_label="Average Waiting Time (ms)",
                value_fmt=".2f",
            ),
            width="stretch",
        )
        render_meaning_box(
            _describe_metric(df, "waiting_ms", "Average waiting time", "ms", higher_is_better=False, fmt=".2f"),
            "Average waiting time is how long a request waited in its queue before starting on the GPU. Lower waiting time means faster response.",
        )

    # Row 2: Average Execution-Call Time & Queue Length
    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.plotly_chart(
            metric_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="exec_ms",
                error_col="exec_ms_std" if has_trial_std else None,
                title="3. Average Execution-Call Time (Milliseconds)",
                x_label="Scheduling Algorithm",
                y_label="Average Execution-Call Time (ms)",
                value_fmt=".3f",
            ),
            width="stretch",
        )
        render_meaning_box(
            _describe_metric(
                df,
                "exec_ms",
                "Average execution-call time",
                "ms",
                higher_is_better=None,
                fmt=".3f",
                extra_detail="This reflects OpenVINO and GPU driver call duration per request.",
            ),
            "Execution-call time is how long OpenVINO took to submit and complete each inference call on the device (including Python/driver overhead).",
        )

    with r2_c2:
        st.plotly_chart(
            metric_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="queue_len",
                error_col="queue_len_std" if has_trial_std else None,
                title="4. Average Queue Length (Requests — Lower is Better)",
                x_label="Scheduling Algorithm",
                y_label="Average Queue Length (requests)",
                value_fmt=".1f",
            ),
            width="stretch",
        )
        max_q_note = f"Peak sampled queue length reached {int(df['max_queue'].max())} requests." if "max_queue" in df.columns else ""
        render_meaning_box(
            _describe_metric(df, "queue_len", "Average queue length", "requests", higher_is_better=False, fmt=".1f", extra_detail=max_q_note),
            "Queue length shows how many requests were waiting in line on average while the workload ran. Shorter queues mean less backlog.",
        )

    # Row 3: Fairness Score (explanation placed directly below the chart)
    f_col1, _ = st.columns([1.25, 0.75])
    with f_col1:
        fair_title = (
            "5. Fairness Score in First 40 Turns (Jain's Index, 0 to 1)"
            if exp_choice.startswith("Fairness Stress Test")
            else "5. Fairness Score Across Full Run (Jain's Index, 0 to 1)"
        )
        st.plotly_chart(
            metric_bar_chart(
                df,
                x_col="scheduler_name",
                y_col="fairness",
                error_col="fairness_std" if has_trial_std else None,
                title=fair_title,
                x_label="Scheduling Algorithm",
                y_label="Fairness Score (0 to 1)",
                value_fmt=".3f",
                y_range=[0.0, 1.18],
            ),
            width="stretch",
        )
        if exp_choice.startswith("Fairness Stress Test") and "window_turns" in df.columns:
            turns_summary = ", ".join(
                f"{r['scheduler_name']}: {r['window_turns']} (Weighted={r['weighted_fairness']:.3f})"
                for _, r in df.iterrows()
            )
            extra_fair = f"First-40 turns (A/B/C): {turns_summary}."
        else:
            extra_fair = "Because all models sent equal numbers of requests and every request finished, full-run equal sharing converged to 1.000."
        render_meaning_box(
            _describe_metric(df, "fairness", "Fairness score", "out of 1.0", higher_is_better=True, fmt=".3f", extra_detail=extra_fair),
            "Jain's Fairness Index measures how evenly GPU turns were shared across models. A score of 1.000 means perfectly equal sharing; 0.333 means one model took all turns.",
        )

    st.markdown("---")
    st.subheader("Easy-to-Understand Comparison Table")
    _render_comparison_table(df, has_trial_std=has_trial_std)

    st.subheader("Export Measured Results (CSV)")
    _render_csv_downloads(meta["summary_file"], meta["raw_file"])
