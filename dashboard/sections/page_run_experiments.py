"""Run Experiments Page: simple execution controls, confirmations, status, and summaries."""

from datetime import datetime
from typing import Any, Callable, Dict, Optional, Tuple
import pandas as pd
import streamlit as st

from backend.config import DEFAULT_WRR_WEIGHTS
from backend.experiments.runner import ExperimentRunner
from backend.inference.engine import OpenVINOInferenceEngine
from dashboard.components.sidebar import get_cached_engine, load_csv_if_exists
from dashboard.components.styling import (
    render_callout,
    render_clean_table,
    render_page_header,
    render_status_badge,
)


def _format_summary_preview(exp_key: str, df: pd.DataFrame) -> pd.DataFrame:
    """Select clean, readable summary columns for inline display after or before runs."""
    if df is None or df.empty:
        return pd.DataFrame()

    if exp_key == "exp_a":
        cols = [
            "scheduler_name",
            "completed_requests",
            "failed_requests",
            "window_model_a_dispatches",
            "window_model_b_dispatches",
            "window_model_c_dispatches",
            "jains_fairness_index",
            "weighted_fairness_index",
        ]
        rename = {
            "scheduler_name": "Scheduler",
            "completed_requests": "Completed",
            "failed_requests": "Failed",
            "window_model_a_dispatches": "A (1st 40)",
            "window_model_b_dispatches": "B (1st 40)",
            "window_model_c_dispatches": "C (1st 40)",
            "jains_fairness_index": "Equal Fairness",
            "weighted_fairness_index": "Weighted Fairness",
        }
    elif exp_key in ("exp_b", "exp_c"):
        cols = [
            "scheduler_name",
            "completed_requests",
            "failed_requests",
            "throughput_req_per_sec",
            "avg_waiting_time_ms",
            "avg_execution_call_time_ms",
            "jains_fairness_index",
        ]
        rename = {
            "scheduler_name": "Scheduler",
            "completed_requests": "Completed",
            "failed_requests": "Failed",
            "throughput_req_per_sec": "Throughput (req/s)",
            "avg_waiting_time_ms": "Avg Wait (ms)",
            "avg_execution_call_time_ms": "Avg Exec (ms)",
            "jains_fairness_index": "Fairness",
        }
    elif exp_key == "exp_d":
        cols = [
            "scheduler_name",
            "num_trials",
            "total_completed",
            "total_failed",
            "throughput_mean",
            "waiting_ms_mean",
            "jains_fairness_mean",
        ]
        rename = {
            "scheduler_name": "Scheduler",
            "num_trials": "Trials",
            "total_completed": "Completed",
            "total_failed": "Failed",
            "throughput_mean": "Mean Throughput (req/s)",
            "waiting_ms_mean": "Mean Wait (ms)",
            "jains_fairness_mean": "Mean Fairness",
        }
    else:
        cols = [
            "mode",
            "completed_requests",
            "failed_requests",
            "completion_time_sec",
            "throughput_req_per_sec",
            "avg_waiting_ms",
        ]
        rename = {
            "mode": "Execution Mode",
            "completed_requests": "Completed",
            "failed_requests": "Failed",
            "completion_time_sec": "Total Time (s)",
            "throughput_req_per_sec": "Throughput (req/s)",
            "avg_waiting_ms": "Avg Wait (ms)",
        }

    available = [c for c in cols if c in df.columns]
    return df[available].rename(columns=rename)


def _execute_experiment(
    exp_key: str,
    runner: ExperimentRunner,
    weights: Dict[str, int],
) -> Tuple[pd.DataFrame, int]:
    """Run the selected experiment and return its summary dataframe and completed count."""
    if exp_key == "exp_a":
        sum_df, _, _ = runner.run_fairness_stress_test(weights=weights)
        completed = int(sum_df["completed_requests"].sum())
        return sum_df, completed
    if exp_key == "exp_b":
        sum_df, _ = runner.run_realistic_arrivals(weights=weights)
        completed = int(sum_df["completed_requests"].sum())
        return sum_df, completed
    if exp_key == "exp_c":
        sum_df, _ = runner.run_sustained_load(weights=weights)
        completed = int(sum_df["completed_requests"].sum())
        return sum_df, completed
    if exp_key == "exp_d":
        sum_df, _ = runner.run_high_contention_trials(weights=weights)
        completed = int(sum_df["total_completed"].sum())
        return sum_df, completed
    sum_df, _ = runner.run_seq_async_benchmark()
    completed = int(sum_df["completed_requests"].sum())
    return sum_df, completed


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Run Experiments page."""
    render_page_header(
        "Run Experiments",
        "Run benchmark tests on OpenVINO and save real performance and fairness results.",
    )

    weights = dict(st.session_state.get("wrr_weights", DEFAULT_WRR_WEIGHTS))
    report = engine.get_device_report()

    # Clean configuration bar
    cfg1, cfg2 = st.columns([1.1, 1.9])
    with cfg1:
        device_choice = st.selectbox(
            "Execution Device",
            options=["AUTO", "GPU", "CPU"],
            index=["AUTO", "GPU", "CPU"].index(st.session_state["preferred_device"]),
        )
        if device_choice != st.session_state["preferred_device"]:
            st.session_state["preferred_device"] = device_choice
            get_cached_engine(device_choice)
            st.rerun()

    with cfg2:
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        render_callout(
            "Current settings:",
            f"Running on {report.selected_device} ({engine.get_primary_execution_device_label()}). "
            f"WRR weights (A:B:C) = {weights['Model A']}:{weights['Model B']}:{weights['Model C']} "
            "(editable on the Scheduler page). Experiments only start when you click a Run button.",
        )

    runner = ExperimentRunner(engine=engine)
    run_records: Dict[str, Dict[str, Any]] = st.session_state["exp_run_records"]

    experiments = [
        {
            "key": "exp_a",
            "title": "1. Fairness Stress Test",
            "tests": "Tests whether an early burst from Model A starves Models B and C during the first 40 scheduling decisions.",
            "requests": "120 requests per scheduler (360 total inferences)",
            "csv": "exp_a_fairness_stress_summary.csv",
            "btn_label": "Run Fairness Stress Test",
            "needs_confirm": False,
            "confirm_msg": "",
        },
        {
            "key": "exp_b",
            "title": "2. Realistic Request Arrivals",
            "tests": "Tests how the three schedulers handle requests arriving gradually in small bursts over 2 seconds.",
            "requests": "240 requests per scheduler (720 total inferences, ~6–8 seconds)",
            "csv": "exp_b_realistic_arrivals_summary.csv",
            "btn_label": "Run Realistic Request Arrivals",
            "needs_confirm": True,
            "confirm_msg": "This test paces arrivals over 2 seconds per scheduler (~6–8 seconds total). Start Realistic Request Arrivals?",
        },
        {
            "key": "exp_c",
            "title": "3. Sustained Load",
            "tests": "Tests throughput, average waiting time, and queue depth under a continuous 450-request backlog.",
            "requests": "450 requests per scheduler (1,350 total inferences)",
            "csv": "exp_c_sustained_load_summary.csv",
            "btn_label": "Run Sustained Load",
            "needs_confirm": True,
            "confirm_msg": "This test executes 1,350 inferences across all three schedulers. Start Sustained Load?",
        },
        {
            "key": "exp_d",
            "title": "4. Repeated High-Contention Test",
            "tests": "Repeats a heavy 1,500-request workload across 5 trials per scheduler to measure average results and standard deviation.",
            "requests": "1,500 requests × 5 trials × 3 schedulers (22,500 total inferences — long run)",
            "csv": "exp_d_high_contention_summary.csv",
            "btn_label": "Run Repeated High-Contention Test",
            "needs_confirm": True,
            "confirm_msg": "Long experiment warning: this runs 22,500 GPU/CPU inferences across 15 runs and may take 15–30 seconds. Confirm start?",
        },
        {
            "key": "exp_e",
            "title": "5. Sequential / Asynchronous Benchmark",
            "tests": "Compares one-by-one sequential inference (InferRequest.infer) against pipelined AsyncInferQueue (4 jobs).",
            "requests": "600 requests per mode (1,200 total inferences)",
            "csv": "exp_e_seq_async_summary.csv",
            "btn_label": "Run Sequential / Async Benchmark",
            "needs_confirm": True,
            "confirm_msg": "This benchmark executes 1,200 inferences across Sequential and AsyncInferQueue modes. Start benchmark?",
        },
    ]

    for exp in experiments:
        ekey = exp["key"]
        rec = run_records.get(ekey)
        saved_df = load_csv_if_exists(exp["csv"])

        if rec is not None:
            status_text = rec["status"]
            is_neutral = rec["status"] == "Failed"
        elif st.session_state.get("exp_confirm_pending") == ekey:
            status_text = "Awaiting confirmation"
            is_neutral = False
        elif saved_df is not None and not saved_df.empty:
            status_text = "Saved results available"
            is_neutral = True
        else:
            status_text = "Not run yet"
            is_neutral = True

        with st.container(border=True):
            top_l, top_r = st.columns([3.2, 1.1])
            with top_l:
                st.subheader(exp["title"])
            with top_r:
                st.markdown("<div style='text-align:right; padding-top:0.4rem;'>", unsafe_allow_html=True)
                render_status_badge(f"Status: {status_text}", neutral=is_neutral)
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(f"**What it tests:** {exp['tests']}")
            st.markdown(f"**Number of requests:** {exp['requests']}")

            btn_col, msg_col = st.columns([1.2, 2.3])
            with btn_col:
                clicked = st.button(exp["btn_label"], key=f"btn_{ekey}", type="primary", width="stretch")
            with msg_col:
                if rec and rec["status"] == "Completed":
                    st.success(rec["message"])
                elif rec and rec["status"] == "Failed":
                    st.error(rec["message"])

            if clicked:
                if exp["needs_confirm"]:
                    st.session_state["exp_confirm_pending"] = ekey
                    st.rerun()
                else:
                    st.session_state["exp_confirm_pending"] = None
                    try:
                        with st.spinner(f"Running {exp['title']} on {report.selected_device}..."):
                            sum_df, completed_cnt = _execute_experiment(ekey, runner, weights)
                        st.session_state["session_completed_requests"] += completed_cnt
                        now_str = datetime.now().strftime("%H:%M:%S")
                        st.session_state["exp_run_records"][ekey] = {
                            "status": "Completed",
                            "message": f"Completed {completed_cnt:,} requests at {now_str} on {report.selected_device}. Saved to results/{exp['csv']}.",
                            "summary_df": sum_df,
                        }
                        st.rerun()
                    except Exception as exc:
                        st.session_state["exp_run_records"][ekey] = {
                            "status": "Failed",
                            "message": f"Experiment failed: {exc}",
                            "summary_df": None,
                        }
                        st.rerun()

            if st.session_state.get("exp_confirm_pending") == ekey:
                st.warning(exp["confirm_msg"])
                c_yes, c_no, _ = st.columns([1.0, 0.8, 2.2])
                with c_yes:
                    if st.button("Confirm & Start", key=f"confirm_{ekey}", type="primary", width="stretch"):
                        st.session_state["exp_confirm_pending"] = None
                        try:
                            with st.spinner(f"Running {exp['title']} on {report.selected_device}... Please wait."):
                                sum_df, completed_cnt = _execute_experiment(ekey, runner, weights)
                            st.session_state["session_completed_requests"] += completed_cnt
                            now_str = datetime.now().strftime("%H:%M:%S")
                            st.session_state["exp_run_records"][ekey] = {
                                "status": "Completed",
                                "message": f"Completed {completed_cnt:,} requests at {now_str} on {report.selected_device}. Saved to results/{exp['csv']}.",
                                "summary_df": sum_df,
                            }
                            st.rerun()
                        except Exception as exc:
                            st.session_state["exp_run_records"][ekey] = {
                                "status": "Failed",
                                "message": f"Experiment failed: {exc}",
                                "summary_df": None,
                            }
                            st.rerun()
                with c_no:
                    if st.button("Cancel", key=f"cancel_{ekey}", width="stretch"):
                        st.session_state["exp_confirm_pending"] = None
                        st.rerun()

            display_df = (
                rec["summary_df"]
                if (rec is not None and rec.get("summary_df") is not None)
                else saved_df
            )
            if display_df is not None and not display_df.empty:
                source_tag = "Latest run in this session" if (rec and rec.get("summary_df") is not None) else "Saved results summary"
                st.caption(f"**Result Summary** ({source_tag}):")
                render_clean_table(_format_summary_preview(ekey, display_df))
            else:
                st.caption("No result summary available yet. Click the Run button above to execute this test.")
