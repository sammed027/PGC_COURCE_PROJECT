"""Page 1: GPU Dashboard — Dynamic KPI cards, throughput chart, donut, queue overview, recent activity."""

import numpy as np
import pandas as pd
import streamlit as st

from backend.config import MODEL_NAMES
from backend.inference.engine import OpenVINOInferenceEngine
from backend.queue.request_manager import RequestManager
from dashboard.components.charts import request_donut_chart, throughput_line_chart
from dashboard.components.data_loader import load_validated_csv
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


REQUIRED_RAW_COLS = (
    "request_id",
    "model_name",
    "scheduler_name",
    "status",
    "waiting_time_ms",
    "execution_call_time_ms",
)


def _compute_throughput_series(req_df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Compute requests/sec over elapsed time buckets from completed_at_s timestamps."""
    if req_df is None or req_df.empty or not {"created_at_s", "completed_at_s"}.issubset(req_df.columns):
        return pd.DataFrame()

    valid = req_df.dropna(subset=["created_at_s", "completed_at_s"]).copy()
    if valid.empty:
        return pd.DataFrame()

    t0 = float(valid["created_at_s"].min())
    t_end = float(valid["completed_at_s"].max())
    span = max(1e-6, t_end - t0)
    rel_times = (valid["completed_at_s"].astype(float) - t0).clip(lower=0.0).to_numpy()

    n_bins = min(bins, max(4, len(valid) // 10))
    edges = np.linspace(0.0, span, n_bins + 1)
    counts, _ = np.histogram(rel_times, bins=edges)
    bin_width = span / n_bins
    return pd.DataFrame(
        [
            {
                "time_sec": round(float((edges[i] + edges[i + 1]) / 2.0), 3),
                "throughput_req_per_sec": round(float(c / max(1e-9, bin_width)), 2),
            }
            for i, c in enumerate(counts)
        ]
    )


def _load_dashboard_dataset(active_scheduler: str) -> tuple[pd.DataFrame, float | None, str, str]:
    """Return real request dataframe, elapsed seconds, source label, and optional diagnostic."""
    live_df = st.session_state.get("last_live_requests")
    live_m = st.session_state.get("last_live_metrics")
    if isinstance(live_df, pd.DataFrame) and not live_df.empty and isinstance(live_m, dict):
        return (
            live_df,
            float(live_m.get("elapsed_sec", 0.0)),
            f"Live Session ({live_m.get('scheduler_name', active_scheduler)})",
            "",
        )

    exp_b_raw = load_validated_csv("exp_b_raw", required_columns=REQUIRED_RAW_COLS)
    exp_b_sum = load_validated_csv("exp_b_summary")
    if exp_b_raw.ok and exp_b_raw.df is not None:
        sub = exp_b_raw.df[exp_b_raw.df["scheduler_name"] == active_scheduler]
        if sub.empty:
            sub = exp_b_raw.df[exp_b_raw.df["scheduler_name"] == exp_b_raw.df["scheduler_name"].iloc[0]]
        sched_used = str(sub["scheduler_name"].iloc[0])
        elapsed = None
        if exp_b_sum.ok and exp_b_sum.df is not None and "elapsed_sec" in exp_b_sum.df.columns:
            match = exp_b_sum.df[exp_b_sum.df["scheduler_name"] == sched_used]
            if not match.empty:
                elapsed = float(match["elapsed_sec"].iloc[0])
        return sub.copy(), elapsed, f"Saved Exp B ({sched_used})", ""

    exp_c_raw = load_validated_csv("exp_c_raw", required_columns=REQUIRED_RAW_COLS)
    if exp_c_raw.ok and exp_c_raw.df is not None:
        sub = exp_c_raw.df[exp_c_raw.df["scheduler_name"] == active_scheduler]
        if sub.empty:
            sub = exp_c_raw.df
        return sub.copy(), None, "Saved Exp C", ""

    diag = exp_b_raw.error or exp_c_raw.error
    return pd.DataFrame(), None, "No data", diag


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the GPU Dashboard overview."""
    active_scheduler = str(st.session_state["active_scheduler"])
    report = engine.get_device_report()
    actual_devs = list(report.actual_execution_devices.values())
    is_gpu_active = bool(actual_devs) and any("GPU" in d for d in actual_devs)

    qm: RequestManager = st.session_state["session_qm"]
    live_q_sizes = qm.get_queue_sizes()
    qm_acc = qm.get_accounting_snapshot()
    total_queued = sum(live_q_sizes.values())
    has_live_run = st.session_state.get("last_live_metrics") is not None
    bg_job = st.session_state.get("exp_job")

    if bg_job is not None and bg_job.is_running:
        live_badge = badge_html("Experiment Running", "purple", dot=True)
    elif total_queued > 0:
        live_badge = badge_html(f"Queued ({total_queued})", "purple", dot=True)
    elif has_live_run:
        live_badge = badge_html("Live", "green", dot=True)
    else:
        live_badge = badge_html("Idle", "muted", dot=True)

    active_dev_label = actual_devs[0] if actual_devs else report.selected_device
    dev_badge = badge_html(active_dev_label, "green" if is_gpu_active else "amber", dot=True)

    hdr_col, btn_col = st.columns([5.2, 1.0])
    with hdr_col:
        render_page_header(
            "GPU Dashboard",
            "Monitor multi-model inference and scheduling performance.",
            right_html=f"{live_badge}{dev_badge}",
        )
    with btn_col:
        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        if st.button("Refresh", key="dash_refresh", width="stretch"):
            st.rerun()

    req_df, elapsed_override, source_label, diag_msg = _load_dashboard_dataset(active_scheduler)

    if req_df.empty:
        r1 = st.columns(3)
        with r1[0]:
            render_kpi_card("Total Requests", "0", "No saved or live runs", icon="layers")
        with r1[1]:
            render_kpi_card("Completed Requests", "0", "Awaiting execution", icon="check-circle-2", accent_color="#39C6A5")
        with r1[2]:
            render_kpi_card("Failed Requests", "0", "Zero failures recorded", icon="alert-triangle", accent_color="#39C6A5")
        r2 = st.columns(3)
        with r2[0]:
            render_kpi_card("Throughput", "0.0 req/s", "No throughput data", icon="zap", accent_color="#39C6A5")
        with r2[1]:
            render_kpi_card("Average Waiting Time", "0.00 ms", "No latency data", icon="clock")
        with r2[2]:
            render_kpi_card("Average Execution Time", "0.000 ms", "No execution data", icon="gauge")
        render_empty_state(
            "No inference data available yet",
            diag_msg or "Execute a batch from Live Monitor or Scheduler Configuration to populate dashboard telemetry.",
        )
        return

    total_reqs = len(req_df)
    completed_reqs = int((req_df["status"] == "COMPLETED").sum())
    failed_reqs = int((req_df["status"] == "FAILED").sum())
    avg_wait_ms = float(req_df["waiting_time_ms"].dropna().mean()) if not req_df["waiting_time_ms"].dropna().empty else 0.0
    avg_exec_ms = float(req_df["execution_call_time_ms"].dropna().mean()) if not req_df["execution_call_time_ms"].dropna().empty else 0.0

    if elapsed_override and elapsed_override > 0:
        elapsed_sec = elapsed_override
    elif {"created_at_s", "completed_at_s"}.issubset(req_df.columns):
        elapsed_sec = max(1e-6, float(req_df["completed_at_s"].max() - req_df["created_at_s"].min()))
    else:
        elapsed_sec = 1.0
    throughput = completed_reqs / elapsed_sec

    # 6 Dynamic KPI Cards (2 clean 3-column rows)
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Total Requests", f"{total_reqs:,}", source_label, icon="layers")
    with k2:
        render_kpi_card("Completed Requests", f"{completed_reqs:,}", f"{(completed_reqs / max(1, total_reqs)) * 100:.1f}% completion rate", icon="check-circle-2", accent_color="#39C6A5")
    with k3:
        render_kpi_card(
            "Failed Requests",
            f"{failed_reqs:,}",
            "All submissions accounted" if failed_reqs == 0 else "Failures detected",
            icon="alert-triangle",
            accent_color="#39C6A5" if failed_reqs == 0 else "#EF4444",
        )

    k4, k5, k6 = st.columns(3)
    with k4:
        render_kpi_card("Throughput", f"{throughput:.1f} req/s", f"Window: {elapsed_sec:.2f} s", icon="zap", accent_color="#39C6A5")
    with k5:
        render_kpi_card("Average Waiting Time", f"{avg_wait_ms:.2f} ms", "Mean queue wait before start", icon="clock")
    with k6:
        render_kpi_card("Average Execution Time", f"{avg_exec_ms:.3f} ms", "Mean OpenVINO call duration", icon="gauge")

    # Left: Throughput Chart | Right: Request Distribution Donut
    col_left, col_right = st.columns([1.45, 1.0])
    with col_left:
        ts_df = _compute_throughput_series(req_df)
        if not ts_df.empty:
            st.plotly_chart(throughput_line_chart(ts_df, "Inference Throughput Chart"), width="stretch")
        else:
            render_empty_state("Throughput timeline unavailable", "Timestamp columns were not found in the active dataset.")

    with col_right:
        model_counts = {m: int((req_df["model_name"] == m).sum()) for m in MODEL_NAMES}
        st.plotly_chart(request_donut_chart(model_counts, "Request Distribution"), width="stretch")

    # Queue Overview: 3 horizontal model queue cards
    st.markdown('<div class="section-kicker">Queue Overview</div>', unsafe_allow_html=True)
    q_cols = st.columns(3)
    model_accent = {"Model A": "#8B7CFF", "Model B": "#39C6A5", "Model C": "#60A5FA"}
    use_qm_counts = total_queued > 0 or int(qm_acc["submitted"]) > 0

    for col, m_name in zip(q_cols, MODEL_NAMES):
        q_size = int(live_q_sizes.get(m_name, 0))
        if use_qm_counts:
            m_completed = int(qm_acc["per_model_completed"].get(m_name, 0))
            m_failed = int(qm_acc["per_model_failed"].get(m_name, 0))
            m_sub = int(qm_acc["per_model_submitted"].get(m_name, 0))
            util_pct = min(100, int(round((q_size / max(1, m_sub)) * 100))) if q_size > 0 else 0
            m_status = "Queued" if q_size > 0 else "Idle"
            m_variant = "purple" if q_size > 0 else "green"
        else:
            m_sub_df = req_df[req_df["model_name"] == m_name]
            m_completed = int((m_sub_df["status"] == "COMPLETED").sum())
            m_failed = int((m_sub_df["status"] == "FAILED").sum())
            util_pct = min(100, int(round((len(m_sub_df) / max(1, total_reqs)) * 100)))
            m_status = "Ready"
            m_variant = "green"

        bar_color = model_accent.get(m_name, "#8B7CFF")
        util_label = "Queue Utilization" if use_qm_counts else "Workload Share"
        with col:
            st.markdown(
                f"""
                <div class="saas-card">
                    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.5rem;">
                        <span style="font-weight:650; font-size:0.95rem; color:#F1F3F8;">{m_name}</span>
                        {badge_html(m_status, m_variant, dot=True)}
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.25rem 0.6rem; font-size:0.8rem; color:#929AAA;">
                        <span>Pending: <strong style="color:#F1F3F8;">{q_size}</strong></span>
                        <span>Processed: <strong style="color:#39C6A5;">{m_completed}</strong></span>
                        <span>Failed: <strong style="color:{'#F87171' if m_failed > 0 else '#F1F3F8'};">{m_failed}</strong></span>
                        <span>{util_label}: <strong style="color:#F1F3F8;">{util_pct}%</strong></span>
                    </div>
                    <div class="q-progress-track">
                        <div class="q-progress-fill" style="width:{util_pct}%; background:{bar_color};"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Bottom: Recent Activity Table
    st.markdown('<div class="section-kicker">Recent Activity</div>', unsafe_allow_html=True)
    recent_source = req_df.tail(12).iloc[::-1]
    recent_table = pd.DataFrame(
        {
            "Request ID": recent_source["request_id"],
            "Model": recent_source["model_name"],
            "Scheduler": recent_source["scheduler_name"],
            "Waiting Time": recent_source["waiting_time_ms"].map(lambda v: f"{float(v):.3f} ms" if pd.notna(v) else "—"),
            "Execution Time": recent_source["execution_call_time_ms"].map(lambda v: f"{float(v):.3f} ms" if pd.notna(v) else "—"),
            "Status": recent_source["status"],
        }
    )
    render_clean_table(recent_table, max_rows=12)
