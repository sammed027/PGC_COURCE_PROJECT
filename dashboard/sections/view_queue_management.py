"""Page 5: Queue Management — Interactive per-model FIFO queues and step-by-step dispatch."""

from typing import Dict
import numpy as np
import pandas as pd
import streamlit as st

from backend.config import MODEL_NAMES
from backend.inference.engine import OpenVINOInferenceEngine
from backend.models.synthetic_models import generate_model_input
from backend.queue.request_manager import RequestManager
from backend.scheduler.factory import create_scheduler
from dashboard.components.styling import (
    badge_html,
    render_clean_table,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


def _get_session_scheduler(active_name: str, weights: Dict[str, int]):
    """Keep a stateful scheduler instance for step-by-step queue dispatching."""
    sig = (active_name, tuple(sorted(weights.items())))
    if st.session_state.get("qm_sched_sig") != sig or "qm_sched_obj" not in st.session_state:
        st.session_state["qm_sched_obj"] = create_scheduler(active_name, weights=weights)
        st.session_state["qm_sched_sig"] = sig
    return st.session_state["qm_sched_obj"]


def render(engine: OpenVINOInferenceEngine) -> None:
    """Render the Queue Management page."""
    active_sched = str(st.session_state["active_scheduler"])
    weights = dict(st.session_state["wrr_weights"])
    qm: RequestManager = st.session_state["session_qm"]

    render_page_header(
        "Queue Management",
        "Enqueue requests per model and step through thread-safe queue dispatching on OpenVINO.",
        right_html=badge_html(f"Policy: {active_sched}", "purple", dot=True),
    )

    # Top accounting KPIs
    acc = qm.get_accounting_snapshot()
    q_lens = qm.get_queue_sizes()
    total_pending = sum(q_lens.values())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Pending in Queues", f"{total_pending}", f"A:{q_lens['Model A']}  B:{q_lens['Model B']}  C:{q_lens['Model C']}", icon="layers")
    with k2:
        render_kpi_card("Total Submitted", f"{acc['submitted']}", "Thread-safe FIFO queues", icon="activity")
    with k3:
        render_kpi_card("Completed", f"{acc['completed']}", "Zero silent drops", icon="check-circle-2", accent_color="#39C6A5")
    with k4:
        render_kpi_card(
            "Failed",
            f"{acc['failed']}",
            "Accounting valid" if acc["is_accounted"] else "Mismatch",
            icon="alert-triangle",
            accent_color="#39C6A5" if acc["failed"] == 0 else "#EF4444",
        )

    # Controls row
    st.markdown('<div class="section-kicker">Queue Controls</div>', unsafe_allow_html=True)
    c_add, c_disp = st.columns([1.2, 1.3])

    with c_add:
        with st.container(border=True):
            st.markdown("**Enqueue Requests**")
            e1, e2 = st.columns([1.3, 0.9])
            with e1:
                target_model = st.selectbox("Target Model", ["All Models (A, B, C)", *MODEL_NAMES])
            with e2:
                add_count = st.number_input("Count per Model", min_value=1, max_value=25, value=4, step=1)
            if st.button("Add to Queue", key="qm_add_btn", type="primary", width="stretch"):
                try:
                    rng = np.random.default_rng()
                    targets = list(MODEL_NAMES) if target_model.startswith("All") else [target_model]
                    added = 0
                    for m_name in targets:
                        for _ in range(int(add_count)):
                            tensor = generate_model_input(m_name, rng=rng)
                            qm.submit_request(model_name=m_name, input_data=tensor, scheduler_name=active_sched)
                            added += 1
                    st.success(f"Enqueued {added} request(s).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to enqueue requests: {exc}")

    with c_disp:
        with st.container(border=True):
            st.markdown(f"**Dispatch via {active_sched}**")
            st.caption(
                f"Active weights (A:B:C) = {weights['Model A']}:{weights['Model B']}:{weights['Model C']}"
                if active_sched == "Weighted Round Robin"
                else f"Using {active_sched} selection policy"
            )
            b1, b2, b3 = st.columns(3)
            scheduler = _get_session_scheduler(active_sched, weights)

            with b1:
                if st.button("Dispatch Next", key="qm_step_btn", type="primary", disabled=(total_pending == 0), width="stretch"):
                    req = scheduler.dispatch_next(qm)
                    if req is not None:
                        engine.infer_sequential(req, request_manager=qm)
                        st.session_state["session_dispatch_log"].append(req.to_record())
                        st.rerun()
            with b2:
                if st.button("Drain All", key="qm_drain_btn", disabled=(total_pending == 0), width="stretch"):
                    with st.spinner(f"Draining {total_pending} queued requests..."):
                        while qm.has_pending():
                            req = scheduler.dispatch_next(qm)
                            if req is None:
                                break
                            engine.infer_sequential(req, request_manager=qm)
                            st.session_state["session_dispatch_log"].append(req.to_record())
                    st.rerun()
            with b3:
                if st.button("Reset Queues", key="qm_reset_btn", width="stretch"):
                    st.session_state["session_qm"] = RequestManager()
                    st.session_state["session_dispatch_log"] = []
                    st.session_state.pop("qm_sched_obj", None)
                    st.rerun()

    # Live per-model queue cards
    st.markdown('<div class="section-kicker">Per-Model Queue Inspection</div>', unsafe_allow_html=True)
    if total_pending == 0:
        st.caption("All model queues are currently empty. Add requests above to inspect active queue utilization.")
    q_cols = st.columns(3)
    for col, m_name in zip(q_cols, MODEL_NAMES):
        pending = q_lens[m_name]
        sub_m = acc["per_model_submitted"][m_name]
        done_m = acc["per_model_completed"][m_name]
        fail_m = acc["per_model_failed"][m_name]
        util_pct = min(100, int(round((pending / max(1, total_pending)) * 100))) if total_pending > 0 else 0
        with col:
            st.markdown(
                f"""
                <div class="saas-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                        <span style="font-weight:650; color:#F1F3F8;">{m_name}</span>
                        {badge_html(f"{pending} Waiting" if pending > 0 else "Empty", "purple" if pending > 0 else "muted", dot=True)}
                    </div>
                    <div style="font-size:0.81rem; color:#929AAA; display:grid; grid-template-columns:1fr 1fr; gap:0.25rem 0.6rem;">
                        <span>Pending: <strong style="color:#F1F3F8;">{pending}</strong></span>
                        <span>Processed: <strong style="color:#39C6A5;">{done_m}</strong></span>
                        <span>Failed: <strong style="color:{'#F87171' if fail_m > 0 else '#F1F3F8'};">{fail_m}</strong></span>
                        <span>Utilization: <strong style="color:#F1F3F8;">{util_pct}%</strong></span>
                    </div>
                    <div class="q-progress-track">
                        <div class="q-progress-fill" style="width:{util_pct}%; background:#8B7CFF;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Dispatched history log
    st.markdown('<div class="section-kicker">Dispatched Request Log</div>', unsafe_allow_html=True)
    logs = st.session_state.get("session_dispatch_log", [])
    if logs:
        df_logs = pd.DataFrame(logs).iloc[::-1]
        clean_logs = pd.DataFrame(
            {
                "Dispatch #": df_logs["dispatch_order"],
                "Request ID": df_logs["request_id"],
                "Model": df_logs["model_name"],
                "Scheduler": df_logs["scheduler_name"],
                "Waiting Time": df_logs["waiting_time_ms"].map(lambda v: f"{float(v):.3f} ms" if pd.notna(v) else "—"),
                "Execution Time": df_logs["execution_call_time_ms"].map(lambda v: f"{float(v):.3f} ms" if pd.notna(v) else "—"),
                "Device": df_logs["execution_device"],
                "Status": df_logs["status"],
            }
        )
        render_clean_table(clean_logs, max_rows=25)
    else:
        render_empty_state(
            "No dispatched requests in this session",
            "Use 'Add to Queue' and 'Dispatch Next' or 'Drain All' above to watch scheduler queue selection in action.",
        )
