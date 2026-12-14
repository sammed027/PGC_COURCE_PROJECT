"""Interactive dark-first Plotly visualizations aligned with the SaaS color system."""

from typing import Optional, Sequence
import pandas as pd
import plotly.graph_objects as go


PALETTE = {
    "purple": "#8B7CFF",
    "teal": "#39C6A5",
    "slate": "#64748B",
    "blue": "#60A5FA",
    "amber": "#F59E0B",
    "text": "#F1F3F8",
    "muted": "#929AAA",
    "card": "#151922",
    "grid": "#272D39",
}

SCHEDULER_COLORS = {
    "FCFS": "#64748B",
    "Round Robin": "#39C6A5",
    "Weighted Round Robin": "#8B7CFF",
}

MODEL_COLORS = {
    "Model A": "#8B7CFF",
    "Model B": "#39C6A5",
    "Model C": "#60A5FA",
}


def _apply_saas_layout(fig: go.Figure, title: str, height: int = 330) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=PALETTE["text"], family="Inter, sans-serif"),
            x=0.0,
            xanchor="left",
            y=0.96,
        ),
        template="plotly_dark",
        paper_bgcolor=PALETTE["card"],
        plot_bgcolor=PALETTE["card"],
        font=dict(color=PALETTE["text"], size=12, family="Inter, sans-serif"),
        height=height,
        margin=dict(l=48, r=20, t=50, b=46),
        hoverlabel=dict(
            bgcolor="#1B202B",
            bordercolor="#272D39",
            font=dict(color="#F1F3F8", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=PALETTE["muted"]),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(39, 45, 57, 0.55)",
        linecolor=PALETTE["grid"],
        zerolinecolor=PALETTE["grid"],
        tickfont=dict(size=11, color=PALETTE["muted"]),
        title_font=dict(size=11.5, color=PALETTE["muted"]),
    )
    fig.update_yaxes(
        gridcolor="rgba(39, 45, 57, 0.55)",
        linecolor=PALETTE["grid"],
        zerolinecolor=PALETTE["grid"],
        tickfont=dict(size=11, color=PALETTE["muted"]),
        title_font=dict(size=11.5, color=PALETTE["muted"]),
    )
    return fig


def throughput_line_chart(df: pd.DataFrame, title: str = "Inference Throughput Over Time") -> go.Figure:
    """Clean line chart of throughput (req/s) across elapsed time buckets."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=df["time_sec"],
                y=df["throughput_req_per_sec"],
                mode="lines+markers",
                line=dict(color=PALETTE["purple"], width=2.4, shape="spline", smoothing=0.5),
                marker=dict(size=6, color=PALETTE["purple"], line=dict(width=1.5, color="#151922")),
                fill="tozeroy",
                fillcolor="rgba(139, 124, 255, 0.12)",
                hovertemplate="Time: %{x:.2f} s<br>Throughput: %{y:.1f} req/s<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        xaxis_title="Elapsed Time (s)",
        yaxis_title="Throughput (req/s)",
        showlegend=False,
    )
    return _apply_saas_layout(fig, title, height=320)


def request_donut_chart(
    model_counts: dict[str, int],
    title: str = "Request Distribution",
) -> go.Figure:
    """Clean donut chart of Model A, Model B, and Model C request counts."""
    labels = list(model_counts.keys())
    values = list(model_counts.values())
    colors = [MODEL_COLORS.get(m, PALETTE["slate"]) for m in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.64,
                domain=dict(x=[0.05, 0.95], y=[0.08, 0.95]),
                marker=dict(colors=colors, line=dict(color=PALETTE["card"], width=2)),
                textinfo="percent",
                insidetextorientation="horizontal",
                textfont=dict(size=12, color=PALETTE["text"]),
                hovertemplate="%{label}<br>Requests: %{value} (%{percent})<extra></extra>",
                sort=False,
            )
        ]
    )
    total = sum(values)
    fig.update_layout(
        annotations=[
            dict(
                text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#929AAA'>Requests</span>",
                x=0.5,
                y=0.515,
                font=dict(size=16, color=PALETTE["text"]),
                showarrow=False,
            )
        ],
        showlegend=True,
    )
    fig = _apply_saas_layout(fig, title, height=320)
    fig.update_layout(
        margin=dict(l=16, r=16, t=48, b=56),
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center", font=dict(size=11, color=PALETTE["muted"])),
    )
    return fig


def queue_depth_chart(dispatches_df: pd.DataFrame, title: str = "Queue Size Across Dispatch Decisions") -> go.Figure:
    """Line chart of per-model queue lengths recorded at each scheduler dispatch."""
    fig = go.Figure()
    for m, col in [("Model A", "q_Model_A"), ("Model B", "q_Model_B"), ("Model C", "q_Model_C")]:
        if col in dispatches_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=dispatches_df["dispatch_order"],
                    y=dispatches_df[col],
                    name=m,
                    mode="lines",
                    line=dict(color=MODEL_COLORS[m], width=2.1),
                    hovertemplate=f"{m}<br>Dispatch #%{{x}}<br>Queued: %{{y}}<extra></extra>",
                )
            )
    fig.update_layout(xaxis_title="Dispatch Decision #", yaxis_title="Queued Requests")
    return _apply_saas_layout(fig, title, height=310)


def scheduler_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    y_label: str,
    x_label: str = "Scheduler",
    error_col: Optional[str] = None,
    value_fmt: str = ".2f",
    y_range: Optional[Sequence[float]] = None,
    height: int = 330,
) -> go.Figure:
    """Single-metric bar chart with clean value tags and optional SD error bars."""
    x_vals = [str(v) for v in df[x_col].tolist()]
    y_vals = [float(v) for v in df[y_col].tolist()]

    err_vals: Optional[list[float]] = None
    if error_col and error_col in df.columns:
        candidate = [float(v) if pd.notna(v) else 0.0 for v in df[error_col].tolist()]
        if any(v > 0.0 for v in candidate):
            err_vals = candidate

    colors = [
        SCHEDULER_COLORS.get(name, [PALETTE["slate"], PALETTE["teal"], PALETTE["purple"]][idx % 3])
        for idx, name in enumerate(x_vals)
    ]
    labels = [format(val, value_fmt) for val in y_vals]
    use_bar_text = err_vals is None

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_vals,
                y=y_vals,
                marker=dict(color=colors, line=dict(width=0)),
                text=labels if use_bar_text else None,
                textposition="outside" if use_bar_text else "none",
                textfont=dict(size=11.5, color=PALETTE["text"]),
                cliponaxis=False,
                width=0.46,
                error_y=(
                    dict(type="data", array=err_vals, visible=True, color=PALETTE["text"], thickness=1.4, width=5)
                    if err_vals is not None
                    else None
                ),
                hovertemplate="%{x}<br>" + y_label + ": %{y:" + value_fmt + "}<extra></extra>",
            )
        ]
    )

    annotations = []
    if err_vals is not None:
        for xv, yv, ev, lbl in zip(x_vals, y_vals, err_vals, labels):
            annotations.append(
                dict(
                    x=xv,
                    y=yv + ev,
                    text=lbl,
                    showarrow=False,
                    yshift=11,
                    font=dict(size=11.5, color=PALETTE["text"]),
                )
            )

    if y_range is not None:
        computed_range = list(y_range)
    else:
        max_top = max((y + (err_vals[i] if err_vals else 0.0) for i, y in enumerate(y_vals)), default=1.0)
        computed_range = [0.0, max(1.0, max_top * 1.26)]

    fig.update_layout(
        xaxis_title=x_label,
        yaxis_title=y_label,
        showlegend=False,
        annotations=annotations,
    )
    fig = _apply_saas_layout(fig, title, height=height)
    fig.update_yaxes(range=computed_range)
    return fig


def fairness_comparison_chart(df: pd.DataFrame, title: str = "Equal vs. Weighted Fairness Index") -> go.Figure:
    """Grouped bar chart comparing Jain's Equal Fairness and Weighted Fairness across schedulers."""
    fig = go.Figure()
    scheds = df["scheduler_name"].tolist()
    eq_vals = [float(v) for v in df["jains_fairness_index"].tolist()]
    wt_vals = [float(v) for v in df["weighted_fairness_index"].tolist()]

    fig.add_trace(
        go.Bar(
            name="Equal Fairness Index",
            x=scheds,
            y=eq_vals,
            marker_color=PALETTE["teal"],
            text=[f"{v:.3f}" for v in eq_vals],
            textposition="outside",
            textfont=dict(size=11, color=PALETTE["text"]),
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Weighted Fairness Index",
            x=scheds,
            y=wt_vals,
            marker_color=PALETTE["purple"],
            text=[f"{v:.3f}" for v in wt_vals],
            textposition="outside",
            textfont=dict(size=11, color=PALETTE["text"]),
            cliponaxis=False,
        )
    )
    fig.update_layout(barmode="group", xaxis_title="Scheduler", yaxis_title="Fairness Index (0 to 1)")
    fig = _apply_saas_layout(fig, title, height=350)
    fig.update_yaxes(range=[0.0, 1.18])
    return fig


def model_dispatch_grouped_chart(df: pd.DataFrame, title: str = "Model-Wise Request Distribution") -> go.Figure:
    """Grouped bar chart of per-model dispatched counts across schedulers."""
    fig = go.Figure()
    for model_name in ("Model A", "Model B", "Model C"):
        sub = df[df["model_name"] == model_name]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=sub["scheduler_name"].tolist(),
                y=sub["dispatches"].tolist(),
                marker_color=MODEL_COLORS[model_name],
                text=sub["dispatches"].tolist(),
                textposition="outside",
                textfont=dict(size=11, color=PALETTE["text"]),
                cliponaxis=False,
            )
        )
    fig.update_layout(barmode="group", xaxis_title="Scheduler", yaxis_title="Dispatched Requests")
    fig = _apply_saas_layout(fig, title, height=350)
    max_y = max(df["dispatches"].tolist(), default=1)
    fig.update_yaxes(range=[0, max(1, max_y * 1.24)])
    return fig


def dispatch_timeline_chart(dispatches_df: pd.DataFrame, title: str = "Turn-by-Turn Scheduling Decisions (First 40)") -> go.Figure:
    """Discrete timeline of the first 40 scheduling decisions per scheduler."""
    fig = go.Figure()
    for model_name in ("Model A", "Model B", "Model C"):
        sub = dispatches_df[dispatches_df["model_name"] == model_name]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                name=model_name,
                x=sub["decision_index"],
                y=sub["scheduler_name"],
                mode="markers",
                marker=dict(size=10, symbol="square", color=MODEL_COLORS[model_name]),
                customdata=sub[["request_id", "arrival_seq"]].values,
                hovertemplate=f"{model_name}<br>Turn: %{{x}}<br>Request: %{{customdata[0]}} (Arrival #%{{customdata[1]}})<extra></extra>",
            )
        )
    fig.update_layout(xaxis_title="Scheduling Decision Index", yaxis_title="")
    return _apply_saas_layout(fig, title, height=300)
