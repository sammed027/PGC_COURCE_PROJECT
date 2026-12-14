"""Generate crisp architecture, scheduler, and experiment workflow diagrams in docs/architecture/."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from backend.config import ARCH_DOCS_DIR


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#111827",
    edgecolor: str = "#38BDF8",
    title_color: str = "#F8FAFC",
    sub_color: str = "#94A3B8",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.005,rounding_size=0.015",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=7.6,
            color=sub_color,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=title_color,
        )


def _draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#38BDF8") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.0, mutation_scale=14),
    )


def _new_canvas(figsize=(13, 4.5), title: str = ""):
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0B0F17")
    ax.set_facecolor("#0B0F17")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", color="#F8FAFC", y=0.96)
    return fig, ax


def create_system_architecture(out_path: Path) -> None:
    fig, ax = _new_canvas(
        figsize=(15.2, 4.4),
        title="System Architecture: Multi-Model GPU Inference with Fair Scheduling",
    )
    stages = [
        ("Model Requests", "Model A (in=4)\nModel B (in=8)\nModel C (in=16)", "#38BDF8"),
        ("Request Queues", "Thread-Safe FIFO\nPer-Model Queues\nZero Drops", "#818CF8"),
        ("Scheduler", "FCFS\nRound Robin (RR)\nWeighted RR (2:1:1)", "#F59E0B"),
        ("OpenVINO Engine", "ov.Core + Compiled\nSequential & Async\nExecution", "#10B981"),
        ("GPU / CPU", "Intel Iris Xe GPU\n(GPU.0 Primary)\nCPU Fallback", "#34D399"),
        ("Metrics", "Throughput & Wait\nQueue Depth\nJain's Fairness", "#A78BFA"),
        ("Dashboard", "Streamlit + Plotly\n5 Simple Pages\nCSV & Reports", "#38BDF8"),
    ]
    w = 0.108
    gap = 0.031
    start_x = 0.028
    y = 0.22
    h = 0.56
    for idx, (t, sub, color) in enumerate(stages):
        x = start_x + idx * (w + gap)
        _draw_box(ax, x, y, w, h, t, sub, edgecolor=color)
        if idx < len(stages) - 1:
            _draw_arrow(ax, x + w + 0.008, y + h / 2, x + w + gap - 0.008, y + h / 2, color=color)

    ax.text(
        0.5,
        0.07,
        "Hardware: HP Pavilion x360 | Intel Core i7-1355U | 16 GB RAM | Intel Iris Xe Graphics (GPU.0) | OpenVINO 2026.x",
        ha="center",
        va="center",
        fontsize=9,
        color="#94A3B8",
    )
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#0B0F17")
    plt.close(fig)


def create_fcfs_diagram(out_path: Path) -> None:
    fig, ax = _new_canvas(figsize=(11, 4.4), title="First Come First Served (FCFS) Scheduling Flow")
    _draw_box(ax, 0.04, 0.65, 0.24, 0.18, "Model A Queue", "Head: seq=1 (earliest)", edgecolor="#38BDF8")
    _draw_box(ax, 0.04, 0.39, 0.24, 0.18, "Model B Queue", "Head: seq=41", edgecolor="#818CF8")
    _draw_box(ax, 0.04, 0.13, 0.24, 0.18, "Model C Queue", "Head: seq=81", edgecolor="#10B981")

    _draw_box(
        ax,
        0.38,
        0.34,
        0.26,
        0.30,
        "FCFS Comparator",
        "Select head with minimum\n(created_at, arrival_seq)\nPreserves global FIFO",
        edgecolor="#F59E0B",
    )
    _draw_box(
        ax,
        0.73,
        0.34,
        0.23,
        0.30,
        "OpenVINO GPU",
        "Executes earliest burst\nCan starve B & C initially\n(J = 0.3333 in 1st 40)",
        edgecolor="#10B981",
    )

    for y_src in (0.74, 0.48, 0.22):
        _draw_arrow(ax, 0.285, y_src, 0.375, 0.49, color="#F59E0B")
    _draw_arrow(ax, 0.645, 0.49, 0.725, 0.49, color="#10B981")

    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#0B0F17")
    plt.close(fig)


def create_rr_diagram(out_path: Path) -> None:
    fig, ax = _new_canvas(figsize=(11, 4.4), title="Round Robin (RR) Fair Rotation Scheduling Flow")
    _draw_box(ax, 0.04, 0.65, 0.24, 0.18, "Model A Queue", "Turn 1 -> 4 -> 7 ...", edgecolor="#38BDF8")
    _draw_box(ax, 0.04, 0.39, 0.24, 0.18, "Model B Queue", "Turn 2 -> 5 -> 8 ...", edgecolor="#818CF8")
    _draw_box(ax, 0.04, 0.13, 0.24, 0.18, "Model C Queue", "Turn 3 -> 6 -> 9 ...", edgecolor="#10B981")

    _draw_box(
        ax,
        0.38,
        0.34,
        0.26,
        0.30,
        "Round Robin Pointer",
        "Cycles A -> B -> C\nSkips empty queues\nZero starvation",
        edgecolor="#38BDF8",
    )
    _draw_box(
        ax,
        0.73,
        0.34,
        0.23,
        0.30,
        "OpenVINO GPU",
        "14 / 13 / 13 in 1st 40\nEqual Jain's Index\nJ = 0.9988",
        edgecolor="#10B981",
    )

    for y_src in (0.74, 0.48, 0.22):
        _draw_arrow(ax, 0.285, y_src, 0.375, 0.49, color="#38BDF8")
    _draw_arrow(ax, 0.645, 0.49, 0.725, 0.49, color="#10B981")

    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#0B0F17")
    plt.close(fig)


def create_wrr_diagram(out_path: Path) -> None:
    fig, ax = _new_canvas(figsize=(11, 4.4), title="Weighted Round Robin (WRR) Priority Scheduling Flow")
    _draw_box(ax, 0.04, 0.65, 0.24, 0.18, "Model A Queue", "Weight = 2 (2 dispatches/cycle)", edgecolor="#38BDF8")
    _draw_box(ax, 0.04, 0.39, 0.24, 0.18, "Model B Queue", "Weight = 1 (1 dispatch/cycle)", edgecolor="#818CF8")
    _draw_box(ax, 0.04, 0.13, 0.24, 0.18, "Model C Queue", "Weight = 1 (1 dispatch/cycle)", edgecolor="#10B981")

    _draw_box(
        ax,
        0.38,
        0.34,
        0.26,
        0.30,
        "WRR Quota Tracker",
        "Cycle: A, A, B, C\nConfigurable weights\nSkips empty queues",
        edgecolor="#10B981",
    )
    _draw_box(
        ax,
        0.73,
        0.34,
        0.23,
        0.30,
        "OpenVINO GPU",
        "20 / 10 / 10 in 1st 40\nWeighted Fairness\nJ_w = 1.0000",
        edgecolor="#10B981",
    )

    for y_src in (0.74, 0.48, 0.22):
        _draw_arrow(ax, 0.285, y_src, 0.375, 0.49, color="#10B981")
    _draw_arrow(ax, 0.645, 0.49, 0.725, 0.49, color="#10B981")

    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#0B0F17")
    plt.close(fig)


def create_experiment_workflow(out_path: Path) -> None:
    fig, ax = _new_canvas(figsize=(13, 4.2), title="Reproducible Experiment Workflow (Experiments A through E)")
    steps = [
        ("1. Seeded Workload", "Fixed NumPy seeds\nIdentical traces for\nFCFS, RR, WRR", "#38BDF8"),
        ("2. OpenVINO Init", "Detect CPU & GPU\nCompile A, B, C on GPU.0\nRun warm-up requests", "#10B981"),
        ("3. Queue & Schedule", "Producer -> RequestManager\nScheduler dispatches\nSampler tracks queue depth", "#F59E0B"),
        ("4. Validate Accounting", "Verify submitted ==\ncompleted + failed\nZero silent drops", "#818CF8"),
        ("5. Compute Metrics", "Throughput, Wait, Exec-Call\nMean & Std (5 trials)\nJain's & Weighted Index", "#A78BFA"),
        ("6. Export & Visualize", "Save raw & summary CSVs\nRender in Streamlit\nEmbed in Report & PPTX", "#38BDF8"),
    ]
    w = 0.138
    gap = 0.022
    start_x = 0.028
    y = 0.22
    h = 0.54
    for idx, (t, sub, color) in enumerate(steps):
        x = start_x + idx * (w + gap)
        _draw_box(ax, x, y, w, h, t, sub, edgecolor=color)
        if idx < len(steps) - 1:
            _draw_arrow(ax, x + w + 0.002, y + h / 2, x + w + gap - 0.002, y + h / 2, color=color)

    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#0B0F17")
    plt.close(fig)


def main() -> None:
    ARCH_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    create_system_architecture(ARCH_DOCS_DIR / "system_architecture.png")
    create_fcfs_diagram(ARCH_DOCS_DIR / "fcfs_flow.png")
    create_rr_diagram(ARCH_DOCS_DIR / "round_robin_flow.png")
    create_wrr_diagram(ARCH_DOCS_DIR / "weighted_round_robin_flow.png")
    create_experiment_workflow(ARCH_DOCS_DIR / "experiment_workflow.png")
    print(f"Generated 5 diagrams in {ARCH_DOCS_DIR}")


if __name__ == "__main__":
    main()
