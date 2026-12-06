"""Plot one model–benchmark pair from the formal Jetson Thor result tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np


PAIRS = {
    "pi-libero": ("π0.5", "LIBERO", 10, 13),
    "gr00t-libero": ("GR00T N1.6", "LIBERO", 4, 13),
    "gr00t-robocasa": ("GR00T N1.6", "RoboCasa24", 4, 24),
    "xiaomi-robocasa": ("Xiaomi-Robotics-1", "RoboCasa24", 5, 24),
}
E2E = "#00639b"
ACTION = "#ab431e"
INK = "#14293b"
MUTED = "#516270"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#bbc6cd",
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})


def read_pair(tables, name, pair):
    with (tables / name).open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["pair"] == pair]
    if not rows:
        raise ValueError(f"No {pair} rows in {tables / name}")
    return rows


def condition_order(row):
    match = row["condition"]
    return -1.0 if match == "dense" else -float(match.removeprefix("th"))


def condition_label(condition):
    return "Dense" if condition == "dense" else condition.removeprefix("th")


def task_label(row):
    if "suite" not in row:
        return row["task"]
    suite = {"libero_spatial": "Spatial", "libero_10": "LIBERO-10"}[row["suite"]]
    return f"{suite} {int(row['task']):02d}"


def save(fig, out, name):
    for fmt in ("png", "pdf"):
        fig.savefig(out / f"{name}.{fmt}", dpi=210)
    plt.close(fig)


def label_conditions(ax, labels):
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Cosine similarity threshold")


def ygrid(ax):
    ax.grid(axis="y", color="#dce3e6", linewidth=0.7)
    ax.set_axisbelow(True)


def latency_plot(out, title, summary, labels, samples):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.1), layout="constrained")
    fig.suptitle(f"{title}  |  Latency per policy call", fontsize=16, fontweight="bold")
    for ax, metric, name, color in zip(
        axes, ("e2e", "action"), ("End-to-end", "Action"), (E2E, ACTION), strict=True
    ):
        ax.set_title(f"{name} · n={samples} per condition", loc="left")
        x = np.arange(len(labels))
        p50 = np.array([float(row[f"{metric}_p50_ms"]) for row in summary])
        p90 = np.array([float(row[f"{metric}_p90_ms"]) for row in summary])
        ax.fill_between(x, p50, p90, alpha=0.14, color=color)
        ax.plot(x, p50, "o-", color=color, markersize=4.5, label="P50")
        ax.plot(x, p90, "^--", color=color, markersize=4, label="P90")
        ax.set_ylim(0, p90.max() * 1.16)
        ax.set_ylabel("Latency (ms)")
        label_conditions(ax, labels)
        ygrid(ax)
        ax.legend(frameon=False, loc="lower left", ncols=2)
    save(fig, out, "latency_percentiles")


def speedup_plot(out, title, summary, labels, samples):
    fig, (ax, success_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(10.2, 6.5),
        gridspec_kw={"height_ratios": [1.4, 1]}, layout="constrained",
    )
    fig.suptitle(f"{title}  |  Speedup and rollout success", fontsize=16, fontweight="bold")
    x = np.arange(len(labels))
    for metric, color, line, name in (
        ("e2e", E2E, "o-", "End-to-end"), ("action", ACTION, "s--", "Action")
    ):
        values = [float(row[f"{metric}_speedup_vs_dense"]) for row in summary]
        ax.plot(x, values, line, linewidth=1.7, markersize=5, color=color, label=name)
    ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.1)
    ax.set_ylabel("P50 speedup vs. Dense (×)")
    ax.legend(frameon=False, ncols=2)
    ygrid(ax)
    successes = [int(row["success"]) for row in summary]
    bars = success_ax.bar(x, successes, color=["#8595a3", *["#13726e"] * (len(x) - 1)])
    success_ax.bar_label(bars, labels=[f"{n}/{samples}" for n in successes], fontsize=9, padding=3)
    success_ax.set_ylim(0, samples * 1.21)
    success_ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    success_ax.set_ylabel("Successful rollouts")
    label_conditions(success_ax, labels)
    ygrid(success_ax)
    save(fig, out, "speedup_and_success")


def task_savings_plot(out, title, conditions, rows, samples):
    action_col = "action_saved_ms" if "action_saved_ms" in rows[0] else "component_saved_ms"
    tasks = [task_label(row) for row in rows if row["condition"] == "dense"]
    th_modes = conditions[1:]
    by_condition = {(row["condition"], task_label(row)): row for row in rows}
    if len(tasks) != samples or len(by_condition) != len(conditions) * samples:
        raise ValueError("Expected one paired latency per condition and task")
    e2e, action = [
        np.array([[float(by_condition[mode, task][col]) for mode in th_modes] for task in tasks])
        for col in ("e2e_saved_ms", action_col)
    ]
    limit = max(np.max(np.abs(e2e)), np.max(np.abs(action)))
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Paired latency differences must include nonzero finite values")
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    fig, axes = plt.subplots(
        1, 2, figsize=(13.2, 0.32 * samples + 2.5), sharey=True, layout="constrained",
    )
    fig.suptitle(f"{title}  |  Paired latency by task", fontsize=16, fontweight="bold")
    for ax, data, name in zip(axes, (e2e, action), ("End-to-end", "Action"), strict=True):
        im = ax.imshow(data, aspect="auto", interpolation="nearest", cmap="BrBG", norm=norm)
        ax.set_title(name, loc="left")
        label_conditions(ax, [condition_label(mode) for mode in th_modes])
    axes[0].set_yticks(np.arange(len(tasks)), tasks, fontsize=8.5)
    cbar = fig.colorbar(im, ax=axes, shrink=0.94, pad=0.015, aspect=28)
    cbar.set_label("Dense − threshold latency (ms) · positive is faster")
    save(fig, out, "task_paired_latency")


def step_plot(out, title, conditions, rows, steps, samples):
    lookup = {(r["condition"], int(r["step"])): r for r in rows}
    if len(lookup) != len(conditions) * steps or any(int(row["n"]) != samples for row in rows):
        raise ValueError("Unexpected action-step sample count")
    matrices = [
        np.array([[float(lookup[mode, i][f"{quantile}_ms"]) for i in range(steps)] for mode in conditions])
        for quantile in ("p50", "p90")
    ]
    max_value = matrices[1].max()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), sharey=True, layout="constrained")
    fig.suptitle(f"{title}  |  Action forward time by step", fontsize=16, fontweight="bold")
    for ax, data, name in zip(axes, matrices, ("P50", "P90"), strict=True):
        im = ax.imshow(data, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=max_value)
        ax.set_title(f"{name} · n={samples} per condition", loc="left")
        ax.set_xticks(np.arange(steps))
        ax.set_xlabel("Denoising step (zero-based)")
        for row, col in np.ndindex(data.shape):
            value = data[row, col]
            foreground = "white" if value / max_value < 0.55 else "#101e22"
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=8, color=foreground)
    axes[0].set_yticks(np.arange(len(conditions)), [condition_label(mode) for mode in conditions])
    axes[0].set_ylabel("Cosine similarity threshold")
    fig.colorbar(im, ax=axes, shrink=0.96, pad=0.015).set_label("Action forward time (ms)")
    save(fig, out, "action_timing_by_step")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=PAIRS, required=True)
    parser.add_argument("--tables", type=Path, required=True,
                        help="Folder with summary.csv, paired_task_latency.csv and component_by_step.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model, benchmark, steps, samples = PAIRS[args.pair]
    title = f"{model} · {benchmark} · Jetson Thor"
    summary = sorted(read_pair(args.tables, "summary.csv", args.pair), key=condition_order)
    conditions = [row["condition"] for row in summary]
    if conditions[0] != "dense" or len(conditions) != len(set(conditions)) or any(
        int(row["n"]) != samples for row in summary
    ):
        raise ValueError("Unexpected condition or sample counts")
    labels = [condition_label(mode) for mode in conditions]
    paired = read_pair(args.tables, "paired_task_latency.csv", args.pair)
    components = read_pair(args.tables, "component_by_step.csv", args.pair)
    args.out.mkdir(parents=True, exist_ok=True)
    latency_plot(args.out, title, summary, labels, samples)
    speedup_plot(args.out, title, summary, labels, samples)
    task_savings_plot(args.out, title, conditions, paired, samples)
    step_plot(args.out, title, conditions, components, steps, samples)


if __name__ == "__main__":
    main()
