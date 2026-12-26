"""Plot RoboCasa24 fixed-clock latency and paired threshold contrasts."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


MODELS = {"gr00t-robocasa": "GR00T N1.6", "xiaomi-robocasa": "Xiaomi-Robotics-1"}
NEW = "#006d9c"
OLD = "#68717b"
VLM = "#603a94"
DIT = "#007764"
INK = "#172631"
MUTED = "#536572"
GRID = "#d8e2e8"
PAIRED_METRICS = (
    ("e2e_ms", "E2E · uninstrumented", NEW),
    ("vlm_ms", "VLM · same-call", VLM),
    ("dit_ms", "Action DiT · same-call", DIT),
)


def read_table(path, keys):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    table = {tuple(row[key] for key in keys): row for row in rows}
    if len(table) != len(rows) or not rows:
        raise ValueError(f"Expected distinct populated rows in {path}")
    return table


def ordered(pair, table):
    conditions = [condition for model, condition in table if model == pair]
    if "dense" not in conditions or len(conditions) < 3:
        raise ValueError(f"Missing Dense or Th conditions for {pair}")
    thresholds = sorted((c for c in conditions if c != "dense"),
                        key=lambda c: Decimal(c.removeprefix("th")), reverse=True)
    return ["dense", *thresholds]


def condition_label(mode):
    return "Dense" if mode == "dense" else mode.removeprefix("th")


def read_series(table, pair, conditions, column):
    values = np.array([float(table[pair, condition][column]) for condition in conditions])
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite data in {pair}/{column}")
    return values


def plot_phase(axis, x, p50, p90, color, tag):
    if np.any(p90 < p50):
        raise ValueError(f"P90 is smaller than P50 in {tag}")
    axis.fill_between(x, p50, p90, color=color, alpha=0.10)
    axis.plot(x, p90, color=color, linestyle="--", linewidth=1.5, alpha=0.78)
    axis.plot(x, p50, color=color, marker="o", markersize=4.3, linewidth=2, label=tag)


def setup_axis(axis, conditions):
    axis.set_xticks(range(len(conditions)), [condition_label(c) for c in conditions])
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.set_xlim(-0.25, len(conditions) - 0.75)


def save(fig, folder, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=210)
    plt.close(fig)


def fixed_clock_label(root):
    data = json.loads((root / "logs/clock-limits-start.json").read_text())
    files = (("gpc_hz", "GPU", 1_000_000), ("emc_hz", "EMC", 1_000_000))
    text = []
    for key, label, scale in files:
        limits = data[key]
        if int(limits["min"]) != int(limits["max"]):
            raise ValueError(f"{label} clock limits were not fixed")
        text.append(f"{label} {int(limits['min']) / scale:,.0f} MHz")
    cpu = {int(value["min"]) for key, value in data.items() if key.startswith("policy")
           and value["min"] == value["max"]}
    if len(cpu) == 1:
        text.append(f"CPU {next(iter(cpu)) / 1000:,.0f} MHz")
    return " · ".join(text)


def plot_latency(folder, pair, conditions, current, previous, clocks):
    x = np.arange(len(conditions))
    count = int(current[pair, "dense"]["n_samples"])
    tasks = int(current[pair, "dense"]["n_tasks"])
    repeats = int(current[pair, "dense"]["repeats"])
    old_count = int(previous[pair, "dense"]["n"])
    if count != tasks * repeats or any(int(current[pair, c]["n_samples"]) != count for c in conditions):
        raise ValueError(f"Inconsistent sample counts for {pair}")
    if any(int(previous[pair, c]["n"]) != old_count for c in conditions):
        raise ValueError(f"Inconsistent historical counts for {pair}")

    fig = plt.figure(figsize=(12, 8.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.16, 1))
    full = fig.add_subplot(grid[0, :])
    vlm = fig.add_subplot(grid[1, 0])
    dit = fig.add_subplot(grid[1, 1])
    fig.suptitle(f"{MODELS[pair]} · RoboCasa24\n{clocks}", fontsize=16, weight="bold")

    tag = f"Historical · dynamic, condition-blocked · n={old_count}"
    plot_phase(full, x, read_series(previous, pair, conditions, "e2e_p50_ms"),
               read_series(previous, pair, conditions, "e2e_p90_ms"), OLD, tag)
    tag = f"Remeasured · fixed, interleaved · n={count}"
    plot_phase(full, x, read_series(current, pair, conditions, "e2e_p50_ms"),
               read_series(current, pair, conditions, "e2e_p90_ms"), NEW, tag)
    full.set(title="Policy E2E · uninstrumented", ylabel="Wall time (ms)")
    handles, labels = full.get_legend_handles_labels()
    handles.extend([Line2D([], [], color=INK, linewidth=1.5), Line2D([], [], color=INK, linestyle="--")])
    full.legend(handles, [*labels, "P50", "P90"], loc="upper right", ncols=2, fontsize=9)

    for axis, key, color, title in (
        (vlm, "vlm", VLM, "VLM forward"),
        (dit, "dit", DIT, "Action DiT · sum across steps"),
    ):
        plot_phase(axis, x, read_series(current, pair, conditions, f"{key}_p50_ms"),
                   read_series(current, pair, conditions, f"{key}_p90_ms"), color, title)
        axis.set(title=f"{title} · same-call profile", xlabel="Cosine similarity threshold",
                 ylabel="CUDA event time (ms)")
    for axis in (full, vlm, dit):
        setup_axis(axis, conditions)
    save(fig, folder, f"{pair}.latency")


def plot_paired(folder, pair, thresholds, table, count):
    pairs = list(zip(thresholds, thresholds[1:]))
    labels = [f"{condition_label(previous)} → {condition_label(lower)}" for previous, lower in pairs]
    positions = np.arange(len(pairs))
    fig, axes = plt.subplots(1, len(PAIRED_METRICS), figsize=(12, max(4.8, 0.34 * len(pairs) + 1.95)),
                             sharey=True, layout="constrained")
    fig.suptitle(f"{MODELS[pair]} · RoboCasa24\n"
                 f"Adjacent fixed-clock thresholds · paired across {count} observations",
                 fontsize=15, weight="bold")
    for axis, (metric, title, color) in zip(axes, PAIRED_METRICS, strict=True):
        rows = [table[pair, previous, lower, metric] for previous, lower in pairs]
        select = ("paired_median_delta_ms", "cluster_bootstrap_ci95_low_ms", "cluster_bootstrap_ci95_high_ms")
        values, lower_ci, upper_ci = np.array([[float(row[key]) for key in select] for row in rows]).T
        if (not np.all(np.isfinite([values, lower_ci, upper_ci])) or np.any(lower_ci > upper_ci)
                or any(int(row["n_tasks"]) != count for row in rows)):
            raise ValueError(f"Invalid paired intervals for {pair}/{metric}")
        axis.axvline(0, color=OLD, linestyle=":", linewidth=1.2)
        axis.hlines(positions, lower_ci, upper_ci, color=color, linewidth=2, alpha=0.70)
        axis.scatter(values, positions, color=color, edgecolor="white", linewidth=0.6, s=39, zorder=3)
        axis.set(title=title, xlabel="Lower Th − higher Th (ms)")
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_yticks(positions, labels)
    axes[0].set_ylim(len(pairs) - 0.5, -0.5)
    fig.supxlabel("Points are paired medians. Lines are episode-cluster bootstrap 95% intervals. "
                  "Negative values mean the lower Th was faster.", color=MUTED, fontsize=10)
    save(fig, folder, f"{pair}.paired")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Completed fixed-clock run directory")
    parser.add_argument("--historical-summary", type=Path, help="Historical dynamic-clock summary.csv")
    args = parser.parse_args()
    root = args.out
    source = args.historical_summary or Path((root / "source-run.txt").read_text().strip()) / "summary.csv"
    current = read_table(root / "summary.csv", ("pair", "condition"))
    previous = read_table(source, ("pair", "condition"))
    paired = read_table(root / "paired_adjacent_thresholds.csv",
                        ("pair", "from_condition", "to_condition", "metric"))
    if set(current) != set(previous) or set(MODELS) != {pair for pair, _ in current}:
        raise ValueError("Historical and fixed-clock condition sets differ")
    clocks = fixed_clock_label(root)
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "pdf.fonttype": 42,
    })
    for pair in MODELS:
        conditions = ordered(pair, current)
        plot_latency(folder, pair, conditions, current, previous, clocks)
        plot_paired(folder, pair, conditions[1:], paired, int(current[pair, "dense"]["n_tasks"]))
        print(f"{pair}: latency and paired figures saved as PNG and PDF")


if __name__ == "__main__":
    main()
