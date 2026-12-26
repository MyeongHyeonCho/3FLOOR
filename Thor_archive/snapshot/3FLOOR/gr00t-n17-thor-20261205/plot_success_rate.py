#!/usr/bin/env python3
"""Plot the completed GR00T N1.7 paired closed-loop pilots."""

import csv
import json
from collections import Counter
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import patheffects
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from plot_latency import (
    BAR_EDGE_PT,
    BASELINE,
    BLACK,
    CONFIGS,
    FONT_PT,
    OPTIMIZED,
    SIZE_CM,
    WHITE,
    WIDE_SIZE_CM,
    boxed_legend,
    export,
    resolve_font,
    set_yaxis,
    style_axes,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plots" / "success-rate"
POLICIES = (BASELINE, OPTIMIZED)
SUITES = {
    "libero_spatial": ("LIBERO Spatial", tuple(range(10))),
    "libero_10": ("LIBERO Long", (0, 8, 9)),
    "robocasa_24": ("RoboCasa\nBC2 training", (4, 5, 15, 19)),
}
OUTCOMES = {
    (True, True): ("Both succeed", BLACK),
    (True, False): ("Only native succeeds", "#FF0000"),
    (False, True): ("Only optimized succeeds", "#FFC000"),
    (False, False): ("Both fail", "#92D050"),
}
GROUP_LABELS = ("LIBERO Spatial", "LIBERO Long", "LIBERO pooled", "RoboCasa\nBC2 training")
GROUP_KEYS = ("libero_spatial", "libero_10", "libero_pooled", "robocasa_24")
TASK_LABELS = {
    "libero_spatial": tuple(f"T{task_id}" for task_id in range(10)),
    "libero_10": ("T0 · Soup and sauce", "T8 · Two moka pots", "T9 · Mug in microwave"),
    "robocasa_24": ("T4 · Counter to\nmicrowave", "T5 · Microwave\nto counter",
                    "T15 · Turn off stove", "T19 · Coffee setup"),
}


def read_pairs():
    groups = {}
    sources = {}
    for suite, (_, task_ids) in SUITES.items():
        path = ROOT / "results" / f"{suite}-closed-loop-pilot.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        by_key = {}
        for episode in payload["episodes"]:
            key = (episode["task_id"], episode["config"])
            if (key in by_key or episode["suite"] != suite or episode["init_index"] != 1
                    or not isinstance(episode["success"], bool)):
                raise ValueError(f"Invalid pilot record {key} in {path}")
            by_key[key] = episode
        if set(by_key) != {(task_id, policy) for task_id in task_ids for policy in POLICIES}:
            raise ValueError(f"Incomplete pilot pairs in {path}")

        groups[suite] = []
        for task_id in task_ids:
            native, optimized = (by_key[task_id, policy] for policy in POLICIES)
            for field in ("task", "init_index", "seed", "settled_state_sha256", "max_environment_steps",
                          "layout_id", "style_id"):
                if native.get(field) != optimized.get(field):
                    raise ValueError(f"Unmatched field {field} for {suite} task {task_id}")
            if len(native["settled_state_sha256"]) != 64:
                raise ValueError(f"Missing initial physics hash for {suite} task {task_id}")
            groups[suite].append({
                "suite": suite,
                "task_id": task_id,
                "task": native["task"],
                "init_index": native["init_index"],
                "seed": native["seed"],
                "settled_state_sha256": native["settled_state_sha256"],
                "native_success": native["success"],
                "optimized_success": optimized["success"],
                "native_environment_steps": native["environment_steps"],
                "optimized_environment_steps": optimized["environment_steps"],
            })
        sources[suite] = {
            "path": str(path.relative_to(ROOT)),
            "scope": payload["scope"],
            "action_steps_per_query": payload["action_steps_per_query"],
        }
    groups["libero_pooled"] = groups["libero_spatial"] + groups["libero_10"]
    return groups, sources


def wilson(successes, n):
    p = successes / n
    z = 1.959963984540054
    q = 1 + z * z / n
    center = (p + z * z / (2 * n)) / q
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / q
    return 100 * max(0.0, center - radius), 100 * min(1.0, center + radius)


def outcomes(rows):
    return Counter((row["native_success"], row["optimized_success"]) for row in rows)


def summarize(rows):
    n = len(rows)
    native, optimized = (sum(row[f"{policy}_success"] for row in rows)
                         for policy in ("native", "optimized"))
    counts = outcomes(rows)
    return {
        "pairs": n,
        "native": {"successes": native, "rate_percent": native / n * 100, "wilson_95_percent": wilson(native, n)},
        "optimized": {"successes": optimized, "rate_percent": optimized / n * 100,
                      "wilson_95_percent": wilson(optimized, n)},
        "optimized_minus_native_pp": (optimized - native) / n * 100,
        "paired_outcomes": {label: counts[key] for key, (label, _) in OUTCOMES.items()},
    }


def new_plot(size=SIZE_CM, *, lower=0.36):
    fig, ax = plt.subplots(figsize=tuple(cm / 2.54 for cm in size), dpi=300)
    fig.subplots_adjust(left=0.105, right=0.96, top=0.81, bottom=lower)
    style_axes(ax)
    return fig, ax


def note(fig, text, detail):
    fig.text(0.105, 0.086, text, va="bottom")
    fig.text(0.105, 0.018, detail, va="bottom")


def bar(ax, x, height, width, color):
    ax.bar(x, height, width=width, color=color, edgecolor=BLACK, linewidth=BAR_EDGE_PT, zorder=3)


def bar_label(ax, x, y, label):
    ax.text(x, y, label, ha="center", va="center", zorder=6,
            bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.6})


def rate_axis(ax):
    set_yaxis(ax, [0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_ylabel("Success rate (%)", labelpad=8)


def draw_suite_rates(summaries):
    fig, ax = new_plot(WIDE_SIZE_CM)
    x = np.arange(len(GROUP_KEYS))
    for j, (config, key) in enumerate(zip(POLICIES, ("native", "optimized"))):
        position = x + (-0.2 if j == 0 else 0.2)
        rates = [summaries[suite][key]["rate_percent"] for suite in GROUP_KEYS]
        ci = [summaries[suite][key]["wilson_95_percent"] for suite in GROUP_KEYS]
        bar(ax, position, rates, 0.38, CONFIGS[config][1])
        whiskers = ax.errorbar(
            position, rates,
            yerr=[[max(0, rate - low) for rate, (low, _) in zip(rates, ci)],
                  [max(0, high - rate) for rate, (_, high) in zip(rates, ci)]],
            fmt="none", ecolor=BLACK, capsize=5, elinewidth=1.2, capthick=1.2, zorder=5,
        )
        for artist in (*whiskers.lines[1], *whiskers.lines[2]):
            artist.set_path_effects([patheffects.withStroke(linewidth=3.4, foreground=WHITE)])
        for pos, suite, rate in zip(position, GROUP_KEYS, rates):
            item = summaries[suite]
            bar_label(ax, pos, 7, f"{item[key]['successes']}/{item['pairs']} · {rate:.1f}%")

    ax.set_xticks(x, GROUP_LABELS)
    if len(x) > 1:
        ax.set_xlim(-0.5, x[-1] + 0.5)
    rate_axis(ax)
    note(fig, "GR00T N1.7 · Paired closed-loop pilot · One reset per task",
         "Whiskers show descriptive Wilson 95% intervals per configuration. RoboCasa covers 4 BC2 training tasks from the 24-task suite.")
    legend, gaps, offset = boxed_legend(fig, ax, POLICIES)
    export(fig, ax, legend, gaps, offset, OUT / "suite-success-rates", WIDE_SIZE_CM)


def outcome_legend(fig, ax):
    # Reuse the renderer-measured CoCo legend with outcome-specific names and colors.
    mapping = {str(key): style for key, style in OUTCOMES.items()}
    CONFIGS.update(mapping)
    try:
        return boxed_legend(fig, ax, tuple(mapping))
    finally:
        for key in mapping:
            CONFIGS.pop(key)


def draw_paired_outcomes(summaries):
    fig, ax = new_plot(WIDE_SIZE_CM)
    x = np.arange(len(GROUP_KEYS))
    for j, (_, (label, color)) in enumerate(OUTCOMES.items()):
        positions = x + (j - 1.5) * 0.2
        counts = [summaries[suite]["paired_outcomes"][label] for suite in GROUP_KEYS]
        bar(ax, positions, counts, 0.18, color)
        for pos, count in zip(positions, counts):
            bar_label(ax, pos, count + 1.35, str(count))
    ax.set_xticks(x, GROUP_LABELS)
    ax.set_xlim(-0.5, x[-1] + 0.5)
    set_yaxis(ax, [0, 5, 10, 15])
    ax.set_ylabel("Number of paired tasks", labelpad=8)
    note(fig, "GR00T N1.7 · Matched outcomes from identical starting physics",
         "The pooled LIBERO group combines Spatial and Long. RoboCasa covers the four BC2 training tasks.")
    legend, gaps, offset = outcome_legend(fig, ax)
    export(fig, ax, legend, gaps, offset, OUT / "paired-outcomes", WIDE_SIZE_CM)


def draw_task_rates(suite, rows):
    size = WIDE_SIZE_CM if suite == "libero_spatial" else SIZE_CM
    fig, ax = new_plot(size, lower=0.38 if suite == "robocasa_24" else 0.34)
    x = np.arange(len(rows))
    for j, (config, key) in enumerate(zip(POLICIES, ("native_success", "optimized_success"))):
        position = x + (-0.2 if j == 0 else 0.2)
        flags = [row[key] for row in rows]
        bar(ax, position, [100 * ok for ok in flags], 0.38, CONFIGS[config][1])
        for pos, ok in zip(position, flags):
            bar_label(ax, pos, 88 if ok else 8, f"{int(ok)}/1")
    ax.set_xticks(x, TASK_LABELS[suite])
    ax.set_xlim(-0.5, x[-1] + 0.5)
    rate_axis(ax)
    if suite == "robocasa_24":
        title = "GR00T N1.7 · RoboCasa BC2 · Four-task pilot"
        detail = "One paired reset per task. Full task names are listed in paired-tasks.csv."
        stem = "robocasa-bc2-pilot-task-success-rates"
    else:
        title = f"GR00T N1.7 · {SUITES[suite][0]} · One paired reset per task"
        detail = "Task IDs and full task names are listed in paired-tasks.csv."
        stem = f"{suite.replace('_', '-')}-task-success-rates"
    note(fig, title, detail)
    legend, gaps, offset = boxed_legend(fig, ax, POLICIES)
    export(fig, ax, legend, gaps, offset, OUT / stem, size)


def save_data(groups, sources, summaries, family):
    payload = {
        "model": "GR00T N1.7",
        "configurations": dict(zip(("native", "optimized"), POLICIES)),
        "sources": sources,
        "plot_font": {"family": family, "size_pt": FONT_PT, "preferred_family": "Calibri"},
        "summaries": summaries,
        "scope_notes": [
            "Each evaluated task has one paired reset. The intervals are descriptive Wilson 95% intervals per configuration.",
            "The LIBERO pooled result uses the 13 Spatial and Long pairs once each.",
            "The RoboCasa closed-loop pilot contains the four training tasks of the BC2 checkpoint.",
        ],
    }
    (OUT / "success-rate-summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    rows = [row for suite in SUITES for row in groups[suite]]
    with (OUT / "paired-tasks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    groups, sources = read_pairs()
    summaries = {name: summarize(rows) for name, rows in groups.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    family, _ = resolve_font(sorted((ROOT / "assets" / "fonts").glob("*.ttf")))
    style = {
        "font.family": family, "font.size": FONT_PT, "axes.labelweight": "bold",
        "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
        "text.color": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
        "axes.facecolor": WHITE, "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
        "savefig.transparent": False, "pdf.fonttype": 42, "lines.scale_dashes": False,
    }
    with plt.rc_context(style):
        draw_suite_rates(summaries)
        draw_paired_outcomes(summaries)
        for suite in SUITES:
            draw_task_rates(suite, groups[suite])
    save_data(groups, sources, summaries, family)


if __name__ == "__main__":
    main()
