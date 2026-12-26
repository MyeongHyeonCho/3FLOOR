#!/usr/bin/env python3
"""Plot retained Jetson Thor benchmark samples as a standalone PNG and PDF."""

import argparse
import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


BASELINE = "naive_vla"
INK = "#182B3C"
MUTED = "#506374"
GRID = "#DBE3E9"
STYLES = (
    ("#304B66", "-"),
    ("#007F75", (0, (5, 2))),
    ("#A74F15", (0, (1.3, 1.6))),
    ("#6C4A89", (0, (4, 1.8, 1, 1.8))),
)


def read_samples(path, selected):
    payload = json.loads(path.read_text(encoding="utf-8"))
    configs = payload["configs"]
    by_name = {row["name"]: row for row in configs}
    if len(by_name) != len(configs):
        raise ValueError("Benchmark contains duplicate configuration names")

    comparisons = selected or [name for name in by_name if name != BASELINE]
    names = [BASELINE, *comparisons]
    if len(set(names)) != len(names):
        raise ValueError("Select each optimized configuration once")
    if not 2 <= len(names) <= len(STYLES):
        raise ValueError("Select one to three optimized configurations with --compare")

    rows = []
    for name in names:
        if name not in by_name:
            raise ValueError(f"Benchmark has no configuration named {name!r}")
        row = by_name[name]
        values = np.asarray([sample["total_ms"] for sample in row["samples"]], dtype=float)
        if not values.size or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"Configuration {name!r} has missing or invalid latency samples")
        rows.append((row.get("label") or name, np.sort(values)))
    return payload["metadata"], rows


def draw_ecdf(ax, rows):
    first = min(values[0] for _, values in rows)
    last = max(values[-1] for _, values in rows)
    margin = max((last - first) * 0.04, last * 0.003)
    left, right = max(first - margin, 0), last + margin

    for (_, values), (color, style) in zip(rows, STYLES):
        fraction = np.arange(1, values.size + 1) / values.size
        ax.step(
            np.r_[left, values, right],
            np.r_[0, fraction, 1],
            where="post",
            color=color,
            linestyle=style,
            linewidth=2.15,
        )

    ax.set_title("Latency distribution", loc="left", fontweight="bold", pad=13)
    ax.set_xlabel("End-to-end latency per request (ms)", labelpad=9)
    ax.set_ylabel("Share of requests at or below latency", labelpad=9)
    ax.set(xlim=(left, right), ylim=(-0.025, 1.025), yticks=np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.7)
    ax.tick_params(color=GRID, pad=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)


def draw_summary(ax, rows):
    ax.set_axis_off()
    ax.set_title("Median and 90th percentile", loc="left", fontweight="bold", pad=13)
    percentiles = np.array([np.percentile(values, [50, 90]) for _, values in rows])
    columns = (0.74, 0.98)
    ax.text(0.0, 0.95, "Configuration", color=MUTED, fontsize=9, transform=ax.transAxes)
    for x, heading in zip(columns, ("p50 (ms)", "p90 (ms)")):
        ax.text(x, 0.95, heading, ha="right", color=MUTED, fontsize=9, transform=ax.transAxes)

    row_height = 0.78 / len(rows)
    for index, ((label, values), (color, style)) in enumerate(zip(rows, STYLES)):
        top = 0.90 - index * row_height
        label_y = top - row_height * 0.31
        detail_y = top - row_height * 0.69
        ax.plot([0, 1], [top, top], color=GRID, linewidth=0.7, transform=ax.transAxes)
        ax.plot([0.0, 0.067], [label_y, label_y], color=color, linestyle=style,
                linewidth=2.15, solid_capstyle="butt", transform=ax.transAxes)
        ax.text(0.085, label_y, fill(label, width=27), va="center", color=INK,
                fontsize=9, fontweight="bold", linespacing=1.0, transform=ax.transAxes)
        ax.text(0.085, detail_y, f"n = {values.size}", va="center", color=MUTED,
                fontsize=8, transform=ax.transAxes)
        for col, x in enumerate(columns):
            latency = percentiles[index, col]
            ax.text(x, label_y, f"{latency:,.2f}", ha="right", va="center", color=INK,
                    fontsize=11, fontweight="bold", transform=ax.transAxes)
            if index:
                change = 100 * (latency / percentiles[0, col] - 1)
                formatted = f"{change:+.1f}%".replace("-", "−") if abs(change) >= 0.05 else "0.0%"
                ax.text(x, detail_y, formatted, ha="right", va="center", color=MUTED,
                        fontsize=8, transform=ax.transAxes)

    ax.plot([0, 1], [0.12, 0.12], color=GRID, linewidth=0.7, transform=ax.transAxes)
    ax.text(0, 0.035, "Percentages show latency change versus the native baseline.",
            color=MUTED, fontsize=8, transform=ax.transAxes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="Benchmark results JSON")
    parser.add_argument("--compare", nargs="+", metavar="CONFIG", help="Optimized names to place beside naive_vla")
    parser.add_argument("--out-prefix", type=Path, help="Output path without the PNG or PDF extension")
    parser.add_argument("--conditions", help="Measured power or sharing conditions to show in the footer")
    args = parser.parse_args()

    try:
        metadata, rows = read_samples(args.benchmark, args.compare)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    scope = fill(f"{metadata['scope']} · same π0.5 LIBERO checkpoint · batch {metadata['batch_size']}", width=122)
    details = [str(metadata[key]) for key in ("device", "precision", "mode") if metadata.get(key)]
    if metadata.get("warmup_per_config") is not None:
        details.append(f"{metadata['warmup_per_config']} warmup requests per configuration")
    if args.conditions:
        details.append(args.conditions)
    prefix = args.out_prefix or args.benchmark.with_name("latency-comparison")
    prefix.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42}):
        fig, (distribution, summary) = plt.subplots(
            1, 2, figsize=(12.4, 5.65), gridspec_kw={"width_ratios": (1.30, 1)},
        )
        fig.subplots_adjust(left=0.085, right=0.96, bottom=0.17, top=0.69, wspace=0.28)
        fig.text(0.085, 0.927, "π0.5 inference latency on Jetson Thor", fontsize=19, fontweight="bold")
        fig.text(0.085, 0.882, scope, fontsize=9.5, color=MUTED, va="top", linespacing=1.27)
        fig.text(0.085, 0.045, "  ·  ".join(details), fontsize=8.5, color=MUTED)

        draw_ecdf(distribution, rows)
        draw_summary(summary, rows)
        fig.savefig(prefix.with_suffix(".png"), dpi=300, facecolor="white")
        fig.savefig(prefix.with_suffix(".pdf"), facecolor="white",
                    metadata={"Title": "π0.5 inference latency on Jetson Thor"})
        plt.close(fig)


if __name__ == "__main__":
    main()
