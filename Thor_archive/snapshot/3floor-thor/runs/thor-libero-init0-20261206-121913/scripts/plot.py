"""Render verified Thor LIBERO results in CoCo Style Figure v1.6."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import coco_style as coco
from verify import CONDITIONS, SPECS, expected_jobs

from matplotlib.ticker import FuncFormatter


MODEL_LABELS = {"pi-libero": "π0.5 · LIBERO", "gr00t-libero": "GR00T N1.6 · LIBERO"}
POSITIONS = list(range(len(CONDITIONS)))
CONDITION_LABELS = ("Dense", *(mode[2:] for mode in CONDITIONS[1:]))
LATENCY_LABELS = {
    "e2e": "E2E policy",
    "action": "Action Transformer",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_report(out):
    verification = json.loads((out / "verification.json").read_text(encoding="utf-8"))
    if tuple(verification[key] for key in ("rollouts", "e2e_samples", "action_samples")) != (312, 312, 312):
        raise ValueError("Expected a verified experiment with 312 results per stage")
    summary, paired = read_csv(out / "summary.csv"), read_csv(out / "paired_task_latency.csv")
    keys = [(pair, condition) for pair in SPECS for condition in CONDITIONS]
    if [(row["pair"], row["condition"]) for row in summary] != keys:
        raise ValueError("Unexpected model or condition in summary.csv")
    if [(row["pair"], row["condition"], row["episode_id"]) for row in paired] != [
        (*key, job["id"]) for key in keys for job in expected_jobs()
    ]:
        raise ValueError("Unexpected model, condition or task in paired_task_latency.csv")
    if any(int(row["n"]) != 13 for row in summary):
        raise ValueError("Expected 13 requests per model and condition")
    return {(row["pair"], row["condition"]): row for row in summary}, paired


def panels(ylabel, caption_detail=None):
    fig, axes = coco.layout(2, left=0.084, right=0.983, bottom=0.29, top=0.78, gap=0.095)
    for ax, pair in zip(axes, SPECS, strict=True):
        coco.axis(ax)
        ax.set_xticks(POSITIONS, CONDITION_LABELS)
        ax.set_xlim(-0.55, len(POSITIONS) - 0.45)
        ax.set_xlabel("Cosine threshold")
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.6g}"))
        detail = f" · {caption_detail}" if caption_detail else ""
        coco.caption(ax, f"{MODEL_LABELS[pair]}{detail} · n = 13")
    return fig, axes


def trace(ax, values, color, marker, linestyle="-"):
    ax.plot(POSITIONS, values, color=color, linestyle=linestyle, marker=marker,
            markersize=8, markeredgecolor=coco.BLACK, markeredgewidth=0.75, zorder=3)


def latency(summary, output, scope):
    fig, axes = panels("Latency (ms)", LATENCY_LABELS[scope])
    series = (("P50", coco.BLUE, "o", "-"), ("P90", coco.RED, "s", (0, (7, 4))))
    for ax, pair in zip(axes, SPECS, strict=True):
        maximum = max(float(summary[pair, condition][f"{scope}_p90_ms"]) for condition in CONDITIONS)
        for label, color, marker, style in series:
            values = [float(summary[pair, mode][f"{scope}_{label.lower()}_ms"]) for mode in CONDITIONS]
            trace(ax, values, color, marker, style)
        coco.ticks(ax, coco.nice_ticks(0, maximum * 1.05))
    coco.legend(fig, axes, [(label, color, None, marker) for label, color, marker, _ in series])
    coco.save(fig, output / f"{scope}_latency")


def speedup(summary, output):
    fig, axes = panels("Speedup (×)", "Dense baseline")
    series = (("E2E policy", "e2e", coco.BLUE, "o", "-"),
              ("Action Transformer", "action", coco.GREEN, "s", (0, (7, 4))))
    for ax, pair in zip(axes, SPECS, strict=True):
        observed = []
        for _, scope, color, marker, style in series:
            values = [float(summary[pair, mode][f"{scope}_speedup_vs_dense"]) for mode in CONDITIONS]
            observed.extend(values)
            trace(ax, values, color, marker, style)
        padding = max(max(observed) - min(observed), 0.15) * 0.08
        coco.ticks(ax, coco.nice_ticks(min(observed) - padding, max(observed) + padding))
        coco.reference(ax, 1.0)
    coco.legend(fig, axes, [(label, color, None, marker) for label, _, color, marker, _ in series])
    coco.save(fig, output / "speedup_vs_dense")


def paired_differences(paired, output, scope, field):
    fig, axes = panels("Time saved (ms)", LATENCY_LABELS[scope])
    for ax, pair in zip(axes, SPECS, strict=True):
        groups = [[float(row[field]) for row in paired if row["pair"] == pair and row["condition"] == condition]
                  for condition in CONDITIONS]
        observed = [sample for values in groups for sample in values]
        # Keep the n=13 samples visible even at overlapping latencies. Each offset is a fixed task index.
        for index, values in enumerate(groups):
            offsets = [(task_index - 6) * 0.029 for task_index in range(len(values))]
            ax.scatter([index + offset for offset in offsets], values, s=26, c=coco.BLUE, marker="o",
                       linewidths=0.45, edgecolors=coco.BLACK, zorder=3)
        trace(ax, [statistics.median(values) for values in groups], coco.RED, "D")
        padding = max(max(observed) - min(observed), 0.15) * 0.10
        coco.ticks(ax, coco.nice_ticks(min(observed) - padding, max(observed) + padding, zero=True))
        coco.reference(ax, 0.0)
    coco.legend(fig, axes, [("Paired task", coco.BLUE, None, "o"), ("Paired median", coco.RED, None, "D")])
    coco.save(fig, output / f"{scope}_paired_task_difference")


def success(summary, output):
    fig, axes = panels("Successes")
    for ax, pair in zip(axes, SPECS, strict=True):
        trace(ax, [int(summary[pair, mode]["success"]) for mode in CONDITIONS], coco.BLUE, "o")
        coco.ticks(ax, (0, 4, 8, 13))
    coco.save(fig, output / "rollout_success")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    out = args.out.resolve()
    summary, paired = read_report(out)
    figures = out / "figures"
    for scope in LATENCY_LABELS:
        latency(summary, figures, scope)
    speedup(summary, figures)
    paired_differences(paired, figures, "e2e", "e2e_saved_ms")
    paired_differences(paired, figures, "action", "component_saved_ms")
    success(summary, figures)
    coco.write_report(figures / "style-verification.json")
    print(f"Saved {len(coco.RECORDS)} PNG/PDF figure pairs to {figures}")


if __name__ == "__main__":
    main()
