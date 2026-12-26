"""Render the CoCo v1.6 two-panel P50 latency figure for each model and metric."""
import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from math import isclose, isfinite
from pathlib import Path


PAIRS = {"pi-libero": 12, "gr00t-libero": 12}
PLOTS = [
    ("03_policy_latency", "e2e", "Policy latency (ms)", "End-to-end policy call"),
    ("action_latency", "dit", "Action DiT latency (ms)", "Action DiT forward"),
]


def draw(style, rows, metric, ylabel, caption):
    fig, (latency, speedup) = style.layout(
        2, left=0.06, right=0.977, gap=0.08, bottom=0.25, top=0.89
    )
    positions = range(len(rows))
    labels = ["Dense" if row["condition"] == "dense" else row["condition"][2:] for row in rows]
    times = [float(row[f"{metric}_p50_ms"]) for row in rows]
    ratios = [float(row[f"{metric}_speedup_vs_dense"]) for row in rows]
    if not all(isfinite(t) and t > 0 and isclose(r, times[0] / t) for t, r in zip(times, ratios, strict=True)):
        raise ValueError(f"Invalid P50 values or Dense normalization for {metric}")
    for ax, values in ((latency, times), (speedup, ratios)):
        style.axis(ax)
        ax.set_xticks(positions, labels)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.bar(positions, values, width=0.74, color=style.BLACK, edgecolor=style.BLACK,
               linewidth=0.40, zorder=3)
        style.ticks(ax, style.nice_ticks(0, max(values) * 1.02, zero=True))
    latency.set_ylabel(ylabel)
    style.reference(speedup, 1)
    speedup.set_ylabel("P50 speedup (×)")
    style.caption(latency, f"(a) {caption}")
    style.caption(speedup, "(b) Speedup relative to dense")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--style", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair", choices=PAIRS)
    args = parser.parse_args()
    spec = spec_from_file_location("coco_style", args.style)
    style = module_from_spec(spec)
    spec.loader.exec_module(style)
    with args.summary.open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    for pair in (args.pair,) if args.pair else PAIRS:
        rows = [row for row in table if row["pair"] == pair]
        modes = [row["condition"] for row in rows]
        if len(rows) != PAIRS[pair] or modes[0] != "dense" or len(set(modes)) != len(modes):
            raise ValueError(f"Incorrect condition coverage in {pair}")
        thresholds = [float(mode.removeprefix("th")) for mode in modes[1:]]
        if thresholds != sorted(thresholds, reverse=True) or any(int(row["n_samples"]) != 39 for row in rows):
            raise ValueError(f"Incorrect condition order or sample count in {pair}")
        dest = args.out / pair if args.pair is None else args.out
        for name, metric, ylabel, caption in PLOTS:
            if pair == "pi-libero" and metric == "dit":
                ylabel, caption = "Gemma expert latency (ms)", "Gemma expert forward"
            style.save(draw(style, rows, metric, ylabel, caption), dest / name)
    style.write_report(args.out / "coco-validation.json")


if __name__ == "__main__":
    main()
