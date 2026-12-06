"""Draw the repository's two-panel CoCo latency layout using only P50."""
import argparse
import csv
from pathlib import Path

import coco_style as style


LABELS = (
    ("03_policy_latency", "e2e", "Policy latency (ms)", "End-to-end policy call"),
    ("action_latency", "action", "Action latency (ms)", "Action forward"),
)


def draw(rows, metric, ylabel, caption, pair):
    fig, (left, right) = style.layout(2, left=0.06, right=0.977, gap=0.08, bottom=0.25, top=0.89)
    x = range(len(rows))
    labels = ["Dense" if r["condition"] == "dense" else r["condition"].removeprefix("th") for r in rows]
    latency = [float(r[f"{metric}_p50_ms"]) for r in rows]
    speedup = [float(r[f"{metric}_p50_speedup_vs_dense"]) for r in rows]
    for ax, values in ((left, latency), (right, speedup)):
        style.axis(ax)
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.bar(x, values, width=0.74, color=style.BLACK, edgecolor=style.BLACK,
               linewidth=0.40, zorder=3)
        style.ticks(ax, style.nice_ticks(0, max(values) * 1.02, zero=True))
    if metric == "action":
        module = "Action expert" if pair == "pi-libero" else "Action DiT"
        ylabel = f"{module} latency (ms)"
        caption = f"{module} forward"
    left.set_ylabel(ylabel)
    right.set_ylabel("P50 speedup (×)")
    style.reference(right, 1)
    style.caption(left, f"(a) {caption}")
    style.caption(right, "(b) Speedup relative to dense")
    return fig


def main(root, pairs, hardware):
    for pair_dir in sorted(root.iterdir()):
        data = pair_dir / "data"
        if not data.is_dir() or (pairs and pair_dir.name not in pairs):
            continue
        fig_dir = pair_dir / "figures"
        for path in sorted(data.glob("latency_*.csv")):
            dataset = path.stem.removeprefix("latency_")
            if dataset not in ("rtx5090", "thor") or (hardware and dataset != hardware):
                continue
            style.RECORDS.clear()
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            out = fig_dir / "latency" / dataset
            for name, metric, ylabel, caption in LABELS:
                style.save(draw(rows, metric, ylabel, caption, pair_dir.name), out / name)
            style.write_report(out / "coco-validation.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair", action="append")
    parser.add_argument("--hardware", choices=("rtx5090", "thor"))
    args = parser.parse_args()
    main(args.out, args.pair, args.hardware)
