"""Draw the main-condition DiTPA-τ success rates read from the supplied chart."""
import argparse
import csv
from pathlib import Path

import coco_style as style


def plot(source, out):
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != 2 or {row["pair"] for row in rows} != {"pi-libero", "gr00t-libero"}
            or any(row["condition"] != "DiTPA-τ main" for row in rows)):
        raise ValueError("Expected the two DiTPA-τ main conditions")
    values = [float(row["success_rate_pct_approx"]) for row in rows]
    for row, value in zip(rows, values, strict=True):
        observed = int(row["success_count_inferred"])
        episodes = int(row["episodes_from_figure"])
        if not 0 <= observed <= episodes == 130 or value != round(100 * observed / episodes, 1):
            raise ValueError(f"Inconsistent values read from the figure for {row['pair']}")

    style.RECORDS.clear()
    fig, (ax,) = style.layout(left=0.14, right=0.97, bottom=0.25, top=0.78)
    style.axis(ax)
    style.ticks(ax, (0, 25, 50, 75, 100))
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks(range(len(rows)), [row["model"] for row in rows])
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.bar(range(len(rows)), values, width=0.62, color=style.BLACK, edgecolor=style.BLACK,
           linewidth=0.40, zorder=3)
    for index, rate in enumerate(values):
        ax.annotate(f"≈{rate:.1f}%", (index, 100), xytext=(0, 8), textcoords="offset points",
                    ha="center", va="bottom", annotation_clip=False, clip_on=False)
    style.caption(ax, "DiTPA-τ main condition (n = 130 per model)")
    style.save(fig, out / "success_rate")
    style.write_report(out / "success-rate-coco-validation.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.out)
