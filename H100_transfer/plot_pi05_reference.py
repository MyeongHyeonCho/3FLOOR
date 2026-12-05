"""Draw the two π0.5 reference figures from the original paired 3FLOOR rollouts."""

import argparse
import json
from pathlib import Path

import coco_style as cs


STAGE3 = Path(__file__).resolve().parent / "source/3FLOOR/results/stage3"
CONDITIONS = ("base10", "M_40", "S6", "U_r4", "M_60", "S4")
CAPTIONS = {
    "pooled": "(a) Pooled",
    "libero_spatial": "(b) LIBERO-Spatial",
    "libero_10": "(c) LIBERO-10 subset",
}


def read_episodes():
    """Check paired task/initial-state/seed keys before computing each rate."""
    expected = {
        (suite, task, init, seed_offset + 100 * task + init)
        for suite, tasks, n_init, seed_offset in (
            ("libero_spatial", range(10), 10, 1000),
            ("libero_10", (0, 8, 9), 20, 5000),
        )
        for task in tasks
        for init in range(n_init)
    }
    rates = {}
    savings = {}
    for condition in CONDITIONS:
        records = [
            json.loads(line)
            for line in (STAGE3 / condition / "episodes.jsonl").read_text().splitlines()
        ]
        keys = {(r["suite"], r["task"], r["init"], r["seed"]) for r in records}
        if keys != expected or len(keys) != len(records):
            raise ValueError(f"Incomplete or unpaired Stage 3 episodes in {condition}")
        if any(type(r["success"]) is not bool for r in records):
            raise ValueError(f"Invalid success value in {condition}")
        for suite in CAPTIONS:
            outcomes = [r["success"] for r in records if suite == "pooled" or r["suite"] == suite]
            rates[condition, suite] = (sum(outcomes), len(outcomes))
        config = json.loads((STAGE3 / condition / "config.json").read_text())
        savings[condition] = 100 * config["saved_nominal"]
    return rates, savings


def success_plot(out, rates):
    fig, axes = cs.layout(3, left=.055, right=.982, bottom=.35, top=.92, gap=.05)
    for idx, (ax, (suite, label)) in enumerate(zip(axes, CAPTIONS.items())):
        cs.axis(ax, grid="y")
        counts = [rates[c, suite] for c in CONDITIONS]
        percentages = [100 * count / n for count, n in counts]
        xs = list(range(len(CONDITIONS)))
        ax.plot(xs, percentages, linestyle="none", marker="o", markersize=4.5, color=cs.BLACK)
        ax.set_xticks(xs, [f"{c}\n{k}/{n}" for c, (k, n) in zip(CONDITIONS, counts)])
        ax.set_xlim(-.5, len(xs) - .5)
        cs.ticks(ax, [80, 85, 90, 95, 100])
        if idx == 0:
            ax.set_ylabel("Success rate (%)", fontweight="bold")
        cs.caption(ax, label)
    cs.save(fig, out / "success_rates")


def tradeoff_plot(out, rates, savings):
    fig, (ax,) = cs.layout(1, left=.125, right=.978, bottom=.255, top=.93)
    cs.axis(ax, grid="both")
    # Offsets use points on the source canvas. A single series expresses the same
    # pooled statistic for six methods. The labels give its method and denominator.
    offsets = {
        "base10": (10, -13),
        "M_40": (9, 3),
        "S6": (-9, -7),
        "U_r4": (-9, 0),
        "M_60": (9, 0),
        "S4": (9, 0),
    }
    for condition in CONDITIONS:
        wins, n = rates[condition, "pooled"]
        position = savings[condition], 100 * wins / n
        ax.plot(*position, marker="o", linestyle="none", markersize=4.5, color=cs.BLACK)
        dx, dy = offsets[condition]
        ax.annotate(
            f"{condition} {wins}/{n}", position, xytext=(dx, dy),
            textcoords="offset points", va="center", ha="left" if dx > 0 else "right",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0},
        )
    ax.set_xlabel("Action expert MACs saved vs. base10 (%)", fontweight="bold")
    ax.set_ylabel("Pooled success rate (%)", fontweight="bold")
    ax.set_xticks([0, 20, 40, 60, 80])
    # A small horizontal margin keeps the base10 marker fully within the frame.
    ax.set_xlim(-3, 80)
    cs.ticks(ax, [90, 92, 94, 96, 98])
    cs.save(fig, out / "mac_success_tradeoff")


def render_reference(fig_dir):
    """Write the figures into the requested π0.5 reference directory."""
    out = Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    rates, savings = read_episodes()
    success_plot(out, rates)
    tradeoff_plot(out, rates, savings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fig_dir", type=Path, help="Destination for PNG and PDF files")
    render_reference(parser.parse_args().fig_dir)
