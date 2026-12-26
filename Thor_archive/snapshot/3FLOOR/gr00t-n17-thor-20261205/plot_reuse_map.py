#!/usr/bin/env python3
"""Render the published RoboCasa static DiT reuse plan without rerunning inference."""

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

from plot_latency import BLACK, FONT_PT, SPINE_PT, WHITE, resolve_font, style_axes

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "plots/robocasa/dit-reuse-map"
SIZE_CM = (37.41, 42.0)  # Extra height for 32 layer labels at 24 pt.
BRANCHES = ("attn", "mlp")
REUSE = "#0070C0"
COMPUTE = "#EBEBE8"


def draw_legend(fig, plot):
    bounds = plot.get_position()
    legend = fig.add_axes((bounds.x0, 0.885, bounds.width, 0.036))
    legend.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    style_axes(legend)
    labels = [legend.text(0, 0.5, label, va="center") for label in ("Reuse", "Compute")]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    point = fig.dpi / 72
    border = SPINE_PT / 2 * point
    glyph = 12 * point
    pad = 5 * point
    widths = [glyph + pad + label.get_window_extent(renderer).width for label in labels]
    gap = (legend.bbox.width - 2 * border - sum(widths)) / (len(labels) + 1)
    cursor = border + gap
    for label, color, width in zip(labels, (REUSE, COMPUTE), widths):
        legend.add_patch(Rectangle((cursor / legend.bbox.width, 0.35), glyph / legend.bbox.width,
                                   0.30, facecolor=color, linewidth=0))
        label.set_x((cursor + glyph + pad) / legend.bbox.width)
        cursor += width + gap
    return legend, gap


def validate(fig, plot, legend, gap):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox.padded(-2 * fig.dpi / 72)
    artists = [*fig.texts, plot.xaxis.label, plot.yaxis.label, *plot.get_xticklabels(),
               *plot.get_yticklabels(), *legend.texts]
    boxes = [artist.get_window_extent(renderer) for artist in artists]
    if any(not (canvas.contains(box.x0, box.y0) and canvas.contains(box.x1, box.y1)) for box in boxes):
        raise ValueError("A label extends outside the canvas")
    if any(a.overlaps(b) for a, b in combinations(boxes, 2)):
        raise ValueError("Labels overlap")
    if (legend.bbox.x0, legend.bbox.x1) != (plot.bbox.x0, plot.bbox.x1):
        raise ValueError("Legend and plot borders do not align")
    border = SPINE_PT / 2 * fig.dpi / 72
    starts = [patch.get_window_extent(renderer).x0 for patch in legend.patches]
    ends = [label.get_window_extent(renderer).x1 for label in legend.texts]
    gaps = [start - end for start, end in zip([*starts, legend.bbox.x1 - border],
                                               [legend.bbox.x0 + border, *ends])]
    if any(abs(value - gap) > 0.5 * fig.dpi / 72 for value in gaps):
        raise ValueError("Legend item gaps are uneven")


def main():
    result = json.loads((ROOT / "results/robocasa_24.json").read_text(encoding="utf-8"))
    plan = result["plan"]
    chosen = {tuple(cell) for cell in plan["cells"]}
    probes = {tuple(probe["cell"]) for probe in plan["probes"]}
    steps = range(plan["num_steps"])
    layers = range(max(layer for _, layer, _ in probes) + 1)
    protected = set(plan["protected_steps"])
    eligible = set(product((step for step in steps if step not in protected), layers, BRANCHES))
    if probes != eligible or not chosen <= probes or len(chosen) != len(plan["cells"]):
        raise ValueError("Invalid reuse map in benchmark result")
    branch_counts = Counter(branch for _, _, branch in chosen)
    step_counts = Counter(step for step, _, _ in chosen)
    step_total = len(layers) * len(BRANCHES)
    font, _ = resolve_font(sorted((ROOT / "assets/fonts").glob("*.ttf")))
    style = {"font.family": font, "font.size": FONT_PT, "axes.labelweight": "bold",
             "text.color": BLACK, "figure.facecolor": WHITE, "axes.facecolor": WHITE,
             "savefig.facecolor": WHITE, "pdf.fonttype": 42}

    with plt.rc_context(style):
        fig = plt.figure(figsize=tuple(cm / 2.54 for cm in SIZE_CM), dpi=300)
        plot = fig.add_axes((0.11, 0.122, 0.845, 0.708))
        style_axes(plot)
        plot.xaxis.tick_top()
        plot.xaxis.set_label_position("top")
        plot.set(xticks=[step + 0.5 for step in steps], xticklabels=list(steps),
                 yticks=[layer + 0.5 for layer in layers], yticklabels=[f"L{layer}" for layer in layers],
                 xlim=(0, len(steps)), ylim=(len(layers), 0))
        plot.set_xlabel("Denoising step", labelpad=7)
        plot.set_ylabel("DiT layer", labelpad=13)
        for step, layer, branch in product(steps, layers, BRANCHES):
            y = layer + (0.065 if branch == "attn" else 0.53)
            fill = REUSE if (step, layer, branch) in chosen else COMPUTE
            plot.add_patch(Rectangle((step + 0.045, y), 0.91, 0.405, facecolor=fill, linewidth=0))

        bounds = plot.get_position()
        fig.text(bounds.x0, 0.975, "GR00T N1.7 BC2 · RoboCasa DiT reuse map", weight="bold")
        fig.text(bounds.x0, 0.945,
                 f"{len(chosen)} of {len(steps) * step_total} branches reused "
                 f"({branch_counts['attn']} attention, {branch_counts['mlp']} MLP) · "
                 f"{plan['nominal_mac_saving']:.2%} nominal branch MAC saving")
        fig.text(bounds.x0, 0.095, "Reused", ha="right")
        for step in steps:
            center = bounds.x0 + bounds.width * (step + 0.5) / len(steps)
            fig.text(center, 0.095, f"{step_counts[step]}/{step_total}", ha="center")
        fig.text(bounds.x0, 0.056, "Each layer and step shows attention above MLP.")
        fig.text(bounds.x0, 0.027,
                 f"Calibration used {len(plan['calibration_indices'])} simulator reset observations.")

        legend, gap = draw_legend(fig, plot)
        validate(fig, plot, legend, gap)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT.with_suffix(".pdf"))
        fig.savefig(OUTPUT.with_suffix(".png"), dpi=300)
        plt.close(fig)
        print(f"{font} {FONT_PT} pt, renderer QA passed, saved {OUTPUT}")


if __name__ == "__main__":
    main()
