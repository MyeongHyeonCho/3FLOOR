#!/usr/bin/env python3
"""Render Jetson Thor median latency comparisons in CoCo Style Figure v1.6."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


SIZE_CM = (37.41, 12.42)
FONT_PT = 24
BLACK = "#000000"
WHITE = "#FFFFFF"
SPINE_PT = 1.20
GRID_PT = 0.60
BAR_EDGE_PT = 0.40
CONFIGS = {
    "naive_vla": ("Naive VLA", BLACK),
    "dense_const_time": ("Dense + const_time", "#FF0000"),
    "m40_reuse": ("M_40 reuse", "#FFC000"),
    "m40_const_time": ("M_40 + const_time", "#92D050"),
}
BASELINE = "naive_vla"
OPTIMIZED = "m40_const_time"


def read_medians(path, configs, field):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = {row["name"]: row for row in payload["configs"]}
    if len(rows) != len(payload["configs"]):
        raise ValueError(f"Duplicate configurations in {path}")
    medians, counts = [], []
    for name in configs:
        samples = np.asarray([item[field] for item in rows[name]["samples"]], dtype=float)
        if not samples.size or not np.isfinite(samples).all() or np.any(samples <= 0):
            raise ValueError(f"Invalid {field} samples for {name!r} in {path}")
        medians.append(float(np.median(samples)))
        counts.append(samples.size)
    return payload["metadata"], medians, counts


def resolve_font(font_files):
    for path in font_files:
        font_manager.fontManager.addfont(path)
    for family in ("Calibri", "Carlito", "Liberation Sans", "DejaVu Sans"):
        try:
            regular = font_manager.findfont(family, fallback_to_default=False)
            bold = font_manager.findfont(font_manager.FontProperties(family=[family], weight="bold"),
                                         fallback_to_default=False)
        except ValueError:
            continue
        if regular != bold:
            return family, {"regular": regular, "bold": bold}
    raise ValueError("No supported font family has both regular and bold faces")


def nice_ticks(maximum):
    steps = {multiple * 10.0**scale for multiple in (1, 2, 2.5, 5) for scale in range(-3, 6)}
    # Leave room for the 24 pt value label above the tallest bar, inside a nice tick.
    candidates = [(step * divisions, -divisions, step) for step in steps for divisions in (2, 3, 4)
                  if step * divisions >= maximum * 1.225]
    _, neg_divisions, step = min(candidates)
    return np.arange(1 - neg_divisions) * step


def captions(metadata, counts, conditions, scope):
    precision = metadata.get("precision", "")
    if precision == "bfloat16":
        precision = "BF16"
    hardware = f"Jetson Thor, {conditions}" if conditions else "Jetson Thor"
    mode = " ".join(part for part in (precision, metadata.get("mode")) if part)
    if "batch_size" in metadata:
        mode += f", batch {metadata['batch_size']}"
    details = [hardware, mode]
    if len(set(counts)) == 1:
        details.append(f"n = {counts[0]} per configuration")
    return scope, " · ".join(str(part) for part in details if part)


def boxed_legend(fig, ax, names):
    bounds = ax.get_position()
    height_in = fig.get_size_inches()[1]
    legend = fig.add_axes([bounds.x0, bounds.y1 + 0.10 / height_in, bounds.width, 0.60 / height_in])
    legend.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    for spine in legend.spines.values():
        spine.set(color=BLACK, linestyle="solid", linewidth=SPINE_PT, visible=True)
    labels = [legend.text(0, 0.5, CONFIGS[name][0], va="center", ha="left", transform=legend.transAxes)
              for name in names]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72
    inner_inset = SPINE_PT / 2 * px_per_pt
    glyph_stroke = BAR_EDGE_PT / 2 * px_per_pt
    glyph_width, label_pad = 11 * px_per_pt + 2 * glyph_stroke, 4 * px_per_pt
    glyph_height = 7 * px_per_pt / legend.bbox.height
    widths = [glyph_width + label_pad + label.get_window_extent(renderer).width for label in labels]
    gap = (legend.bbox.width - 2 * inner_inset - sum(widths)) / (len(widths) + 1)
    if gap < 6 * px_per_pt:
        raise ValueError("Legend labels cannot fit with CoCo minimum clearance")

    cursor = inner_inset + gap
    for name, label, width in zip(names, labels, widths):
        legend.add_patch(Rectangle(((cursor + glyph_stroke) / legend.bbox.width, (1 - glyph_height) / 2),
                                   (glyph_width - 2 * glyph_stroke) / legend.bbox.width, glyph_height,
                                   facecolor=CONFIGS[name][1], edgecolor=BLACK, linewidth=BAR_EDGE_PT,
                                   transform=legend.transAxes))
        label.set_x((cursor + glyph_width + label_pad) / legend.bbox.width)
        cursor += width + gap

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    actual_lefts = [patch.get_window_extent(renderer).x0 - glyph_stroke for patch in legend.patches]
    actual_rights = [label.get_window_extent(renderer).x1 for label in labels]
    actual_gaps = np.array(actual_lefts + [legend.bbox.x1 - inner_inset]) - np.array(
        [legend.bbox.x0 + inner_inset] + actual_rights)
    gaps_pt = actual_gaps / px_per_pt
    spine_align_pt = max(abs(legend.bbox.x0 - ax.bbox.x0), abs(legend.bbox.x1 - ax.bbox.x1)) / px_per_pt
    if np.ptp(gaps_pt) > 0.50 or spine_align_pt > 0.20:
        raise ValueError("Rendered legend fails CoCo spacing or alignment")
    if any(spine.get_linewidth() != SPINE_PT for axes in (ax, legend) for spine in axes.spines.values()):
        raise ValueError("Legend and plot strokes must be 1.20 pt")
    return legend, gaps_pt.tolist(), spine_align_pt


def validate(fig, ax, legend):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox.padded(-2 * fig.dpi / 72)
    plot = ax.bbox.padded(-fig.dpi / 72)
    ticks = ax.get_yticks()
    if not np.array_equal(ax.get_ylim(), ticks[[0, -1]]):
        raise ValueError("Y-axis limits do not match the outer major ticks")
    if not np.allclose(fig.get_size_inches() * 2.54, SIZE_CM):
        raise ValueError("Unexpected original canvas size")

    texts = [*fig.texts, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(),
             *ax.texts, *legend.texts]
    boxes = []
    annotations = set(ax.texts)
    for artist in texts:
        if not artist.get_text():
            continue
        if artist.get_fontsize() != FONT_PT or artist.get_color() != BLACK:
            raise ValueError(f"Unexpected text style for {artist.get_text()!r}")
        box = artist.get_window_extent(renderer)
        boundary = plot if artist in annotations else canvas
        if not (boundary.contains(box.x0, box.y0) and boundary.contains(box.x1, box.y1)):
            raise ValueError(f"Text exceeds its bounds: {artist.get_text()!r}")
        boxes.append((artist.get_text(), box))
    for (first, first_box), (second, second_box) in combinations(boxes, 2):
        if first_box.overlaps(second_box):
            raise ValueError(f"Overlapping labels {first!r} and {second!r}")


def draw(path, output, conditions, expert):
    names = tuple(CONFIGS) if expert else (BASELINE, OPTIMIZED)
    field = "expert_ms" if expert else "total_ms"
    metadata, medians, counts = read_medians(path, names, field)
    labels = ["None", "const_time", "M_40", "M_40 + const_time"] if expert else ["Before", "After"]
    if len(set(counts)) > 1:
        labels = [f"{label}\n({count} requests)" for label, count in zip(labels, counts)]

    fig, ax = plt.subplots(figsize=tuple(cm / 2.54 for cm in SIZE_CM), dpi=300)
    fig.subplots_adjust(left=0.125, right=0.95, top=0.812, bottom=0.34)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set(color=BLACK, linestyle="solid", linewidth=SPINE_PT, visible=True)
    ax.bar(np.arange(len(names)), medians, width=0.74, color=[CONFIGS[name][1] for name in names],
           edgecolor=BLACK, linewidth=BAR_EDGE_PT, zorder=3)

    ax.set_xticks(np.arange(len(names)), labels)
    ax.set_xlabel("Configuration", labelpad=6)
    ax.set_ylabel("Median action expert\nlatency (ms)" if expert else "Median E2E\nlatency (ms)", labelpad=10)
    ax.tick_params(axis="both", which="major", length=0, pad=6)
    ax.minorticks_off()
    ticks = nice_ticks(max(medians))
    ax.set_yticks(ticks)
    ax.margins(y=0)
    ax.set_ylim(ticks[0], ticks[-1], auto=False)
    ax.grid(True, axis="y", which="major", color=BLACK, linestyle=(0, (3.5, 3.5)), linewidth=GRID_PT, alpha=1)
    for endpoint in (0, -1):
        ax.get_ygridlines()[endpoint].set_visible(False)

    baseline = medians[0]
    for idx, latency in enumerate(medians):
        label = f"{latency:.2f}"
        if idx:
            change = 100 * (latency / baseline - 1)
            label += f"  ({change:+.1f}%)".replace("-", "−")
        ax.annotate(label, (idx, latency), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.6})

    scope = ("10-step denoising · CUDA events during inference · π0.5 LIBERO" if expert
             else "Observation to CPU action chunk · wall-clock · 10-step π0.5 LIBERO")
    scope_caption, detail_caption = captions(metadata, counts, conditions, scope)
    fig.text(0.125, 0.084, scope_caption, va="bottom")
    fig.text(0.125, 0.015, detail_caption, va="bottom")
    legend, legend_gaps_pt, legend_spine_offset_pt = boxed_legend(fig, ax, names)
    validate(fig, ax, legend)

    title = "Median action expert latency" if expert else "Median end-to-end inference latency"
    fig.savefig(output.with_suffix(".pdf"), metadata={"Title": title})
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(json.dumps({"figure": output.name, "size_cm": SIZE_CM, "font_pt": FONT_PT, "major_y_ticks": ticks.tolist(),
                      "y_limits": ax.get_ylim(), "colors": [CONFIGS[name][1] for name in names],
                      "legend_gap_pt": legend_gaps_pt, "legend_spine_offset_pt": legend_spine_offset_pt,
                      "renderer_qa": "pass"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2e", type=Path, help="End-to-end samples JSON")
    parser.add_argument("--expert", type=Path, help="CUDA-event action expert samples JSON")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--e2e-conditions", help="End-to-end measurement conditions shown in the figure")
    parser.add_argument("--expert-conditions", help="Action expert measurement conditions shown in the figure")
    parser.add_argument("--font-file", type=Path, action="append", default=[], help="Register a local Calibri face")
    args = parser.parse_args()
    if args.e2e is None and args.expert is None:
        parser.error("pass --e2e, --expert, or both")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    local_fonts = Path(__file__).resolve().parent / "assets" / "fonts"
    family, fonts = resolve_font(args.font_file or sorted(local_fonts.glob("*.ttf")))
    print(json.dumps({"font_family": family, "font_files": fonts}))
    style = {
        "font.family": family, "font.size": FONT_PT, "axes.labelweight": "bold", "axes.labelsize": FONT_PT,
        "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "text.color": BLACK, "axes.labelcolor": BLACK,
        "xtick.color": BLACK, "ytick.color": BLACK, "axes.facecolor": WHITE, "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE, "savefig.transparent": False, "pdf.fonttype": 42, "lines.scale_dashes": False,
    }
    with plt.rc_context(style):
        if args.e2e is not None:
            draw(args.e2e, args.output_dir / "e2e-before-after", args.e2e_conditions, expert=False)
        if args.expert is not None:
            draw(args.expert, args.output_dir / "action-expert-latency", args.expert_conditions, expert=True)


if __name__ == "__main__":
    main()
