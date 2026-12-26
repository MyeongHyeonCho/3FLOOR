#!/usr/bin/env python3
"""Render GR00T N1.7 Thor latency samples in CoCo Style Figure v1.6."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np


SIZE_CM = (37.41, 12.42)
WIDE_SIZE_CM = (74.83, 13.13)
FONT_PT = 24
BLACK = "#000000"
WHITE = "#FFFFFF"
SPINE_PT = 1.20
GRID_PT = 0.60
BAR_EDGE_PT = 0.40
CONFIGS = {
    "naive_vla": ("Naive VLA", BLACK),
    "dense_const_time": ("Dense + const_time", "#FF0000"),
    "reuse": ("DiT reuse", "#FFC000"),
    "reuse_const_time": ("DiT reuse + const_time", "#92D050"),
}
BASELINE = "naive_vla"
OPTIMIZED = "reuse_const_time"
LINE_STYLES = ("-", (0, (6, 3)), (0, (2, 2)), (0, (6, 2, 2, 2)))


def read_samples(paths):
    fields = ("total_ms", "expert_ms")
    grouped = {field: {name: [] for name in CONFIGS} for field in fields}
    metadata = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = {row["name"]: row for row in payload["configs"]}
        if len(rows) != len(payload["configs"]):
            raise ValueError(f"Duplicate configurations in {path}")
        counts = {len(rows[name]["samples"]) for name in CONFIGS}
        if len(counts) != 1 or not next(iter(counts)):
            raise ValueError(f"Expected nonempty, matched sample counts in {path}")
        sample_keys = [(item.get("iteration"), item.get("input_index")) for item in rows[BASELINE]["samples"]]
        if any([(item.get("iteration"), item.get("input_index")) for item in rows[name]["samples"]] != sample_keys
               for name in CONFIGS):
            raise ValueError(f"No matched native and optimized requests in {path}")
        for field, samples in grouped.items():
            for name in CONFIGS:
                durations = np.asarray([item[field] for item in rows[name]["samples"]], dtype=float)
                if not np.isfinite(durations).all() or np.any(durations <= 0):
                    raise ValueError(f"Invalid {field} samples for {name!r} in {path}")
                samples[name].append(durations)
        metadata.append(payload["metadata"])
    for key in ("device", "precision", "mode", "batch_size", "num_steps"):
        if any(item.get(key) != metadata[0].get(key) for item in metadata[1:]):
            raise ValueError(f"Cannot pool latency samples with different {key} settings")
    return metadata[0], {field: {name: np.concatenate(parts) for name, parts in samples.items()}
                         for field, samples in grouped.items()}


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


def captions(metadata, count, conditions, dataset, scope):
    precision = metadata.get("precision", "")
    if precision in ("bfloat16", "torch.bfloat16"):
        precision = "BF16"
    hardware = f"Jetson Thor, {conditions}" if conditions else "Jetson Thor"
    mode = " ".join(part for part in (precision, metadata.get("mode", "eager")) if part)
    details = [hardware, f"{mode}, batch {metadata.get('batch_size', 1)}", f"n = {count}/config"]
    return f"GR00T N1.7 · {dataset} · {scope}", " · ".join(details)


def boxed_legend(fig, ax, names, line_styles=None):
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
        if line_styles:
            legend.plot(np.array([cursor, cursor + glyph_width]) / legend.bbox.width, [0.5, 0.5],
                        color=CONFIGS[name][1], linewidth=2.6, linestyle=line_styles[name],
                        solid_capstyle="butt", dash_capstyle="butt", transform=legend.transAxes)
        else:
            legend.add_patch(Rectangle(((cursor + glyph_stroke) / legend.bbox.width, (1 - glyph_height) / 2),
                                       (glyph_width - 2 * glyph_stroke) / legend.bbox.width, glyph_height,
                                       facecolor=CONFIGS[name][1], edgecolor=BLACK, linewidth=BAR_EDGE_PT,
                                       transform=legend.transAxes))
        label.set_x((cursor + glyph_width + label_pad) / legend.bbox.width)
        cursor += width + gap

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if line_styles:
        actual_lefts = [line.get_window_extent(renderer).x0 for line in legend.lines]
    else:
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


def validate(fig, ax, legend, size_cm, table=None):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox.padded(-2 * fig.dpi / 72)
    plot = ax.bbox.padded(-fig.dpi / 72)
    ticks = ax.get_yticks()
    if not np.array_equal(ax.get_ylim(), ticks[[0, -1]]):
        raise ValueError("Y-axis limits do not match the outer major ticks")
    if not np.allclose(fig.get_size_inches() * 2.54, size_cm):
        raise ValueError("Unexpected original canvas size")

    texts = [*fig.texts, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(),
             *ax.texts, *legend.texts]
    if table is not None:
        texts.extend(table.texts)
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


def export(fig, ax, legend, gaps, offset, output, size_cm, table=None):
    validate(fig, ax, legend, size_cm, table)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(json.dumps({"figure": output.name, "size_cm": size_cm, "font_pt": FONT_PT,
                      "major_y_ticks": ax.get_yticks().tolist(), "y_limits": ax.get_ylim(),
                      "legend_gap_pt": gaps, "legend_spine_offset_pt": offset, "renderer_qa": "pass"}))


def style_axes(ax):
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set(color=BLACK, linestyle="solid", linewidth=SPINE_PT, visible=True)
    ax.tick_params(axis="both", which="major", length=0, pad=6)
    ax.minorticks_off()


def set_yaxis(ax, ticks):
    ax.set_yticks(ticks)
    ax.margins(y=0)
    ax.set_ylim(ticks[0], ticks[-1], auto=False)
    ax.grid(True, axis="y", which="major", color=BLACK, linestyle=(0, (3.5, 3.5)), linewidth=GRID_PT, alpha=1)
    for endpoint in (0, -1):
        ax.get_ygridlines()[endpoint].set_visible(False)


def draw_bars(metadata, samples, output, conditions, dataset, expert):
    names = tuple(CONFIGS) if expert else (BASELINE, OPTIMIZED)
    field = "expert_ms" if expert else "total_ms"
    medians = [float(np.median(samples[field][name])) for name in names]
    labels = ["None", "const_time", "Reuse", "Reuse + const_time"] if expert else ["Before", "After"]

    fig, ax = plt.subplots(figsize=tuple(cm / 2.54 for cm in SIZE_CM), dpi=300)
    fig.subplots_adjust(left=0.125, right=0.95, top=0.812, bottom=0.34)
    style_axes(ax)
    ax.bar(np.arange(len(names)), medians, width=0.74, color=[CONFIGS[name][1] for name in names],
           edgecolor=BLACK, linewidth=BAR_EDGE_PT, zorder=3)

    ax.set_xticks(np.arange(len(names)), labels)
    ax.set_xlabel("Configuration", labelpad=6)
    ax.set_ylabel("Median action expert\nlatency (ms)" if expert else "Median E2E\nlatency (ms)", labelpad=10)
    set_yaxis(ax, nice_ticks(max(medians)))

    baseline = medians[0]
    for idx, latency in enumerate(medians):
        label = f"{latency:.2f}"
        if idx:
            change = 100 * (latency / baseline - 1)
            label += f"  ({change:+.1f}%)".replace("-", "−")
        ax.annotate(label, (idx, latency), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.6})

    steps = metadata.get("num_steps")
    scope = "E2E wall-clock"
    if expert:
        scope = f"{steps}-step denoising (CUDA events)" if steps is not None else "Denoising (CUDA events)"
    scope_caption, detail_caption = captions(metadata, samples[field][BASELINE].size, conditions, dataset, scope)
    fig.text(0.125, 0.084, scope_caption, va="bottom")
    fig.text(0.125, 0.015, detail_caption, va="bottom")
    legend, gaps, offset = boxed_legend(fig, ax, names)
    export(fig, ax, legend, gaps, offset, output, SIZE_CM)


def distribution_ticks(low, high):
    options = []
    for step in sorted({multiple * 10.0**scale for multiple in (1, 2, 2.5, 5) for scale in range(-3, 6)}):
        start = int(np.floor(low / step))
        end = int(np.ceil(high / step))
        if 2 <= end - start <= 4:
            options.append(((end - start) * step, step, start, end))
    if not options:
        raise ValueError("Cannot choose a valid latency distribution range")
    _, step, start, end = min(options)
    return step * np.arange(start, end + 1)


def draw_distribution(metadata, samples, output, conditions, dataset):
    names = tuple(CONFIGS)
    series = [np.sort(samples["total_ms"][name]) for name in names]
    low, high = min(values[0] for values in series), max(values[-1] for values in series)
    margin = max((high - low) * 0.02, high * 0.001)
    ticks = distribution_ticks(max(0, low - margin), high + margin)

    fig = plt.figure(figsize=tuple(cm / 2.54 for cm in WIDE_SIZE_CM), dpi=300)
    ax = fig.add_axes((0.071, 0.37, 0.48, 0.465))
    table = fig.add_axes((0.60, 0.37, 0.36, 0.465))
    style_axes(ax)
    ax.tick_params(axis="x", pad=16)
    set_yaxis(ax, np.linspace(0, 100, 5))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0], ticks[-1], auto=False)
    ax.set_xlabel("End-to-end latency (ms)", labelpad=10)
    ax.set_ylabel("Cumulative requests (%)", labelpad=11)
    line_styles = dict(zip(names, LINE_STYLES))
    for name, values in zip(names, series):
        y = np.r_[0, 100 * np.arange(1, values.size + 1) / values.size, 100]
        ax.step(np.r_[ticks[0], values, ticks[-1]], y, where="post", linewidth=2.6,
                color=CONFIGS[name][1], linestyle=line_styles[name])

    table.set_axis_off()
    columns = (0, 0.65, 0.81, 0.995)
    headings = ("Configuration", "p50 (ms)", "p90 (ms)", "Δ p50")
    for column, heading in zip(columns, headings):
        table.text(column, 0.94, heading, ha="left" if column == 0 else "right",
                   va="center", fontweight="bold", transform=table.transAxes)
    ref = np.median(series[0])
    for index, (name, values) in enumerate(zip(names, series)):
        y = 0.74 - index * 0.2
        median, p90 = np.percentile(values, (50, 90))
        delta = "—" if not index else f"{100 * (median / ref - 1):+.1f}%".replace("-", "−")
        row = (CONFIGS[name][0], f"{median:.2f}", f"{p90:.2f}", delta)
        for column, value in zip(columns, row):
            table.text(column, y, value, ha="left" if column == 0 else "right",
                       va="center", transform=table.transAxes)
        table.plot([0, 1], [y + 0.1, y + 0.1], linewidth=GRID_PT, color=BLACK, transform=table.transAxes)
    scope, detail = captions(metadata, series[0].size, conditions, dataset, "E2E wall-clock")
    fig.text(0.071, 0.082, scope, va="bottom")
    fig.text(0.071, 0.014, detail, va="bottom")
    legend, gaps, offset = boxed_legend(fig, ax, names, line_styles=line_styles)
    export(fig, ax, legend, gaps, offset, output, WIDE_SIZE_CM, table=table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="Raw measured result JSONs to pool")
    parser.add_argument("--dataset", required=True, help="Dataset label displayed in the figure")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--conditions", help="Jetson Thor power or sharing details")
    parser.add_argument("--font-file", type=Path, action="append", default=[], help="Register a local Calibri face")
    args = parser.parse_args()
    metadata, samples = read_samples(args.results)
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
        draw_distribution(metadata, samples, args.output_dir / "latency-comparison", args.conditions, args.dataset)
        draw_bars(metadata, samples, args.output_dir / "e2e-before-after", args.conditions, args.dataset, expert=False)
        draw_bars(metadata, samples, args.output_dir / "action-expert-latency", args.conditions, args.dataset, expert=True)


if __name__ == "__main__":
    main()
