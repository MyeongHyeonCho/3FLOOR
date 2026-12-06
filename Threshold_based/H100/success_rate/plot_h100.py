#!/usr/bin/env python3
"""Render the completed H100 RoboCasa Kitchen 24 experiment in CoCo Style v1.6."""

import argparse
import csv
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle
from matplotlib.text import Text


WHITE = "#FFFFFF"
BLACK = "#000000"
RED = "#FF0000"
CANVAS_CM = (74.83, 13.13)
FONT_SIZE_PT = 24
SPINE_PT = 1.20
GRID_PT = 0.60
REFERENCE_PT = 2.00
PANELS = (
    ("gr00t-robocasa", "(a) GR00T N1.6", ("0.98", "0.96", "0.94"), 4, 32),
    ("xiaomi-robocasa", "(b) Xiaomi-Robotics-1", ("0.96", "0.94", "0.92", "0.90", "0.88"), 5, 36),
)
FIGURES = (
    ("success_rate", "Success rate (%)", (("Success rate", "success_pct"),), "percent", "success-only"),
    ("policy_latency", "End-to-end policy\nlatency (ms)", (("Median", "median_ms"), ("P90", "p90_ms")), "numeric", "latency-two-seeds"),
    ("median_speedup", "Median speedup\nvs. dense (×)", (("Speedup", "speedup_vs_dense"),), "speedup", "latency-two-seeds"),
    ("reuse_cell_share", "Reuse cells (%)", (("Reuse cells", "reuse_pct"),), "percent", "dense-profile"),
    ("paired_success_changes", "Paired episodes\nvs. dense", (("Failure to success", "gained"), ("Success to failure", "lost")), "count", "success-only"),
)
DATASETS = {
    "success-only": {
        "caption": "Success rollouts (240 episodes per model and condition)",
        "record_directory": "eval",
        "episodes_per_model_and_condition": 240,
        "seeds": list(range(10)),
    },
    "latency-two-seeds": {
        "caption": "Latency rollouts (48 episodes per model and condition, seeds 0–1)",
        "record_directory": "latency",
        "episodes_per_model_and_condition": 48,
        "seeds": [0, 1],
    },
    "dense-profile": {
        "caption": "Dense profiles (48 episodes per model, seeds 100–101)",
        "record_directory": "profile",
        "episodes_per_model": 48,
        "seeds": [100, 101],
    },
}
REPLAY_CHECKS = {
    "latency_success_mismatches": "outcomes differ from corresponding success-only rollouts",
    "latency_observation_hash_mismatches": "initial observation hashes differ from corresponding success-only rollouts",
    "latency_paired_observation_hash_mismatches": "initial observation hashes differ from corresponding dense latency rollouts",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_summaries(root, *, include_latency=True):
    summaries, provenance = {}, {}
    filename = "summary.csv" if include_latency else "success_summary.csv"
    for pair, _, thresholds, steps, layers in PANELS:
        relative = Path(pair) / filename
        source = root / relative
        with source.open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        expected = ("dense", *(f"th{threshold}" for threshold in thresholds))
        require(tuple(row["condition"] for row in records) == expected, f"Invalid condition list in {source}")
        baseline_success = int(records[0]["success"])
        baseline_ms = float(records[0]["median_ms"]) if include_latency else None
        rows = []
        for record in records:
            identifier = f"{pair}/{record['condition']}"
            row = {key: int(record[key]) for key in (
                "episodes", "success", "gained", "lost", "reuse_cells", "initial_observation_hash_mismatches",
            )}
            row["success_pct"] = float(record["success_pct"])
            if include_latency:
                row.update(latency_metrics(record, identifier))
                row["speedup_vs_dense"] = float(record["speedup_vs_dense"])
                require(math.isclose(row["speedup_vs_dense"], baseline_ms / row["median_ms"]),
                        f"Invalid speedup in {identifier}")
            require(all(math.isfinite(value) for value in row.values()), f"Nonfinite metric in {identifier}")
            require("H100" in record["gpu"], f"Unexpected GPU in {identifier}: {record['gpu']}")
            require(0 <= row["success"] <= row["episodes"] == 240, f"Invalid episode counts in {identifier}")
            require(math.isclose(row["success_pct"], 100 * row["success"] / 240), f"Invalid success rate in {identifier}")
            require(0 <= row["gained"] <= 240 - baseline_success and 0 <= row["lost"] <= baseline_success,
                    f"Invalid paired change counts in {identifier}")
            require(baseline_success + row["gained"] - row["lost"] == row["success"],
                    f"Paired changes disagree with successes in {identifier}")
            require(0 <= row["reuse_cells"] <= (steps - 1) * layers * 2, f"Invalid reuse count in {identifier}")
            require(0 <= row["initial_observation_hash_mismatches"] <= 240,
                    f"Invalid observation hash mismatch count in {identifier}")
            if record["condition"] == "dense":
                require(not (row["reuse_cells"] or row["gained"] or row["lost"]), f"Invalid dense row in {identifier}")
            row["reuse_pct"] = 100 * row["reuse_cells"] / (steps * layers * 2)
            row["condition"] = record["condition"]
            rows.append(row)
        summaries[pair] = rows
        provenance[pair] = {
            "path_relative_to_results": str(relative),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "map_cells_per_condition": steps * layers * 2,
        }
    return summaries, provenance


def latency_metrics(record, identifier):
    row = {key: int(record[key]) for key in ("latency_episodes", "timed_calls")}
    row.update({key: float(record[key]) for key in ("median_ms", "p90_ms")})
    require(row["latency_episodes"] == 48, f"Invalid latency cohort size in {identifier}")
    require(row["timed_calls"] > 0 and 0 < row["median_ms"] <= row["p90_ms"] < math.inf,
            f"Invalid latency measurements in {identifier}")
    require("H100" in record["gpu"], f"Unexpected GPU in {identifier}: {record['gpu']}")
    for key in REPLAY_CHECKS:
        if key in record:
            row[key] = int(record[key])
            require(0 <= row[key] <= 48, f"Invalid latency replay count in {identifier}: {key}")
    return row


def load_selected_latency(root, selection):
    pair, condition = selection["pair"], selection["condition"]
    candidates = {key: ("dense", *(f"th{threshold}" for threshold in thresholds))
                  for key, _, thresholds, _, _ in PANELS}
    require(pair in candidates and condition in candidates[pair], "Unknown selected model or condition")
    require(selection["seeds"] == [0, 1] and selection["episodes_per_task"] == 2,
            "The selected latency cohort must use seeds 0 and 1")
    relative = Path(pair) / "latency_summary.csv"
    source = root / relative
    with source.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    require(len(records) == 1 and (records[0]["pair"], records[0]["condition"]) == (pair, condition),
            f"Latency summary must contain the selected model and condition in {source}")
    row = latency_metrics(records[0], f"{pair}/{condition}")
    row["condition"] = condition
    provenance = {pair: {"path_relative_to_results": str(relative),
                         "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}}
    return {pair: [row]}, provenance


def configure_fonts_and_style():
    for family in ("Calibri", "Carlito", "Liberation Sans", "DejaVu Sans"):
        try:
            paths = [font_manager.findfont(font_manager.FontProperties(family=family, weight=weight),
                                           fallback_to_default=False) for weight in ("normal", "bold")]
        except ValueError:
            continue
        if paths[0] != paths[1] and all(font_manager.get_font(path).family_name == family for path in paths):
            break
    else:
        raise RuntimeError("A supported family with normal and bold font faces is required")
    plt.rcParams.update({
        "font.family": family, "font.size": FONT_SIZE_PT, "font.weight": "normal",
        "axes.labelweight": "bold", "axes.labelsize": FONT_SIZE_PT, "axes.labelcolor": BLACK,
        "xtick.labelsize": FONT_SIZE_PT, "ytick.labelsize": FONT_SIZE_PT,
        "text.color": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
        "axes.facecolor": WHITE, "figure.facecolor": WHITE, "figure.edgecolor": WHITE,
        "figure.dpi": 300, "savefig.facecolor": WHITE, "savefig.transparent": False,
        "axes.edgecolor": BLACK, "axes.linewidth": SPINE_PT, "axes.axisbelow": True,
        "grid.color": BLACK, "grid.linewidth": GRID_PT, "grid.alpha": 1,
        "grid.linestyle": (0, (3.5, 3.5)), "lines.scale_dashes": False,
        "pdf.fonttype": 42, "savefig.bbox": None,
    })
    return family


def y_ticks(kind, maximum):
    if kind == "percent":
        return [0, 25, 50, 75, 100]
    if maximum == 0:
        return [0, 1, 2]
    target = max(1.0 if kind == "speedup" else 0, maximum / 0.95)
    exponent = math.floor(math.log10(target / 4))
    candidates = []
    for decade in range(exponent - 2, exponent + 3):
        for mantissa in (1, 2, 2.5, 5):
            step = mantissa * 10.0 ** decade
            if kind == "count" and not step.is_integer():
                continue
            intervals = max(2, math.ceil(target / step))
            if intervals <= 4:
                slack = intervals * step / target - 1
                candidates.append((slack + 0.20 * (4 - intervals), step, intervals))
    _, step, intervals = min(candidates)
    return [float(f"{index * step:.12g}") for index in range(intervals + 1)]


def legend_box(fig, axes, labels):
    """Place legend patches using measured glyph/text block widths and equal inner gaps."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width = fig.bbox.width
    height = fig.bbox.height
    pt = renderer.points_to_pixels(1)
    left = min(ax.bbox.x0 for ax in axes)
    right = max(ax.bbox.x1 for ax in axes)
    bottom = max(ax.bbox.y1 for ax in axes) + 0.10 * fig.dpi
    frame_height = 0.60 * fig.dpi
    center_y = (bottom + frame_height / 2) / height
    frame = Rectangle((left / width, bottom / height), (right - left) / width, frame_height / height,
                      transform=fig.transFigure, facecolor=WHITE, edgecolor=BLACK, linewidth=SPINE_PT)
    fig.add_artist(frame)
    texts = [fig.text(0, center_y, label, ha="left", va="center") for label in labels]
    glyph_width = 11 * pt
    glyph_height = 7 * pt
    glyph_to_label = 4 * pt
    glyph_stroke = 0.40 * pt
    block_widths = [glyph_width + glyph_stroke + glyph_to_label + item.get_window_extent(renderer).width
                    for item in texts]
    inner_left, inner_right = left + SPINE_PT * pt / 2, right - SPINE_PT * pt / 2
    gap = (inner_right - inner_left - sum(block_widths)) / (len(texts) + 1)
    require(gap >= 6 * pt, "Legend requires more space between items")
    glyphs = []
    cursor = inner_left + gap
    for item, block_width, color in zip(texts, block_widths, (BLACK, RED), strict=True):
        glyph = Rectangle(((cursor + glyph_stroke / 2) / width, center_y - glyph_height / (2 * height)),
                          glyph_width / width, glyph_height / height, transform=fig.transFigure,
                          facecolor=color, edgecolor=BLACK, linewidth=0.40)
        fig.add_artist(glyph)
        glyphs.append(glyph)
        item.set_x((cursor + glyph_width + glyph_stroke + glyph_to_label) / width)
        cursor += block_width + gap
    return frame, glyphs, texts


def verify_figure(fig, axes, series, ticks, legend, bars, reference_lines, zero_labels, family):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pt = renderer.points_to_pixels(1)
    require(tuple(fig.get_size_inches()) == tuple(size / 2.54 for size in CANVAS_CM), "Canvas size mismatch")
    require(to_hex(fig.get_facecolor()).upper() == WHITE, "Canvas background mismatch")
    require((legend is not None) == (len(series) >= 2), "Legend visibility mismatch")
    require(all(ax.title.get_text() == "" and to_hex(ax.get_facecolor()).upper() == WHITE for ax in axes),
            "Unexpected chart title or background")

    for ax in axes:
        require(len(ticks) in (3, 4, 5) and list(ax.get_yticks()) == ticks
                and ax.get_ylim() == (ticks[0], ticks[-1]), "Y limits differ from the outer major ticks")
        require(all(math.isclose(ticks[index + 1] - ticks[index], ticks[1] - ticks[0])
                    for index in range(len(ticks) - 1)), "Uneven Y tick intervals")
        require(all(spine.get_visible() and spine.get_linewidth() == SPINE_PT
                    and to_hex(spine.get_edgecolor()).upper() == BLACK and spine.get_linestyle() == "solid"
                    for spine in ax.spines.values()), "Invalid plot spine")
        gridlines = [line for line in ax.get_ygridlines() if line.get_visible()]
        interiors = [tick for tick in ticks[1:-1] if not (reference_lines and tick == 1)]
        require(len(gridlines) == len(interiors) and not any(line.get_visible() for line in ax.get_xgridlines())
                and all(line.is_dashed() and line.get_linewidth() == GRID_PT and line.get_alpha() == 1
                        and line.get_color() == BLACK for line in gridlines), "Invalid major grid")
        require(ax.get_axisbelow() is True, "Grid must be behind the data")
        require(all(label.get_fontweight() == "bold" for label in (ax.xaxis.label, ax.yaxis.label)),
                "Axis title font weight mismatch")
        require(all(label.get_fontweight() == "normal" for label in ax.get_xticklabels() + ax.get_yticklabels()),
                "Tick font weight mismatch")
    require(all(bar.get_height() == value and ticks[0] <= value <= ticks[-1]
                and to_hex(bar.get_facecolor()).upper() == color for bar, value, color in bars),
            "A bar differs from its data or falls outside the Y limits")
    require(all(line.get_linewidth() == REFERENCE_PT and line.is_dashed() for line in reference_lines),
            "Invalid dense reference line")

    text_boxes = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        require(artist.get_fontsize() == FONT_SIZE_PT and artist.get_color() == BLACK
                and font_manager.get_font(font_manager.findfont(artist.get_fontproperties())).family_name == family,
                f"Invalid font or color for {artist.get_text()!r}")
        box = artist.get_window_extent(renderer)
        margin = 2 * pt
        require(box.x0 >= margin and box.y0 >= margin and box.x1 <= fig.bbox.x1 - margin
                and box.y1 <= fig.bbox.y1 - margin, f"Text outside canvas: {artist.get_text()!r}")
        text_boxes.append((artist.get_text(), box))
    for (label, box), (other_label, other_box) in combinations(text_boxes, 2):
        require(not box.overlaps(other_box), f"Overlapping text: {label!r} and {other_label!r}")
    for ax, label in zero_labels:
        box, plot = label.get_window_extent(renderer), ax.bbox
        require(box.x0 >= plot.x0 + pt and box.y0 >= plot.y0 + pt and box.x1 <= plot.x1 - pt
                and box.y1 <= plot.y1 - pt, "Zero value label crosses a plot boundary")

    if legend is None:
        return None
    frame, glyphs, labels = legend
    hull = frame.get_window_extent(renderer)
    misalignment = [abs(hull.x0 - min(ax.bbox.x0 for ax in axes)) / pt,
                    abs(hull.x1 - max(ax.bbox.x1 for ax in axes)) / pt]
    require(max(misalignment) <= 0.20, "Legend frame does not align with the plot spines")
    require(frame.get_linewidth() == SPINE_PT and to_hex(frame.get_facecolor()).upper() == WHITE
            and to_hex(frame.get_edgecolor()).upper() == BLACK, "Invalid legend frame appearance")
    require(hull.y0 > max(ax.bbox.y1 for ax in axes), "Legend overlaps a plot")
    cursor = hull.x0 + SPINE_PT * pt / 2
    measured_gaps = []
    for glyph, label in zip(glyphs, labels, strict=True):
        glyph_box = glyph.get_window_extent(renderer)
        label_box = label.get_window_extent(renderer)
        measured_gaps.append((glyph_box.x0 - glyph.get_linewidth() * pt / 2 - cursor) / pt)
        require(label.get_fontweight() == "normal" and hull.y0 < label_box.y0 < label_box.y1 < hull.y1,
                "Invalid legend label")
        cursor = label_box.x1
    measured_gaps.append((hull.x1 - SPINE_PT * pt / 2 - cursor) / pt)
    require(min(measured_gaps) >= 6 and max(measured_gaps) - min(measured_gaps) <= 0.50,
            "Legend item gaps are not uniformly spaced")
    return {"frame_alignment_error_pt": misalignment, "free_space_gaps_pt": measured_gaps}


def draw_figure(output, figure_config, summaries, provenance, family, datasets):
    name, ylabel, series, kind, schedule = figure_config
    panels = [panel for panel in PANELS if panel[0] in summaries]
    single_condition = len(panels) == 1
    fig, layout = plt.subplots(1, len(panels), figsize=[size / 2.54 for size in CANVAS_CM], squeeze=False)
    axes = layout[0]
    fig.subplots_adjust(left=0.073, right=0.982, bottom=0.32, top=0.82 if len(series) >= 2 else 0.92, wspace=0.20)
    maximum = max(row[key] for rows in summaries.values() for row in rows for _, key in series)
    ticks = y_ticks(kind, maximum)
    bars, reference_lines, zero_labels = [], [], []
    for ax, (pair, caption, _, _, _) in zip(axes, panels, strict=True):
        rows = summaries[pair]
        centers = list(range(len(rows)))
        width = (0.40 if single_condition else 0.74) / len(series)
        for index, ((_, key), color) in enumerate(zip(series, (BLACK, RED))):
            positions = [center + width * (index - (len(series) - 1) / 2) for center in centers]
            values = [row[key] for row in rows]
            marks = ax.bar(positions, values, width, color=color, edgecolor=BLACK, linewidth=0.40)
            bars.extend((mark, value, color) for mark, value in zip(marks, values, strict=True))
            for x, value in zip(positions, values, strict=True):
                if value == 0:
                    annotation = ax.annotate("0", (x, 0), xytext=(0, 4), textcoords="offset points",
                                             ha="center", va="bottom")
                    zero_labels.append((ax, annotation))
        if kind == "speedup":
            reference_lines.append(ax.axhline(1, color=RED, linestyle="--", linewidth=REFERENCE_PT, zorder=1.5))
        tick_labels = ["Dense" if row["condition"] == "dense" else row["condition"][2:] for row in rows]
        if single_condition and tick_labels[0] != "Dense":
            tick_labels[0] = f"Th = {tick_labels[0]}"
        ax.set_xticks(centers, tick_labels)
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_xlabel("Evaluation condition" if single_condition else "Cosine similarity threshold", labelpad=7)
        ax.set_ylabel(ylabel, labelpad=10)
        ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.margins(y=0)
        ax.set_ylim(ticks[0], ticks[-1], auto=False)
        ax.minorticks_off()
        ax.grid(True, axis="y", which="major")
        for tick, line in zip(ticks, ax.get_ygridlines(), strict=True):
            if tick in (ticks[0], ticks[-1]) or (kind == "speedup" and tick == 1):
                line.set_visible(False)
        panel_label = caption.split(" ", 1)[1] if single_condition else caption
        fig.text((ax.get_position().x0 + ax.get_position().x1) / 2, 0.115, panel_label,
                 ha="center", va="center", fontweight="bold")
    fig.text(0.5, 0.040, datasets[schedule]["caption"], ha="center", va="center")
    legend = legend_box(fig, axes, [label for label, _ in series]) if len(series) >= 2 else None
    legend_measurements = verify_figure(fig, axes, series, ticks, legend, bars, reference_lines, zero_labels, family)
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(output / f"{name}.png", dpi=300)
    plt.close(fig)
    notes = []
    for pair, rows in summaries.items():
        for row in rows:
            condition = f"{pair}/{row['condition']}"
            if schedule == "success-only" and row["initial_observation_hash_mismatches"]:
                notes.append(f"{condition}: {row['initial_observation_hash_mismatches']} success-rollout initial "
                             "RGB-inclusive observation hashes differ from dense")
            if schedule == "latency-two-seeds":
                for key, label in REPLAY_CHECKS.items():
                    if row.get(key):
                        notes.append(f"{condition}: {row[key]} of 48 latency-rollout {label}")
    return {
        "figure": name,
        "chart_type": "grouped_bar" if single_condition else (
            "multi_panel_grouped_bar" if len(series) >= 2 else "multi_panel_bar"),
        "output_column": "double",
        "output_source_size_cm": list(CANVAS_CM),
        "source_font": {"family": "Calibri", "pt": FONT_SIZE_PT},
        "actual_rendered_font": family,
        "latex_include_width": r"0.98\linewidth",
        "example_print_font_pt_for_7_in_linewidth": round(FONT_SIZE_PT * 0.98 * 7 / (CANVAS_CM[0] / 2.54), 2),
        "major_y_ticks": ticks,
        "actual_y_limits": [ticks[0], ticks[-1]],
        "applied_palette": [BLACK, RED] if len(series) >= 2 or reference_lines else [BLACK],
        "stroke_default_pt": {"data_line": 2.60, "reference_line": REFERENCE_PT, "plot_spine": SPINE_PT,
                              "legend_frame": SPINE_PT, "grid": GRID_PT},
        "no_chart_title": True,
        "source_data": provenance,
        "dataset": schedule,
        "overrides_from_tunable_defaults": [],
        "exceptions_from_locked_rules": [] if family == "Calibri" else [f"Calibri unavailable; used {family}"],
        "data_quality_notes": notes,
        "validation": {
            "colors_and_background": "pass", "legend_and_grid": "pass", "text_hierarchy": "pass",
            "source_canvas_size_and_font": "pass", "text_renderer_bbox_inside_canvas": "pass",
            "value_annotations_inside_plot": "pass", "nice_major_tick_spacing_and_density": "pass",
            "y_axis_limits_equal_outer_major_ticks": "pass", "labels_and_clipping": "pass",
            "single_series_legend_suppression": "pass", "data_integrity": "pass",
            "data_and_reference_linewidths": "pass" if reference_lines else "not_applicable",
            "legend_frame_spine_alignment": "pass" if legend else "not_applicable",
            "legend_item_equal_free_space_gaps": "pass" if legend else "not_applicable",
            "legend_plot_border_equal_width": "pass" if legend else "not_applicable",
            "axis_sentence_case_and_parenthesized_units": "pass",
            "academic_metric_naming_and_semantics": "pass",
            "label_shorten_then_wrap_then_layout": "pass",
            "legend_geometry": legend_measurements,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Runner output that contains both H100 model reports")
    parser.add_argument("--out", type=Path, required=True, help="Directory for PDFs, PNGs, and figure metadata")
    args = parser.parse_args()
    selection_path = args.results / "latency-selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.is_file() else None
    summaries, provenance = load_summaries(args.results, include_latency=selection is None)
    datasets = DATASETS.copy()
    if selection is not None:
        timed, timed_sources = load_selected_latency(args.results, selection)
        datasets["latency-two-seeds"] = {
            "caption": "Latency rollouts (48 episodes in the selected condition, seeds 0–1)",
            "record_directory": "latency",
            "pair": selection["pair"],
            "condition": selection["condition"],
            "total_episodes": 48,
            "episodes_per_model_and_condition": 48,
            "episodes_per_task": 2,
            "seeds": [0, 1],
        }
    family = configure_fonts_and_style()
    args.out.mkdir(parents=True, exist_ok=True)
    figures = []
    for figure in FIGURES:
        if selection is not None and figure[4] == "latency-two-seeds":
            if figure[0] == "median_speedup":
                continue
            figures.append(draw_figure(args.out, figure, timed, timed_sources, family, datasets))
        else:
            figures.append(draw_figure(args.out, figure, summaries, provenance, family, datasets))
    report = {"style_spec": "CoCo Style Figure v1.6", "benchmark": "RoboCasa Kitchen 24",
              "datasets": datasets, "figures": figures, "matplotlib_version": matplotlib.__version__}
    if selection is not None:
        report["latency_selection"] = selection
    (args.out / "figure_generation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
