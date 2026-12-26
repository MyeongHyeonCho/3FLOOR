#!/usr/bin/env python3
"""Recompute and plot the archived π0.5 LIBERO closed-loop success outcomes."""

from collections import Counter
from dataclasses import dataclass
import json
from math import comb, sqrt
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
ARCHIVE = MODEL_DIR.parent / "3FLOOR" / "results"
sys.path.insert(0, str(MODEL_DIR))
from plot_latency_breakdown import resolve_font  # noqa: E402

BLACK = "#000000"
RED = "#FF0000"
YELLOW = "#FFC000"
GREEN = "#92D050"
BLUE = "#0070C0"
WHITE = "#FFFFFF"
FRAME = 1.20
FONT_SIZE = 24
SIZE = {False: (37.41, 12.42), True: (74.83, 13.13)}
SUITES = ("libero_spatial", "libero_10")
STAGE3 = ("base10", "S6", "U_r4", "M_40", "S4", "M_60")
CONFIGS = ("S6", "U_r4", "M_40", "S4", "M_60", "S3", "Mg_70",
           "S2", "Mx_80", "S1", "Mx_90", "L_40", "P_40", "N7_s600", "N7_s700")
RATE_TICKS = [0, 25, 50, 75, 100]
LAYOUTS = []
LABELS = {"base10": "10-step", "base10_gpu0": "10-step\nGPU 0"}
RECON = {
    "spatial_pilot": {
        "source": "00_recon.md §1 and SUMMARY.md §1",
        "cohort": "LIBERO-Spatial tasks 0–1, initial states 0–9",
        "counts": {"A · 10 steps": (20, 20), "B8 · 8 steps": (20, 20),
                   "C9 · attention reuse": (20, 20), "4 steps": (20, 20)},
    },
    "observation_collection": {
        "source": "SUMMARY.md §1",
        "cohort": "Episodes used to collect observations for the offline analysis",
        "counts": {"LIBERO-Spatial": (20, 20), "LIBERO-Long": (12, 15)},
    },
}


@dataclass
class Run:
    stage: str
    name: str
    gpu: int
    saving: float
    episodes: dict

    def tally(self, suite=None, task=None):
        outcomes = [ok for (s, t, _, _), ok in self.episodes.items()
                    if (suite is None or s == suite) and (task is None or t == task)]
        if not outcomes:
            raise ValueError(f"Empty outcome group: {self.stage}/{self.name} {suite} {task}")
        return sum(outcomes), len(outcomes)


def read_runs():
    runs = {}
    for file in sorted(ARCHIVE.glob("*/*/episodes.jsonl")):
        stage, name, _ = file.relative_to(ARCHIVE).parts
        config = json.loads(file.with_name("config.json").read_text())
        episodes = {}
        for line in file.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = tuple(row[k] for k in ("suite", "task", "init", "seed"))
            if row["config"] != name or key in episodes or type(row["success"]) is not bool:
                raise ValueError(f"Invalid or duplicate episode {key} in {file}")
            episodes[key] = row["success"]
        if config["name"] != name:
            raise ValueError(f"Run name disagrees with config in {file.parent}")
        runs[stage, name] = Run(stage, name, config["gpu_state_at_start"]["gpu"], config["saved_nominal"], episodes)
    return runs


def paired(baseline, candidate, allow_gpu_change=False):
    if baseline.episodes.keys() != candidate.episodes.keys():
        raise ValueError(f"Mismatched paired episode keys for {candidate.name}")
    if baseline.gpu != candidate.gpu and not allow_gpu_change:
        raise ValueError(f"Cross-GPU baseline requested for {candidate.name}")
    counts = Counter((ok, candidate.episodes[key]) for key, ok in baseline.episodes.items())
    losses, gains = counts[1, 0], counts[0, 1]
    discordant = losses + gains
    p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(losses, gains) + 1)) / 2**discordant)
    return {"both_success": counts[1, 1], "success_to_failure": losses,
            "failure_to_success": gains, "both_failure": counts[0, 0], "n": len(baseline.episodes),
            "delta_pp": 100 * (gains - losses) / len(baseline.episodes), "mcnemar_exact_p": p}


def rate(tally):
    return 100 * tally[0] / tally[1]


def tally_payload(tally):
    return {"success": tally[0], "n": tally[1], "rate_pct": rate(tally)}


def by_suite(run):
    groups = {suite: run.tally(suite) for suite in SUITES if any(key[0] == suite for key in run.episodes)}
    return {"overall": run.tally(), **groups}


def bounds_wilson(success, n):
    z = 1.959963984540054
    p = success / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    hw = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0 if success == 0 else 100 * (center - hw),
            100 if success == n else 100 * (center + hw))


def panel(wide=False, legend=False, left=None, bottom=.29, right=.96):
    dims = SIZE[wide]
    fig, ax = plt.subplots(figsize=tuple(cm / 2.54 for cm in dims), dpi=150)
    fig.subplots_adjust(left=left or (.065 if wide else .107), right=right, bottom=bottom,
                        top=.805 if legend else .93)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set(color=BLACK, linewidth=FRAME, linestyle="-")
    ax.tick_params(axis="both", length=0, pad=7)
    return fig, ax


def axis_numeric(ax, y_ticks, x_ticks=None):
    ax.set_yticks(y_ticks)
    ax.margins(y=0)
    ax.set_ylim(y_ticks[0], y_ticks[-1], auto=False)
    ax.yaxis.grid(True, which="major", color=BLACK, linestyle=(0, (3.5, 3.5)), linewidth=.60)
    for line in (ax.get_ygridlines()[0], ax.get_ygridlines()[-1]):
        line.set_visible(False)
    if x_ticks:
        ax.set_xticks(x_ticks)
        ax.set_xlim(x_ticks[0], x_ticks[-1], auto=False)
        ax.xaxis.grid(True, which="major", color=BLACK, linestyle=(0, (3.5, 3.5)), linewidth=.60)
        for line in (ax.get_xgridlines()[0], ax.get_xgridlines()[-1]):
            line.set_visible(False)


def notes(fig, text, y=.028):
    fig.text(fig.axes[0].get_position().x0, y, text)


def legend(fig, ax, series, *, line_styles=None):
    """One box over the axes with equal renderer-measured gaps between entries."""
    bounds = ax.get_position()
    height = fig.get_size_inches()[1]
    legend_ax = fig.add_axes([bounds.x0, bounds.y1 + .10 / height, bounds.width, .60 / height])
    legend_ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    for spine in legend_ax.spines.values():
        spine.set(color=BLACK, linewidth=FRAME, linestyle="-")
    labels = [legend_ax.text(0, .5, label, ha="left", va="center") for label, _ in series]
    fig.canvas.draw()
    px_pt = fig.dpi / 72
    glyph_width = (24 if line_styles else 11.4) * px_pt
    gap_to_text = 4 * px_pt
    inset = FRAME / 2 * px_pt
    widths = [s.get_window_extent().width + glyph_width + gap_to_text for s in labels]
    legend_width = legend_ax.bbox.width
    gap = (legend_width - 2 * inset - sum(widths)) / (len(widths) + 1)
    if gap < 6 * px_pt:
        raise ValueError("Legend entries require more clearance")
    cursor = inset + gap
    glyph_height = 7 * px_pt / legend_ax.bbox.height
    glyphs = []
    for idx, (label, width, (_, color)) in enumerate(zip(labels, widths, series)):
        if line_styles:
            style, marker = line_styles[idx]
            start, stop = cursor / legend_width, (cursor + glyph_width) / legend_width
            line, = legend_ax.plot([start, stop], [.5, .5], color=color, linestyle=style,
                                   linewidth=2.6 if marker else 2, solid_capstyle="butt", dash_capstyle="butt")
            if marker:
                legend_ax.plot([(start + stop) / 2], [.5], color=color, marker=marker,
                               markeredgecolor=BLACK, markeredgewidth=.4, markersize=8)
            glyphs.append(line)
        else:
            patch = Rectangle(((cursor + .20 * px_pt) / legend_width, .5 - glyph_height / 2),
                              11 * px_pt / legend_width, glyph_height, facecolor=color, edgecolor=BLACK, linewidth=.4)
            legend_ax.add_patch(patch)
            glyphs.append(patch)
        label.set_x((cursor + glyph_width + gap_to_text) / legend_width)
        cursor += width + gap
    fig.canvas.draw()
    stroke_padding = 0 if line_styles else .20 * px_pt
    lefts = [glyph.get_window_extent().x0 - stroke_padding for glyph in glyphs]
    rights = [s.get_window_extent().x1 for s in labels]
    actual = np.array(lefts + [legend_ax.bbox.x1 - inset]) - np.array([legend_ax.bbox.x0 + inset] + rights)
    if np.ptp(actual / px_pt) > .50 or not np.allclose(legend_ax.bbox.intervalx, ax.bbox.intervalx):
        raise ValueError("Legend does not meet CoCo placement")
    return legend_ax


def export(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    area = fig.bbox.padded(-2 * fig.dpi / 72)
    artists = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    bounds = [(t.get_text(), t.get_window_extent(renderer)) for t in artists]
    for text, bbox in bounds:
        if not (area.contains(bbox.x0, bbox.y0) and area.contains(bbox.x1, bbox.y1)):
            raise ValueError(f"{stem}: out-of-bounds text {text!r}")
    for i, (text, box) in enumerate(bounds):
        for other, other_box in bounds[i + 1:]:
            if box.overlaps(other_box):
                raise ValueError(f"{stem}: overlapping text {text!r} and {other!r}")
    for extension in ("pdf", "png"):
        fig.savefig(HERE / f"{stem}.{extension}", dpi=300, metadata={"Title": stem})
    LAYOUTS.append(stem)
    plt.close(fig)


def counts_label(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="center", bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 1})


def grouped_rates(stem, categories, values, series, footer, *, wide=False, ci=False, axis="Configuration"):
    fig, ax = panel(wide, legend=len(series) > 1, bottom=.34 if any("\n" in label for label in categories) else .29)
    positions = np.arange(len(categories))
    width = .85 / len(series)
    for idx, ((_, color), tallies) in enumerate(zip(series, values)):
        xs = positions + (idx - (len(series) - 1) / 2) * width
        ys = np.array(list(map(rate, tallies)))
        ax.bar(xs, ys, width, color=color, edgecolor=BLACK, linewidth=.40)
        if ci:
            intervals = np.array([bounds_wilson(*pair) for pair in tallies])
            ax.errorbar(xs, ys, yerr=(ys - intervals[:, 0], intervals[:, 1] - ys), fmt="none",
                        capsize=4, elinewidth=.9, capthick=.9, ecolor=BLACK, zorder=3)
        for x, y, (ok, n) in zip(xs, ys, tallies):
            counts_label(ax, x, 12 if y >= 27 else y + 10, f"{ok}/{n}")
    ax.set_xticks(positions, categories)
    ax.set_xlabel(axis)
    ax.set_ylabel("Success rate (%)")
    axis_numeric(ax, RATE_TICKS)
    if len(series) > 1:
        legend(fig, ax, series)
    notes(fig, footer)
    export(fig, stem)


def task_matrix(runs):
    fig, ax = panel(True, left=.11, right=.89, bottom=.30)
    tasks = [("libero_spatial", t) for t in range(10)] + [("libero_10", t) for t in (0, 8, 9)]
    counts = [[run.tally(suite, task) for suite, task in tasks] for run in runs]
    values = [[rate(t) for t in row] for row in counts]
    colors = LinearSegmentedColormap.from_list("Success grayscale", [WHITE, "#B0B0B0"])
    image = ax.imshow(values, cmap=colors, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(tasks)), [f"{'S' if suite == SUITES[0] else 'L'}{task}" for suite, task in tasks])
    ax.set_yticks(range(len(runs)), [LABELS.get(run.name, run.name) for run in runs])
    ax.vlines(9.5, -.5, len(runs) - .5, color=BLACK, linewidth=1.20)
    ax.set_xlabel("Task ID")
    ax.set_ylabel("Configuration")
    for y, row in enumerate(counts):
        for x, (ok, n) in enumerate(row):
            ax.text(x, y, f"{ok}/{n}", ha="center", va="center", color=BLACK)
    bounds = ax.get_position()
    cax = fig.add_axes([.91, bounds.y0, .014, bounds.height])
    scale = fig.colorbar(image, cax=cax, ticks=RATE_TICKS)
    scale.set_label("Success rate (%)")
    scale.outline.set_linewidth(FRAME)
    cax.tick_params(length=0, pad=4)
    notes(fig, "π0.5 stage 3 · S = Spatial, L = Long · GPU 1 · 160 episodes per configuration")
    export(fig, "stage3-by-task")


def savings_sweep(main, baseline):
    names = [("Fewer denoising steps", RED, "s", ("S6", "S4", "S3", "S2", "S1")),
             ("Output reuse", BLUE, "o", ("M_40", "M_60", "Mg_70", "Mx_80", "Mx_90"))]
    fig, ax = panel(legend=True)
    base_rate = rate(baseline.tally())
    baseline_dashes = (0, (6, 3))
    ax.axhline(base_rate, color=BLACK, linewidth=2, linestyle=baseline_dashes)
    for _, color, glyph, keys in names:
        plotted = [main[k] for k in keys]
        ax.plot([100 * r.saving for r in plotted], [rate(r.tally()) for r in plotted],
                color=color, linewidth=2.6, marker=glyph, markeredgecolor=BLACK,
                markeredgewidth=.4, markersize=8)
    ax.set_xlabel("Nominal action expert FLOPs saved (%)")
    ax.set_ylabel("Success rate (%)")
    axis_numeric(ax, RATE_TICKS, [0, 25, 50, 75, 100])
    legend(fig, ax, [(label, color) for label, color, _, _ in names] + [("10-step baseline", BLACK)],
           line_styles=[("-", glyph) for _, _, glyph, _ in names] + [(baseline_dashes, None)])
    notes(fig, "π0.5 stages 3 and 5 · GPU 1 · 160 matched episodes per configuration")
    export(fig, "compute-saving-sweep")


def flip_chart(main, comparisons):
    fig, ax = panel(True, legend=True, bottom=.34)
    names = tuple(comparisons)
    positions = np.arange(len(names))
    for offset, field, color in [(-.185, "success_to_failure", RED), (.185, "failure_to_success", GREEN)]:
        values = [comparisons[name][field] for name in names]
        ax.bar(positions + offset, values, .37, color=color, edgecolor=BLACK, linewidth=.40)
        for x, y in zip(positions + offset, values):
            ax.text(x, y + 1, str(y), ha="center", va="bottom")
    ax.set_xticks(positions, [f"{name}\nGPU {main[name].gpu}" if main[name].gpu == 0 else name for name in names])
    ax.set_xlabel("Candidate configuration")
    ax.set_ylabel("Outcome flips (episodes)")
    axis_numeric(ax, [0, 20, 40, 60])
    legend(fig, ax, [("Success → failure", RED), ("Failure → success", GREEN)])
    notes(fig, "π0.5 stages 3, 5, 6 and 7 · 160 episodes per candidate · Each pair uses the same-GPU 10-step baseline")
    export(fig, "paired-outcome-flips")


def draw(runs, main, comparisons, baselines):
    stage3 = [main[k] for k in STAGE3]
    categories = [LABELS.get(run.name, run.name) for run in stage3]
    groups = [by_suite(run) for run in stage3]
    grouped_rates("stage3-success-rate", categories, [[g[k] for g in groups] for k in ("overall", *SUITES)],
                  [("Overall", YELLOW), ("Spatial", GREEN), ("Long", BLUE)],
                  "π0.5 stage 3 · GPU 1 · 160 matched episodes per configuration · 95% Wilson intervals",
                  wide=True, ci=True)
    task_matrix(stage3)

    replication_names = ("base10", "S6", "M_40")
    original = [main[name].tally("libero_10", 8) for name in replication_names]
    unseen = [runs["stage3_rep", name].tally() for name in replication_names]
    grouped_rates("task8-replication", ["Original\ninit 0–19", "Replication\ninit 20–49"],
                  [list(value) for value in zip(original, unseen)],
                  [("10-step", YELLOW), ("S6", GREEN), ("M_40", BLUE)],
                  "π0.5 · LIBERO-Long task 8 · GPU 1 · 95% Wilson intervals", ci=True,
                  axis="Initial-state cohort")

    savings_sweep(main, baselines[1])
    ladder = [main[name] for name in ("L_40", "P_40", "M_60")]
    grouped_rates("stage7-ladder", [f"{r.name}\nGPU {r.gpu}" for r in ladder],
                  [[baselines[r.gpu].tally() for r in ladder], [r.tally() for r in ladder]],
                  [("Matched 10-step", BLACK), ("Candidate", GREEN)],
                  "π0.5 ladder · 160 paired episodes · U_N3 and P_60 share the M_60 rollout")

    dse = [main[name] for name in ("N7_s600", "N7_s700")]
    grouped_rates("stage6-dse", [f"{r.name}\nGPU {r.gpu}" for r in dse],
                  [[baselines[r.gpu].tally() for r in dse], [r.tally() for r in dse]],
                  [("Matched 10-step", BLACK), ("7-step + reuse", GREEN)],
                  "π0.5 design-space exploration · 160 paired episodes per candidate")

    grouped_rates("gpu-baseline-crosscheck", ["Overall", "Spatial", "Long"],
                  [[by_suite(baselines[gpu])[key] for key in ("overall", *SUITES)] for gpu in (1, 0)],
                  [("GPU 1 · RTX PRO 5000", YELLOW), ("GPU 0 · RTX PRO 6000 Max-Q", GREEN)],
                  "π0.5 10-step baseline · 160 matched episode keys on each GPU", axis="Benchmark subset")
    flip_chart(main, comparisons)
    pilot = RECON["spatial_pilot"]["counts"]
    grouped_rates("spatial-pilot", list(pilot), [list(pilot.values())], [("Success", GREEN)],
                  "π0.5 Spatial pilot · Tasks 0–1 · Initial states 0–9 · Archived summary counts")
    collection = RECON["observation_collection"]["counts"]
    grouped_rates("observation-collection", list(collection), [list(collection.values())], [("Success", GREEN)],
                  "π0.5 observation collection · Archived summary counts", axis="Benchmark subset")


def main():
    runs = read_runs()
    main_runs = {name: run for (stage, name), run in runs.items() if stage != "stage3_rep"}
    baselines = {1: runs["stage3", "base10"], 0: runs["ladder_sr", "base10_gpu0"]}
    main_cohort = {(SUITES[0], task, init) for task in range(10) for init in range(10)}
    main_cohort.update((SUITES[1], task, init) for task in (0, 8, 9) for init in range(20))
    replication_cohort = {(SUITES[1], 8, init) for init in range(20, 50)}
    for (stage, name), run in runs.items():
        expected = replication_cohort if stage == "stage3_rep" else main_cohort
        if len(run.episodes) != len(expected) or {key[:3] for key in run.episodes} != expected:
            raise ValueError(f"Unexpected episode cohort for {stage}/{name}")
    comparisons = {name: paired(baselines[main_runs[name].gpu], main_runs[name]) for name in CONFIGS}
    replication = {name: paired(runs["stage3_rep", "base10"], runs["stage3_rep", name])
                   for name in ("S6", "M_40")}
    gpupair = paired(baselines[1], baselines[0], allow_gpu_change=True)

    report = json.loads((ARCHIVE / "ladder/sr_report.json").read_text())
    for item in report["runs"]:
        name = item["name"]
        run = main_runs[name]
        assert run.tally() == (item["success"], item["n"])
        fields = item.get("vs_base10_gpu0", item)
        assert (comparisons[name]["success_to_failure"], comparisons[name]["failure_to_success"]) == (
            fields["base_ok_cfg_fail"], fields["base_fail_cfg_ok"])
    assert gpupair["both_success"] + gpupair["both_failure"] == report["gpu_check_base10_gpu0"]["same_outcome"]

    font, _ = resolve_font(sorted((MODEL_DIR / "assets/fonts").glob("*.ttf")))
    with plt.rc_context({"font.family": font, "font.size": FONT_SIZE, "axes.labelweight": "bold",
                         "text.color": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
                         "axes.facecolor": WHITE, "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
                         "savefig.transparent": False, "pdf.fonttype": 42, "lines.scale_dashes": False}):
        draw(runs, main_runs, comparisons, baselines)

    payload = {"scope": "Archived π0.5 eager closed-loop episodes on Hinton GPUs", "font": font,
               "source": str(ARCHIVE), "outputs": LAYOUTS, "same_gpu_pairs": comparisons,
               "cross_gpu_10_step_check": gpupair, "replication_pairs": replication,
               "rollout_aliases": report["stage7_same_as_existing"],
               "episode_logs": {"production_rows": sum(len(run.episodes) for run in runs.values()),
                                "excluded_smoke_runs": [str(file.relative_to(ARCHIVE)) for file in
                                                        sorted(ARCHIVE.glob("stage3/dryrun/*/episodes.jsonl"))]},
               "plot_style": {"specification": "CoCo v1.6", "font_size_pt": FONT_SIZE,
                              "canvas_sizes_cm": list(SIZE.values()), "border_pt": FRAME,
                              "bar_group_width": 0.85, "heatmap": "white to gray with an explicit success-rate scale"},
               "archive_summary_only": {group: {**entry, "counts": {label: tally_payload(tally) for label, tally in
                                                                    entry["counts"].items()}}
                                        for group, entry in RECON.items()},
               "runs": {f"{stage}/{name}": {"gpu": run.gpu, "nominal_expert_flops_saved_pct": 100 * run.saving,
                                           "success": {key: tally_payload(tally) for key, tally in by_suite(run).items()},
                                           "tasks": {f"{s}/{t}": tally_payload(run.tally(s, t)) for s, t in
                                                     sorted({key[:2] for key in run.episodes})}}
                        for (stage, name), run in runs.items()}}
    (HERE / "success-rate-summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Verified {len(runs)} complete archived runs and exported {len(LAYOUTS)} PDF/PNG figure pairs using {font}.")


if __name__ == "__main__":
    main()

