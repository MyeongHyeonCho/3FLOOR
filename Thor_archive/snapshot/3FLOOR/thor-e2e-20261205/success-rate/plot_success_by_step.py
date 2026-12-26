"""Plot empirical closed-loop success by environment step for both models."""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PI_OUTPUT = ROOT / "thor-e2e-20261205" / "success-rate"
GROOT = ROOT / "gr00t-n17-thor-20261205"
GROOT_OUTPUT = GROOT / "plots" / "success-rate"
FONT_DIR = PI_OUTPUT.parent / "assets" / "fonts"
sys.path.insert(0, str(GROOT))
from plot_latency import resolve_font, style_axes, set_yaxis  # noqa: E402


DOUBLE_CM = (74.83, 13.13)
Y_TICKS = (0, 25, 50, 75, 100)
PI_CONFIGS = {
    "base10": ("Naive VLA (10 steps)", "#000000", "-"),
    "S6": ("6-step baseline", "#FF0000", (0, (6, 3))),
    "M_40": ("M_40 reuse (10 steps)", "#FFC000", (0, (2.5, 2))),
}
GROOT_CONFIGS = {
    "naive_vla": ("Native GR00T", "#000000", "-"),
    "reuse_const_time": ("DiT reuse + const_time", "#92D050", (0, (6, 3))),
}


def pair_key(row):
    return row["task"], row["init"], row["seed"]


def read_pi05():
    stage = ROOT / "3FLOOR" / "results" / "stage3"
    runs = {name: [json.loads(line) for line in (stage / name / "episodes.jsonl").read_text().splitlines()]
            for name in PI_CONFIGS}
    panels = []
    for suite, label, cap, ticks in [
        ("libero_spatial", "LIBERO-Spatial", 280, (0, 100, 200)),
        ("libero_10", "LIBERO-Long (tasks 0, 8, 9)", 520, (0, 200, 400)),
    ]:
        grouped = {name: {pair_key(row): (row["env_steps"], row["success"])
                          for row in rows if row["suite"] == suite} for name, rows in runs.items()}
        for name, records in grouped.items():
            expected = 100 if suite == "libero_spatial" else 60
            if len(records) != expected or records.keys() != grouped["base10"].keys():
                raise ValueError(f"Wrong cohort for {suite} / {name}")
        panels.append((label, grouped, cap, ticks))
    return panels


def read_groot():
    panels = []
    for suite, label, cap, ticks in [
        ("libero_spatial", "LIBERO-Spatial", 280, (0, 100, 200)),
        ("libero_10", "LIBERO-Long (tasks 0, 8, 9)", 520, (0, 200, 400)),
        ("robocasa_24", "RoboCasa (BC2 training tasks)", 600, (0, 200, 400, 600)),
    ]:
        path = GROOT / "results" / f"{suite}-closed-loop-pilot.json"
        rows = json.loads(path.read_text())["episodes"]
        grouped = {name: {(row["task_id"], row["init_index"], row["seed"], row["settled_state_sha256"]):
                           (row["environment_steps"], row["success"])
                           for row in rows if row["config"] == name} for name in GROOT_CONFIGS}
        if grouped["naive_vla"].keys() != grouped["reuse_const_time"].keys():
            raise ValueError(f"Wrong paired pilot cohort for {suite}")
        if not grouped["naive_vla"] or len(rows) != 2 * len(grouped["naive_vla"]):
            raise ValueError(f"Missing or duplicate pilot rows for {suite}")
        panels.append((label, grouped, cap, ticks))
    return panels


def common_legend(fig, axes, configs):
    left = axes[0].get_position().x0
    right = axes[-1].get_position().x1
    height_in = fig.get_size_inches()[1]
    legend = fig.add_axes([left, axes[0].get_position().y1 + .10 / height_in,
                           right - left, .60 / height_in])
    style_axes(legend)
    legend.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    labels = [legend.text(0, .5, name, va="center", ha="left", transform=legend.transAxes)
              for name, _, _ in configs.values()]
    fig.canvas.draw()
    px_per_pt = fig.dpi / 72
    glyph, pad, inset = np.array((16, 4, .6)) * px_per_pt
    width = legend.bbox.width
    widths = [glyph + pad + label.get_window_extent().width for label in labels]
    gap = (width - 2 * inset - sum(widths)) / (len(labels) + 1)
    if gap < 6 * px_per_pt:
        raise ValueError("Insufficient legend spacing")
    cursor = inset + gap
    for label, item_width, (_, color, line_style) in zip(labels, widths, configs.values()):
        legend.plot([cursor / width, (cursor + glyph) / width], [.5, .5], color=color,
                    linestyle=line_style, linewidth=2.6, transform=legend.transAxes,
                    solid_capstyle="butt", dash_capstyle="butt")
        label.set_x((cursor + glyph + pad) / width)
        cursor += item_width + gap
    fig.canvas.draw()
    starts = [line.get_window_extent().x0 for line in legend.lines] + [legend.bbox.x1 - inset]
    ends = [legend.bbox.x0 + inset] + [label.get_window_extent().x1 for label in labels]
    if np.ptp(np.asarray(starts) - ends) / px_per_pt > .5:
        raise ValueError("Unequal legend gaps")
    if max(abs(legend.bbox.x0 - axes[0].bbox.x0), abs(legend.bbox.x1 - axes[-1].bbox.x1)) / px_per_pt > .2:
        raise ValueError("Legend is not aligned to the plot frame span")
    return legend


def validate(fig, axes, legend):
    fig.canvas.draw()
    canvas = fig.bbox.padded(-2 * fig.dpi / 72)
    texts = [*fig.texts, *legend.texts]
    for ax in axes:
        if tuple(ax.get_ylim()) != (Y_TICKS[0], Y_TICKS[-1]):
            raise ValueError("Y-axis limits must match outer ticks")
        texts.extend([ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()])
    boxes = []
    for artist in texts:
        if not artist.get_text():
            continue
        box = artist.get_window_extent()
        if not (canvas.contains(box.x0, box.y0) and canvas.contains(box.x1, box.y1)):
            raise ValueError(f"Text extends beyond fixed canvas: {artist.get_text()}")
        for old_text, old_box in boxes:
            if box.overlaps(old_box):
                raise ValueError(f"Overlapping labels: {artist.get_text()} and {old_text}")
        boxes.append((artist.get_text(), box))


def draw(panels, configs, model_caption, output):
    fig, axes = plt.subplots(1, len(panels), figsize=tuple(cm / 2.54 for cm in DOUBLE_CM), dpi=300)
    fig.subplots_adjust(left=.072, right=.985, bottom=.348, top=.805, wspace=.17)
    for i, (ax, (label, grouped, cap, x_ticks)) in enumerate(zip(axes, panels)):
        style_axes(ax)
        ax.tick_params(axis="both", which="major", pad=9)
        set_yaxis(ax, Y_TICKS)
        ax.set_xlim(0, cap)
        ax.set_xticks(x_ticks)
        ax.set_xlabel("Environment steps", labelpad=8)
        ax.xaxis.grid(True, which="major", color="#000000", linewidth=.6, linestyle=(0, (3.5, 3.5)))
        ax.get_xgridlines()[0].set_visible(False)
        if x_ticks[-1] == cap:
            ax.get_xgridlines()[-1].set_visible(False)
        if i == 0:
            ax.set_ylabel("Cumulative\nsuccess rate (%)", labelpad=12)
        n = len(next(iter(grouped.values())))
        for name, records in grouped.items():
            if any(not 0 < steps <= cap for steps, _ in records.values()):
                raise ValueError(f"Invalid execution steps in {label} / {name}")
            successes = sorted(steps for steps, success in records.values() if success)
            _, color, line_style = configs[name]
            scale = np.arange(1, len(successes) + 1) * 100 / n
            ax.step([0, *successes, cap], [0, *scale, len(successes) * 100 / n], where="post",
                    color=color, linewidth=2.6, linestyle=line_style, zorder=3)
            print(f"{output.parent.name} / {label} / {name}: {len(successes)}/{n}")
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, .125, f"({chr(97 + i)}) {label} · n = {n}/config",
                 ha="center", fontweight="bold")
    legend = common_legend(fig, axes, configs)
    fig.text(.072, .035, f"{model_caption} · All paired episodes in the denominator", va="bottom")
    validate(fig, axes, legend)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=300, transparent=False)
    plt.close(fig)


def main():
    family, _ = resolve_font([FONT_DIR / "Carlito-Regular.ttf", FONT_DIR / "Carlito-Bold.ttf"])
    with plt.rc_context({
        "font.family": family, "font.size": 24, "axes.labelsize": 24,
        "axes.labelweight": "bold", "xtick.labelsize": 24, "ytick.labelsize": 24,
        "text.color": "#000000", "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF", "pdf.fonttype": 42, "lines.scale_dashes": False,
    }):
        draw(read_pi05(), PI_CONFIGS, "π0.5 · Hinton · Stage 3 closed-loop", PI_OUTPUT / "success-by-step")
        draw(read_groot(), GROOT_CONFIGS, "GR00T N1.7 · Jetson Thor · One paired pilot episode per task",
             GROOT_OUTPUT / "success-by-step")


if __name__ == "__main__":
    main()
