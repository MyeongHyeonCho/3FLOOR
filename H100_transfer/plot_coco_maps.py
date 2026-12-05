"""Render the seven verified M40 branch maps into a staging figure directory."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess

import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

import coco_style as style


ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "figures"
BRANCHES = ("attn", "mlp")


@dataclass(frozen=True)
class Map:
    stem: str
    alias: str
    title: str
    json_path: str
    steps: int
    layers: int


MAPS = (
    Map("pi05_reference_M40", "pi05-libero-reference/reuse_map_M40",
        "π0.5 · LIBERO", "source/3FLOOR/results/final_map.json", 10, 18),
    Map("groot16_libero_M40", "groot-n1.6-libero/07_m40_reuse_map",
        "GR00T N1.6 · LIBERO", "groot/n16/results/calibration/maps/M_40.json", 10, 32),
    Map("groot16_libero_native_M40", "groot-n1.6-libero/08_native_m40_reuse_map",
        "GR00T N1.6 · LIBERO", "groot/n16/results/calibration/maps/N4_native_M_40.json", 4, 32),
    Map("groot16_robocasa_M40", "groot-n1.6-robocasa24/07_m40_reuse_map",
        "GR00T N1.6 · RoboCasa Kitchen 24", "groot16-robocasa/results/calibration/maps/M_40.json", 10, 32),
    Map("groot16_robocasa_native_M40", "groot-n1.6-robocasa24/08_native_m40_reuse_map",
        "GR00T N1.6 · RoboCasa Kitchen 24", "groot16-robocasa/results/calibration/maps/N4_native_M_40.json", 4, 32),
    Map("xiaomi_robocasa_M40", "xiaomi-robotics-1-robocasa24/07_m40_reuse_map",
        "Xiaomi-Robotics-1 · RoboCasa Kitchen 24", "xiaomi/maps/M40_N10.json", 10, 36),
    Map("xiaomi_robocasa_native_M40", "xiaomi-robotics-1-robocasa24/08_native_m40_reuse_map",
        "Xiaomi-Robotics-1 · RoboCasa Kitchen 24", "xiaomi/maps/M40_N5.json", 5, 36),
)


def load_cells(spec):
    raw = json.loads((ROOT / spec.json_path).read_text())
    if raw.get("steps", raw.get("num_steps")) != spec.steps:
        raise ValueError(f"{spec.stem}: unexpected denoising schedule")
    if "plan" in raw:
        plan = [tuple(cell) for cell in raw["plan"]]
    elif "cells" in raw:
        plan = [(step, branch // 2, BRANCHES[branch % 2]) for step, branch in raw["cells"]]
    else:
        plan = [(int(step), int(layer), branch)
                for step, layers in raw["map"].items()
                for layer, branches in layers.items() for branch in branches]
    selected = set(plan)
    if len(selected) != len(plan):
        raise ValueError(f"{spec.stem}: duplicate branch in source plan")

    shape = (spec.layers, spec.steps, len(BRANCHES))
    states = np.full(shape, -1, dtype=np.int8)
    with (LIVE / f"{spec.stem}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            step, layer, branch = int(row["step"]), int(row["layer"]), row["branch"]
            if not (0 <= step < spec.steps and 0 <= layer < spec.layers and branch in BRANCHES):
                raise ValueError(f"{spec.stem}: invalid coordinates {row}")
            idx = (layer, step, BRANCHES.index(branch))
            if row["reused"] not in ("0", "1") or states[idx] != -1:
                raise ValueError(f"{spec.stem}: invalid or duplicate cell {row}")
            states[idx] = int(row["reused"])
            if states[idx] != ((step, layer, branch) in selected):
                raise ValueError(f"{spec.stem}: CSV and source plan disagree at {row}")
    if np.any(states == -1) or int(states.sum()) != len(selected):
        raise ValueError(f"{spec.stem}: incomplete or out-of-range branch map")
    savings = next(raw[k] for k in ("saved_within_schedule", "saved_expert_mac", "saved_nominal") if k in raw)
    return states, savings


def draw_panel(ax, first_layer, states, letter):
    layers, steps, _ = states.shape
    style.axis(ax, grid=None)
    ax._coco_categorical_y = True
    ax.set_xticks(np.arange(steps) + .5, labels=range(steps))
    ax.set_yticks(np.arange(layers) + .5, labels=range(first_layer, first_layer + layers))
    ax.tick_params(axis="both", length=0, pad=4)
    ax.set_xlim(0, steps, auto=False)
    ax.set_ylim(layers, 0, auto=False)
    blue = [Rectangle((step, layer + branch * .5), 1, .5)
            for layer, step, branch in zip(*np.nonzero(states))]
    ax.add_collection(PatchCollection(blue, facecolor=style.BLUE, edgecolor="none", antialiaseds=False))
    dividers = [[(x, 0), (x, layers)] for x in range(1, steps)]
    dividers += [[(0, y), (steps, y)] for y in range(1, layers)]
    ax.add_collection(LineCollection(dividers, colors=style.BLACK, linewidths=.65))
    halves = [[(0, y+.5), (steps, y+.5)] for y in range(layers)]
    ax.add_collection(LineCollection(halves, colors=style.BLACK, linewidths=.32))
    style.caption(ax, f"({letter}) Denoising step", y=.104)


def check_rendered_cells(fig, axes, blocks, states):
    """Sample inside every displayed half-cell, after applying the actual axis transform."""
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    colors = np.rint(255 * np.array([to_rgb(style.WHITE), to_rgb(style.BLUE)])).astype("uint8")
    for ax, block in zip(axes, blocks):
        visible = states[block]
        rows, steps, branches = np.indices(visible.shape)
        centers = np.column_stack((steps.ravel() + .5,
                                   rows.ravel() + branches.ravel() * .5 + .25))
        xy = ax.transData.transform(centers).astype(int)
        sampled = pixels[pixels.shape[0] - 1 - xy[:, 1], xy[:, 0], :3]
        if not np.array_equal(sampled, colors[visible.ravel()]):
            raise ValueError("Rendered map differs from the calibrated branch decisions")
        bounds = [label.get_window_extent() for label in ax.get_yticklabels()]
        if any(lower.y1 > upper.y0 for upper, lower in zip(bounds, bounds[1:])):
            raise ValueError("Categorical layer labels overlap")


def draw_map(spec):
    states, savings = load_cells(spec)
    panels = (spec.layers + 8) // 9
    blocks = np.array_split(np.arange(spec.layers), panels)
    fig, axes = style.layout(panels, left=.045, right=.985, bottom=.247, top=.830, gap=.04, double=True)
    for i, (ax, block) in enumerate(zip(axes, blocks)):
        draw_panel(ax, int(block[0]), states[block], chr(ord("a") + i))
    axes[0].set_ylabel("Layer")
    style.legend(fig, axes, [("Compute", style.WHITE), ("Reuse", style.BLUE)])
    attn, mlp = map(int, states.sum(axis=(0,1)))
    fig.text(.5, .018, f"{spec.title} · {spec.steps}-step M40   |   "
             f"Attention (top) {attn} + MLP (bottom) {mlp} reused / {states.size} cells   |   "
             f"Expert MACs saved {savings:.2%}", va="bottom", ha="center")
    check_rendered_cells(fig, axes, blocks, states)
    return fig


def render_maps(staging_dir):
    staging = Path(staging_dir).resolve()
    if staging == LIVE.resolve():
        raise ValueError("Choose a staging directory for rendering")
    staging.mkdir(parents=True, exist_ok=True)
    pages = []
    for spec in MAPS:
        stem, alias = staging / spec.stem, staging / spec.alias
        alias.parent.mkdir(parents=True, exist_ok=True)
        style.save(draw_map(spec), stem)
        shutil.copyfile(LIVE / (spec.stem + ".csv"), stem.with_suffix(".csv"))
        for suffix in (".pdf", ".png", ".csv"):
            shutil.copyfile(stem.with_suffix(suffix), alias.with_suffix(suffix))
        style.RECORDS[str(alias)] = style.RECORDS[str(stem)]
        if spec.steps == 10:
            pages.append(stem.with_suffix(".pdf"))
    subprocess.run(["pdfunite", *pages, staging / "M40_maps.pdf"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging_dir", type=Path)
    render_maps(parser.parse_args().staging_dir)
