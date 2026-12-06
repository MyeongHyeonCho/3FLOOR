"""Plot verified static reuse maps and changes between measured thresholds."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np


PAIR_LABELS = {
    "pi-libero": ("π0.5", "LIBERO"),
    "gr00t-libero": ("GR00T N1.6", "LIBERO"),
    "gr00t-robocasa": ("GR00T N1.6", "RoboCasa24"),
    "xiaomi-robocasa": ("Xiaomi-Robotics-1", "RoboCasa24"),
}
BRANCHES = ("attn", "mlp")
BRANCH_NAMES = {"attn": "Attention", "mlp": "MLP"}
INK = "#172a38"
MUTED = "#526574"
GRID = "#cdd7df"
COMPUTE = "#ecf1f5"
BLUE = "#007aa8"
TEAL = "#007c6e"
ORANGE = "#ad4a1e"


@dataclass(frozen=True)
class Map:
    threshold: Decimal
    cells: frozenset
    sha256: str


def load_maps(source, pair):
    index_file = source.parent.parent / "map-index.json"
    if not index_file.is_file():
        index_file = source.parent / "map-index.json"
    if not index_file.is_file():
        index_file = source.parent / "provenance/map-index.json"
    index = json.loads(index_file.read_text()) if index_file.is_file() else None
    if index is not None and "maps" in index:
        index = index["maps"]
    maps = []
    dimensions = set()
    for path in source.glob("th*.json"):
        raw = path.read_bytes()
        data = json.loads(raw)
        threshold = Decimal(str(data["threshold"]))
        steps, layers = data["steps"], data["layers"]
        cells = frozenset(tuple(row) for row in data["plan"])
        digest = hashlib.sha256(raw).hexdigest()
        if data["pair"] != pair or Decimal(path.stem[2:]) != threshold:
            raise ValueError(f"Map identity mismatch in {path}")
        if len(cells) != len(data["plan"]) or any(
            not (0 < step < steps and 0 <= layer < layers and branch in BRANCHES)
            for step, layer, branch in cells
        ):
            raise ValueError(f"Invalid or duplicate reuse cells in {path}")
        if index is not None:
            entry = index.get(f"{pair}/maps/{path.name}", index.get(f"maps/{path.name}"))
            if entry is None:
                entry = index.get(path.name)
            if entry is None:
                raise ValueError(f"Map is missing from {index_file}: {path}")
            if digest != entry["sha256"] or len(cells) != entry.get("reuse_cells", entry.get("reused_cells")):
                raise ValueError(f"Map digest or cell count mismatch in {path}")
        maps.append(Map(threshold, cells, digest))
        dimensions.add((steps, layers))
    if len(maps) < 2 or len(dimensions) != 1 or len({item.threshold for item in maps}) != len(maps):
        raise ValueError(f"Expected at least two distinct comparable maps for {pair} in {source}")
    steps, layers = dimensions.pop()
    return sorted(maps, key=lambda item: -item.threshold), steps, layers


def title(fig, pair, name, subtitle):
    model, benchmark = PAIR_LABELS[pair]
    fig.suptitle(f"{model} · {benchmark} on Jetson Thor", x=0.074, ha="left", fontsize=18, fontweight="bold")
    fig.text(0.074, 0.934, name, fontsize=12, color=INK, ha="left", weight="semibold")
    fig.text(0.074, 0.91, subtitle, fontsize=9.2, color=MUTED, ha="left")


def save(fig, out, name):
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def plot_reuse_grid(out, pair, maps, steps, layers):
    fig = plt.figure(figsize=(13.5, 8.2))
    title(
        fig,
        pair,
        "Static reuse maps",
        f"Each column is one layer within a denoising step. Step 0 is fully computed. "
        f"Each branch has {steps * layers} cells per threshold.",
    )
    fig.legend(
        handles=[Patch(color=COMPUTE, label="Compute"), Patch(color=BLUE, label="Reuse")],
        loc="upper right", bbox_to_anchor=(0.976, 0.955), ncol=2,
    )
    panel = fig.add_gridspec(
        2, 2, left=0.12, right=0.97, bottom=0.107, top=0.818,
        width_ratios=(11, 1), hspace=0.51, wspace=0.04,
    )
    labels = [str(item.threshold) for item in maps]
    cmap = ListedColormap([COMPUTE, BLUE])
    layer_ticks = sorted({0, layers // 2, layers - 1})

    for branch_index, branch in enumerate(BRANCHES):
        rows = np.zeros((len(maps), steps * layers), dtype=np.uint8)
        for row, item in enumerate(maps):
            for step, layer, kind in item.cells:
                if kind == branch:
                    rows[row, step * layers + layer] = 1
        ax = fig.add_subplot(panel[branch_index, 0])
        ax.set_title(BRANCH_NAMES[branch], loc="left", pad=28, fontsize=12, weight="semibold")
        ax.imshow(rows, interpolation="none", aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(
            [step * layers + layer for step in range(steps) for layer in layer_ticks],
            [str(layer) for _ in range(steps) for layer in layer_ticks], fontsize=7, color=MUTED,
        )
        for tick, layer in zip(ax.get_xticklabels(), layer_ticks * steps, strict=True):
            if layer in (0, layers - 1):
                tick.set_ha("left" if layer == 0 else "right")
        ax.set_xlabel("Layer index within step", labelpad=3)
        ax.set_yticks(range(len(maps)), labels)
        ax.set_ylabel("Threshold")
        ax.tick_params(axis="both", length=0, pad=5)
        ax.hlines(np.arange(len(maps) - 1) + 0.5, -0.5, steps * layers - 0.5, color="white", lw=0.45)
        for step in range(steps):
            if step:
                ax.axvline(step * layers - 0.5, color="#8297a7", lw=0.8)
            ax.text(
                (step + 0.5) * layers - 0.5, 1.04, f"Step {step}",
                ha="center", va="bottom", fontsize=8.5, color=INK, transform=ax.get_xaxis_transform(),
            )
        for spine in ax.spines.values():
            spine.set_color(GRID)

        counts_ax = fig.add_subplot(panel[branch_index, 1], sharey=ax)
        counts_ax.set_title("Reused cells", pad=10, fontsize=9)
        counts_ax.set_xlim(0, 1)
        counts_ax.set_axis_off()
        for y, count in enumerate(rows.sum(axis=1)):
            counts_ax.text(0.5, y, str(count), ha="center", va="center", fontsize=9, color=INK)

    save(fig, out, "reuse_map_grid")


def changes_from(maps):
    return [
        (prev, curr, curr.cells - prev.cells, prev.cells - curr.cells)
        for prev, curr in zip(maps, maps[1:])
    ]


def change_panel(ax, matrix, labels, steps, name, color, left):
    shade = matplotlib.colors.LinearSegmentedColormap.from_list(
        "changes", ["#e1edf3", color], N=12,
    )
    cmap = ListedColormap([COMPUTE, *shade(np.linspace(0, 1, 12))])
    maximum = max(1, matrix.max())
    bounds = np.r_[-0.5, np.linspace(0.5, maximum + 0.5, 13)]
    ax.imshow(matrix, cmap=cmap, norm=BoundaryNorm(bounds, cmap.N), aspect="auto", interpolation="none")
    ax.set_title(name, loc="left", pad=12, fontsize=10.5, weight="semibold")
    ax.set_xticks(range(steps), [str(step) for step in range(steps)], fontsize=8)
    ax.set_xlabel("Denoising step")
    if left:
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_ylabel("Threshold change")
    else:
        ax.set_yticks(range(len(labels)), [])
    ax.tick_params(length=0, pad=5)
    ax.hlines(np.arange(len(labels) - 1) + 0.5, -0.5, steps - 0.5, color="white", lw=0.7)
    ax.vlines(np.arange(steps - 1) + 0.5, -0.5, len(labels) - 0.5, color="white", lw=0.7)
    for (y, x), count in np.ndenumerate(matrix):
        if count:
            ax.text(x, y, str(count), ha="center", va="center", fontsize=8,
                    color="white" if count / maximum > 0.68 else INK)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def plot_map_changes(out, pair, maps, steps):
    changes = changes_from(maps)
    labels = [f"{old.threshold}→{new.threshold}" for old, new, _, _ in changes]
    added = np.array([[sum(cell[2] == branch for cell in item[2]) for branch in BRANCHES] for item in changes])
    removed = np.array([[sum(cell[2] == branch for cell in item[3]) for branch in BRANCHES] for item in changes])
    step_added, step_removed = (
        np.array([[sum(cell[0] == step for cell in item[column]) for step in range(steps)] for item in changes])
        for column in (2, 3)
    )
    fig = plt.figure(figsize=(13.5, 8.6))
    title(
        fig,
        pair,
        "Reuse changes between neighboring thresholds",
        "Bars count newly reused and recomputed cells. Diamonds mark the net change in reuse count.",
    )
    layout = fig.add_gridspec(
        2, 2, left=0.111, right=0.972, bottom=0.095, top=0.872, height_ratios=(1.06, 1),
        hspace=0.44, wspace=0.09,
    )
    bars = fig.add_subplot(layout[0, :])
    x = np.arange(len(changes))
    add_colors = [TEAL, "#75bcae"]
    remove_colors = [ORANGE, "#e3a070"]
    for branch_i, branch in enumerate(BRANCHES):
        name = BRANCH_NAMES[branch]
        bars.bar(x, added[:, branch_i], width=0.7, color=add_colors[branch_i],
                 bottom=added[:, :branch_i].sum(axis=1), label=f"New reuse · {name}")
        bars.bar(x, -removed[:, branch_i], width=0.7, color=remove_colors[branch_i],
                 bottom=-removed[:, :branch_i].sum(axis=1), label=f"Recompute · {name}")
    net = added.sum(axis=1) - removed.sum(axis=1)
    bars.scatter(x, net, marker="D", s=23, c=INK, edgecolors="white", linewidths=0.55, zorder=4, label="Net change")
    for position, gain, loss in zip(x, added.sum(axis=1), removed.sum(axis=1), strict=True):
        if gain:
            bars.annotate(f"+{gain}", (position, gain), xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8, color=TEAL)
        if loss:
            bars.annotate(f"−{loss}", (position, -loss), xytext=(0, -3), textcoords="offset points",
                          ha="center", va="top", fontsize=8, color=ORANGE)
    bars.axhline(0, color=INK, lw=0.8)
    bars.set_xticks(x, labels, fontsize=8)
    bars.set_ylabel("Change in number of cells")
    bars.set_axisbelow(True)
    bars.yaxis.grid(True, color=GRID, lw=0.5)
    bars.margins(x=0.02, y=0.14)
    bars.spines[["top", "right"]].set_visible(False)
    handles, labels_by_artist = bars.get_legend_handles_labels()
    by_label = dict(zip(labels_by_artist, handles, strict=True))
    order = [f"{mode} · {BRANCH_NAMES[branch]}" for mode in ("New reuse", "Recompute") for branch in BRANCHES]
    order.append("Net change")
    bars.legend([by_label[label] for label in order], order, loc="upper right", bbox_to_anchor=(1, 1.13), ncol=5)

    change_panel(fig.add_subplot(layout[1, 0]), step_added, labels, steps,
                 "Newly reused cells by step", TEAL, True)
    change_panel(fig.add_subplot(layout[1, 1]), step_removed, labels, steps,
                 "Recomputed cells by step", ORANGE, False)
    fig.text(0.111, 0.025, "Blank cells indicate zero changes. Step counts sum across attention and MLP.",
             color=MUTED, fontsize=8)
    save(fig, out, "reuse_map_changes")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def write_tables(out, pair, maps, steps, layers):
    write_csv(
        out / "reuse_map_by_step.csv",
        ("pair", "threshold", "step", "branch", "reused_cells", "total_cells", "map_sha256"),
        ((pair, item.threshold, step, branch,
          sum(s == step and b == branch for s, _, b in item.cells), layers, item.sha256)
         for item in maps for step in range(steps) for branch in BRANCHES),
    )
    write_csv(
        out / "reuse_map_transitions.csv",
        ("pair", "from_threshold", "to_threshold", "step", "branch", "previous_reused",
         "current_reused", "newly_reused", "recomputed", "net_change"),
        ((pair, old.threshold, new.threshold, step, branch,
          sum(s == step and b == branch for s, _, b in old.cells),
          sum(s == step and b == branch for s, _, b in new.cells),
          gain, loss, gain - loss)
         for old, new, added, removed in changes_from(maps)
         for step in range(steps) for branch in BRANCHES
         for gain, loss in [(sum(s == step and b == branch for s, _, b in added),
                             sum(s == step and b == branch for s, _, b in removed))]),
    )


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--libero-run", type=Path)
    args.add_argument("--robocasa-run", type=Path)
    args.add_argument("--maps", nargs=2, metavar=("PAIR", "MAP_DIRECTORY"), action="append", default=[])
    args.add_argument("--out", type=Path, required=True)
    ns = args.parse_args()
    inputs = {pair: Path(directory) for pair, directory in ns.maps}
    for pair in PAIR_LABELS:
        run = ns.libero_run if pair.endswith("-libero") else ns.robocasa_run
        if run is not None:
            inputs.setdefault(pair, run / pair / "maps")
    if not inputs or set(inputs) - set(PAIR_LABELS):
        args.error("Provide a benchmark run or one or more recognized pair names and map directories.")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    for pair, source in inputs.items():
        maps, steps, layers = load_maps(source, pair)
        out = ns.out / pair
        out.mkdir(parents=True, exist_ok=True)
        plot_reuse_grid(out, pair, maps, steps, layers)
        plot_map_changes(out, pair, maps, steps)
        write_tables(out, pair, maps, steps, layers)
        print(f"{pair}: {len(maps)} maps, {steps} steps, {layers} layers")


if __name__ == "__main__":
    main()
