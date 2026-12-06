"""Verify static threshold maps and draw the published CoCo v1.6 map views."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb
import numpy as np

import coco_style as style


PAIRS = {
    "pi-libero": (10, 18, (98, 96, 94, 92, 90, 88, 86, 84, 82, 80, 78)),
    "gr00t-libero": (4, 32, (98, 96, 94, 92, 90, 88, 86, 84, 82, 80, 78)),
    "gr00t-robocasa": (4, 32, (98, 96, 94, 92, 90, 88, 86, 82, 78)),
    "xiaomi-robocasa": (5, 36, (96, 94, 92, 90, 88, 86, 84, 82, 80, 76, 72)),
}
BRANCHES = ("attn", "mlp")
MAP_COLORS = (style.WHITE, style.RED, style.YELLOW, style.BLACK)
MAP_KEYS = ("Both computed", "Attention reused", "MLP reused", "Both reused")
RATE_COLORS = (style.WHITE, style.YELLOW, style.GREEN, style.BLUE, style.BLACK)
RATE_KEYS = ("0%", ">0 to <50%", "50 to <80%", "80 to <100%", "100%")


@dataclass
class StaticMap:
    threshold: str
    filename: str
    sha256: str
    payload: bytes
    cells: frozenset
    mask: np.ndarray
    source: dict


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git_read(repo, rev, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{rev}:{path}"])


def ros_source(pair, edge, name):
    base = edge >= (94 if pair == "gr00t-robocasa" else 88)
    branch = "success_rate" if base else "additional_thresholds/round2"
    return f"Threshold_based/H100/{branch}/{pair}/maps/{name}"


def verified_maps(pair, repo, rev, source_run):
    index = json.loads((source_run / "map-index.json").read_text())
    steps, layers, edges = PAIRS[pair]
    thor_dir = "thor_latency_libero" if pair.endswith("-libero") else "thor_latency_robocasa24"
    for edge in edges:
        threshold = f"{edge / 100:.2f}"
        filename = f"th{threshold}.json"
        rel = f"{pair}/maps/{filename}"
        record = index[rel]
        payload = (source_run / rel).read_bytes()
        hash_value = digest(payload)
        source = record.get("source") or ros_source(pair, edge, filename)
        thor_source = f"Threshold_based/5090/{thor_dir}/models/{rel}"
        if hash_value != record["sha256"] or payload != git_read(repo, rev, source):
            raise ValueError(f"Map differs from verified platform source {source}")
        if payload != git_read(repo, rev, thor_source):
            raise ValueError(f"Map differs from published Thor source {thor_source}")
        entry = {
            "source_commit": rev,
            "source_path": source,
            "thor_published_path": thor_source,
            "thor_verified_run": source_run.name,
            "sha256": hash_value,
            "reuse_cells": record.get("reuse_cells", record.get("reused_cells")),
        }
        yield parse_map(pair, steps, layers, threshold, filename, payload, entry)


def parse_map(pair, steps, layers, threshold, filename, payload, source):
    data = json.loads(payload)
    if (data["pair"], data["threshold"], data["steps"], data["layers"]) != (pair, threshold, steps, layers):
        raise ValueError(f"Unexpected metadata in {pair}/{filename}")
    cells = frozenset(tuple(row) for row in data["plan"])
    if len(cells) != len(data["plan"]) or len(cells) != source["reuse_cells"]:
        raise ValueError(f"Invalid cell count in {pair}/{filename}")
    if digest(payload) != source["sha256"]:
        raise ValueError(f"Map SHA-256 differs for {pair}/{filename}")
    mask = np.zeros((steps, layers, len(BRANCHES)), dtype=np.uint8)
    for step, layer, branch in cells:
        if not (0 < step < steps and 0 <= layer < layers and branch in BRANCHES):
            raise ValueError(f"Invalid map cell in {pair}/{filename}: {step, layer, branch}")
        mask[step, layer, BRANCHES.index(branch)] = 1
    return StaticMap(threshold, filename, source["sha256"], payload, cells, mask, source)


def bundled_maps(pair, root):
    directory = root / pair
    index = json.loads((directory / "data/map-index.json").read_text())
    steps, layers, edges = PAIRS[pair]
    for edge in edges:
        threshold = f"{edge / 100:.2f}"
        filename = f"th{threshold}.json"
        yield parse_map(pair, steps, layers, threshold, filename,
                        (directory / "maps" / filename).read_bytes(), index[filename])


def csv_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def write_data(pair, maps, output):
    maps_dir = output / "maps"
    data_dir = output / "data"
    maps_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    for item in maps:
        (maps_dir / item.filename).write_bytes(item.payload)
    (data_dir / "map-index.json").write_text(
        json.dumps({item.filename: item.source for item in maps}, indent=2) + "\n")
    steps, layers, _ = PAIRS[pair]
    by_step = []
    by_threshold = []
    for item in maps:
        for code, branch in enumerate(BRANCHES):
            counts = item.mask[:, :, code].sum(axis=1)
            for step, count in enumerate(counts):
                by_step.append((pair, item.threshold, step, branch, int(count), layers,
                                100 * count / layers, item.sha256))
            count = counts.sum()
            by_step.append((pair, item.threshold, "All", branch, int(count), steps * layers,
                            100 * count / (steps * layers), item.sha256))
        total = steps * layers * len(BRANCHES)
        by_threshold.append((pair, item.threshold, len(item.cells), total,
                             100 * len(item.cells) / total, item.sha256))
    fields = ("pair", "threshold", "step", "branch", "reuse_cells", "total_cells", "reuse_pct", "map_sha256")
    csv_rows(data_dir / "reuse_by_step.csv", fields, by_step)
    csv_rows(data_dir / "reuse_by_threshold.csv", fields[:2] + fields[4:], by_threshold)

    changes = []
    step_changes = []
    for old, new in zip(maps, maps[1:]):
        added = new.cells - old.cells
        removed = old.cells - new.cells
        changes.append((pair, old.threshold, new.threshold, len(old.cells), len(new.cells),
                        len(added), len(removed), len(added) - len(removed)))
        for step in range(steps):
            for branch in BRANCHES:
                n_added = sum(s == step and b == branch for s, _, b in added)
                n_removed = sum(s == step and b == branch for s, _, b in removed)
                step_changes.append((pair, old.threshold, new.threshold, step, branch, n_added,
                                     n_removed, n_added - n_removed))
    fields = ("pair", "higher_threshold", "lower_threshold", "previous_reuse_cells", "current_reuse_cells",
              "newly_reused_cells", "recomputed_cells", "net_change")
    csv_rows(data_dir / "reuse_map_changes.csv", fields, changes)
    csv_rows(data_dir / "reuse_map_changes_by_step.csv", fields[:3] + ("step", "branch") + fields[5:],
             step_changes)
    return changes


def check_pixels(fig, panels, colors):
    fig.canvas.draw()
    canvas = np.asarray(fig.canvas.buffer_rgba())
    reference = np.rint(255 * np.array([to_rgb(c) for c in colors])).astype("uint8")
    for ax, state in panels:
        yy, xx = np.indices(state.shape)
        pixels = ax.transData.transform(np.column_stack((xx.ravel(), yy.ravel()))).astype(int)
        rgb = canvas[canvas.shape[0] - 1 - pixels[:, 1], pixels[:, 0], :3]
        if not np.array_equal(rgb, reference[state.ravel()]):
            raise ValueError("Rendered map cell differs from verified source")


def map_figure(group):
    multi_panel = len(group) > 1
    fig, axes = style.layout(len(group), left=.057 if multi_panel else .11, right=.976,
                             gap=.045, bottom=.29, top=.79)
    palette = ListedColormap(MAP_COLORS)
    panels = []
    for index, (item, ax) in enumerate(zip(group, axes, strict=True)):
        steps, layers, _ = item.mask.shape
        state = (item.mask[:, :, 0] + 2 * item.mask[:, :, 1]).T
        style.axis(ax, grid=None)
        ax.imshow(state, cmap=palette, norm=BoundaryNorm(np.arange(5) - .5, 4),
                  interpolation="nearest", origin="lower", aspect="auto", rasterized=True)
        ax.set_xticks(range(steps))
        layer_ticks = sorted({*range(0, layers, 5 if layers < 20 else 10), layers - 1})
        if layers - layer_ticks[-2] <= 3:
            layer_ticks.pop(-2)
        ax.set_yticks(layer_ticks)
        ax._coco_categorical_y = True
        ax.set_xlim(-.5, steps - .5)
        ax.set_ylim(-.5, layers - .5)
        for edge in np.arange(.5, steps - 1):
            ax.axvline(edge, color=style.BLACK, linewidth=.35)
        ax.set_xlabel("Denoising step")
        prefix = f"({chr(97 + index)}) " if multi_panel else ""
        style.caption(ax, f"{prefix}Th {item.threshold}")
        panels.append((ax, state))
    axes[0].set_ylabel("Expert layer")
    style.legend(fig, axes, list(zip(MAP_KEYS, MAP_COLORS, strict=True)))
    check_pixels(fig, panels, MAP_COLORS)
    return fig


def branch_figure(maps):
    fig, axes = style.layout(2, left=.06, right=.98, gap=.06, bottom=.25, top=.78)
    steps = maps[0].mask.shape[0]
    panels = []
    for branch, (ax, label) in enumerate(zip(axes, ("Attention", "MLP"), strict=True)):
        rates = 100 * np.stack([m.mask[:, :, branch].mean(axis=1) for m in maps], axis=1)
        rates = np.vstack((rates, rates.mean(axis=0)))
        codes = np.select((rates == 0, rates < 50, rates < 80, rates < 100), (0, 1, 2, 3), default=4)
        style.axis(ax, grid=None)
        ax.imshow(codes, cmap=ListedColormap(RATE_COLORS), norm=BoundaryNorm(np.arange(6) - .5, 5),
                  interpolation="nearest", origin="upper", aspect="auto", rasterized=True)
        ax._coco_categorical_y = True
        ax.set_xticks(range(len(maps)), [m.threshold for m in maps])
        step_ticks = [*range(0, steps, 2 if steps > 5 else 1), steps]
        ax.set_yticks(step_ticks, ["All" if s == steps else str(s) for s in step_ticks])
        ax.set_xlim(-.5, len(maps) - .5)
        ax.set_ylim(steps + .5, -.5)
        for edge in np.arange(.5, len(maps) - 1):
            ax.axvline(edge, color=style.BLACK, linewidth=.35)
        for edge in np.arange(.5, steps):
            ax.axhline(edge, color=style.BLACK, linewidth=.35)
        style.caption(ax, f"({chr(97 + branch)}) {label}")
        panels.append((ax, codes))
    axes[0].set_ylabel("Denoising step")
    style.legend(fig, axes, list(zip(RATE_KEYS, RATE_COLORS, strict=True)))
    check_pixels(fig, panels, RATE_COLORS)
    return fig


def changes_figure(changes):
    fig, axes = style.layout(2, left=.06, right=.977, gap=.08, bottom=.25, top=.89)
    ticks = style.nice_ticks(0, max(max(row[5:7]) for row in changes) * 1.03, zero=True, integer=True)
    for col, (ax, label) in enumerate(zip(axes, ("Newly reused", "Recomputed"), strict=True)):
        style.axis(ax)
        ax.set_xticks(range(len(changes)), [row[2] for row in changes])
        ax.set_xlim(-.55, len(changes) - .45)
        ax.bar(range(len(changes)), [row[5 + col] for row in changes], width=.74,
               color=style.BLACK, edgecolor=style.BLACK, linewidth=.40, zorder=3)
        style.ticks(ax, ticks)
        ax.set_ylabel("Reuse cells")
        style.caption(ax, f"({chr(97 + col)}) {label} vs. previous Th")
    return fig


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--rev", default="5856edde89032a9edafedc272d8c5619074f6775")
    parser.add_argument("--libero-run", type=Path)
    parser.add_argument("--robocasa-run", type=Path)
    parser.add_argument("--from-summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair", choices=PAIRS)
    args = parser.parse_args()
    if args.from_summary is None and not (args.repo and args.libero_run and args.robocasa_run):
        parser.error("Specify --from-summary or --repo with both verified run directories.")
    for pair in ((args.pair,) if args.pair else PAIRS):
        if args.from_summary:
            maps = list(bundled_maps(pair, args.from_summary))
        else:
            run_dir = args.libero_run if pair.endswith("-libero") else args.robocasa_run
            maps = list(verified_maps(pair, args.repo, args.rev, run_dir))
        output = args.out / pair
        changes = write_data(pair, maps, output)
        dest = output / "figures"
        style.RECORDS.clear()
        for offset in range(0, len(maps), 2):
            group = maps[offset:offset + 2]
            label = "_".join(m.threshold.replace(".", "") for m in group)
            style.save(map_figure(group), dest / f"01_threshold_maps_{label}")
        style.save(branch_figure(maps), dest / "02_branch_reuse")
        style.save(changes_figure(changes), dest / "02b_map_changes")
        style.write_report(dest / "coco-maps-validation.json")
        print(f"{pair}: verified {len(maps)} maps, {len(changes)} adjacent comparisons", flush=True)


if __name__ == "__main__":
    run()
