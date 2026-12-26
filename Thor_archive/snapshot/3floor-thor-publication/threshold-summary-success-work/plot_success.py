"""Read normalized success CSVs and render CoCo v1.6 figures."""

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap


def label(condition):
    return "Dense" if condition == "dense" else condition.removeprefix("th")


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def tested_conditions(rows):
    modes = tuple(row["condition"] for row in rows)
    if not modes or modes[0] != "dense" or len(set(modes)) != len(modes):
        raise ValueError("Expected Dense first, followed by unique threshold conditions")
    thresholds = [float(mode.removeprefix("th")) for mode in modes[1:]]
    if not all(a > b for a, b in zip(thresholds, thresholds[1:])):
        raise ValueError("Threshold conditions must descend")
    return modes


def setup_x(ax, conditions):
    ax.set_xticks(range(len(conditions)), list(map(label, conditions)))
    ax.set_xlim(-0.55, len(conditions) - 0.45)


def draw_success(style, rows, model, platform):
    conditions = tested_conditions(rows)
    episodes = {int(row["episodes"]) for row in rows}
    if len(episodes) != 1:
        raise ValueError(f"Success denominator differs by condition on {platform}")
    n = episodes.pop()
    total = [int(row["successes"]) for row in rows]
    gained = [int(row["gained"]) for row in rows]
    lost = [int(row["lost"]) for row in rows]
    if n < 1 or any(
        not (0 <= s <= n and 0 <= a <= n - total[0] and 0 <= b <= total[0] and s == total[0] + a - b)
        for s, a, b in zip(total, gained, lost, strict=True)
    ) or gained[0] or lost[0]:
        raise ValueError(f"Invalid Dense-paired success counts on {platform}")
    fig, (rates, changes) = style.layout(2, left=.06, right=.977, bottom=.25, top=.85, gap=.08)
    fig.text(.5, .965, model, ha="center", va="top", weight="bold")
    for ax in (rates, changes):
        style.axis(ax)
        setup_x(ax, conditions)
    positions = range(len(conditions))
    params = {"width": .74, "edgecolor": style.BLACK, "linewidth": .40, "zorder": 3}
    rates.bar(positions, [100 * count / n for count in total], color=style.BLACK, **params)
    rates.set_ylabel("Success rate (%)")
    style.ticks(rates, (0, 25, 50, 75, 100))
    changes.bar(positions, gained, color=style.GREEN, **params)
    changes.bar(positions, [-count for count in lost], color=style.RED, **params)
    changes.set_ylabel("Paired episodes")
    style.ticks(changes, style.nice_ticks(-max(1, max(lost)), max(1, max(gained)), integer=True))
    style.reference(changes, 0)
    style.caption(rates, f"(a) {platform}, n = {n} per condition")
    style.caption(changes, "(b) Failure → success (+), success → failure (−)")
    return fig


def task_index(rows, success_rows):
    conditions = tested_conditions(success_rows)
    labels, index = {}, {}
    for row in rows:
        task = row["task_id"]
        key = row["condition"], task
        if key in index or (task in labels and row["task_label"] != labels[task]):
            raise ValueError(f"Duplicate or inconsistent task metadata {key}")
        wins, n = int(row["successes"]), int(row["episodes"])
        if not 0 <= wins <= n or n < 1:
            raise ValueError(f"Invalid task count {key}")
        labels[task] = row["task_label"]
        index[key] = wins, n
    if set(index) != {(mode, task) for mode in conditions for task in labels}:
        raise ValueError("Incomplete task-by-condition matrix")
    for row in success_rows:
        per_task = [index[row["condition"], task] for task in labels]
        aggregate = sum(wins for wins, _ in per_task), sum(n for _, n in per_task)
        if aggregate != (int(row["successes"]), int(row["episodes"])):
            raise ValueError(f"Task and aggregate success differ for {row['condition']}")
    if any(index[mode, task][1] != index["dense", task][1] for mode in conditions for task in labels):
        raise ValueError("Task denominators differ from Dense")
    return conditions, labels, index


def task_groups(labels):
    by_suite = (
        [task for task in labels if task.startswith("libero_spatial:")],
        [task for task in labels if task.startswith("libero_10:")],
    )
    if all(by_suite) and sum(map(len, by_suite)) == len(labels):
        return by_suite
    if len(labels) > 24:
        raise ValueError("The CoCo task figure fits up to 24 tasks")
    split = (len(labels) + 1) // 2
    as_list = list(labels)
    return as_list[:split], as_list[split:]


def draw_tasks(style, rows, success_rows, model, platform):
    conditions, labels, index = task_index(rows, success_rows)
    left = .112 if len(labels) > 13 else .082
    fig, axes = style.layout(2, left=left, right=.978, bottom=.185, top=.912, gap=.115)
    fig.text(.5, .980, f"{model} · {platform}", ha="center", va="top", weight="bold")
    palette = ListedColormap([style.RED, style.WHITE, style.GREEN])
    n_set = {n for _, n in index.values()}
    uniform = len(n_set) == 1
    for ax, tasks in zip(axes, task_groups(labels), strict=True):
        style.axis(ax, grid=None)
        matrix = np.array([[index[mode, task][0] for mode in conditions] for task in tasks])
        ax.imshow(np.sign(matrix - matrix[:, :1]), cmap=palette, vmin=-1.5, vmax=1.5,
                  aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(conditions)), list(map(label, conditions)))
        ax.set_yticks(range(len(tasks)), [labels[task] for task in tasks])
        ax.set_xlim(-.5, len(conditions) - .5)
        ax.set_ylim(len(tasks) - .5, -.5)
        ax._coco_categorical_y = True
        for edge in np.arange(.5, len(conditions) - .5):
            ax.axvline(edge, color=style.BLACK, linewidth=.40)
        for edge in np.arange(.5, len(tasks) - .5):
            ax.axhline(edge, color=style.BLACK, linewidth=.40)
        for y, task in enumerate(tasks):
            for x, mode in enumerate(conditions):
                wins, n = index[mode, task]
                ax.text(x, y, str(wins) if uniform else f"{wins}/{n}",
                        ha="center", va="center", clip_on=True)
    counted = f"Successes out of {next(iter(n_set))}" if uniform else "Successes / episodes"
    fig.text(.5, .019, f"{counted}. Green exceeds Dense, red falls below Dense.",
             ha="center", va="bottom")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--primary", required=True, help="Name of the primary rollout platform")
    parser.add_argument("--model", required=True, help="Model and benchmark label")
    parser.add_argument("--style", type=Path, required=True)
    args = parser.parse_args()
    spec = spec_from_file_location("threshold_coco_style", args.style)
    style = module_from_spec(spec)
    spec.loader.exec_module(style)
    primary = load_csv(args.data / "success_primary.csv")
    figures = [
        ("success_primary", draw_success(style, primary, args.model, args.primary)),
        ("success_by_task_primary",
         draw_tasks(style, load_csv(args.data / "success_by_task_primary.csv"), primary, args.model, args.primary)),
        ("success_thor", draw_success(style, load_csv(args.data / "success_thor.csv"), args.model, "Jetson Thor")),
    ]
    for name, fig in figures:
        style.save(fig, args.out / name)
    style.write_report(args.out / "success-coco-validation.json")


if __name__ == "__main__":
    main()
