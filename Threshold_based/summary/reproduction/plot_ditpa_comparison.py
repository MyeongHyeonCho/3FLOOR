"""Build the slide comparison from the published trade-off and DiTPA tables."""
import argparse
import csv
from hashlib import sha256
import json
from math import nan
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import coco_style as style
from plot_tradeoff import rows


PAIRS = {
    "pi-libero": ("π0.5\nLIBERO", 2),
    "gr00t-libero": ("GR00T N1.6\nLIBERO", 1),
    "gr00t-robocasa": ("GR00T N1.6\nRoboCasa24", 2),
    "xiaomi-robocasa": ("Xiaomi-Robotics-1\nRoboCasa24", 3),
}
METHODS = ("Naive", "DiTPA", "Ours")
LATENCY_COLORS = {"Naive": "#B9B9B9", "DiTPA": "#1D376B", "Ours": "#16999D"}
SUCCESS_COLOR = "#DE6025"
TRADEOFF = "data/success_latency_tradeoff.csv"
DITPA_SUCCESS = Path("../ditpa_eval/success_rate.csv")
DITPA_LATENCY_SOURCES = {
    Path("../ditpa_eval/summary.csv"): "Consecutive-step reuse on LIBERO-Long",
    Path("../ditpa_eval/gr00t-robocasa/summary.csv"): "Consecutive-step reuse on RoboCasa24",
    Path("../ditpa_eval/xiaomi-robocasa/summary.csv"): "Four denoising updates on RoboCasa24",
}
DITPA_USER_SUCCESS = {"gr00t-robocasa": 63.3, "xiaomi-robocasa": 73.7}
FIELDS = (
    "pair", "method", "tradeoff_latency_rank", "tradeoff_condition", "map_path", "map_sha256",
    "success_rate_pct", "success_count", "success_episodes", "success_variant",
    "success_hardware", "success_source", "e2e_p50_ms", "e2e_p50_vs_naive", "latency_samples",
    "latency_variant", "latency_hardware", "latency_source",
)


def tradeoff_metric(pair, method, point):
    variant = "Dense" if method == "Naive" else "Threshold map"
    return dict(
        pair=pair, method=method, tradeoff_condition=point["condition"],
        success_rate_pct=point["success_rate_pct"], success_count=point["successes"],
        success_episodes=point["success_episodes"], success_variant=variant,
        success_hardware=point["success_hardware"], success_source=f"{pair}/{TRADEOFF}",
        e2e_p50_ms=point["latency_e2e_p50_ms"], latency_samples=point["latency_samples_e2e"],
        latency_variant=variant, latency_hardware=point["latency_hardware"],
        latency_source=f"{pair}/{TRADEOFF}",
    )


def comparison_rows(root):
    ditpa_success = {row["pair"]: row for row in rows(root / DITPA_SUCCESS)}
    ditpa_latency = {
        row["pair"]: (row, source, variant)
        for source, variant in DITPA_LATENCY_SOURCES.items()
        for row in rows(root / source)
        if row["condition"] == "ditpa"
    }
    for pair, (_, rank) in PAIRS.items():
        points = rows(root / pair / TRADEOFF)
        dense, = (point for point in points if point["condition"] == "dense")
        thresholds = sorted(
            (point for point in points if point["condition"].startswith("th")),
            key=lambda point: float(point["latency_e2e_p50_ms"]),
        )
        selected = thresholds[rank - 1]
        map_path = Path(pair) / "maps" / f"{selected['condition']}.json"
        map_index = json.loads((root / pair / "data/map-index.json").read_text(encoding="utf-8"))
        digest = sha256((root / map_path).read_bytes()).hexdigest()
        if digest != map_index[map_path.name]["sha256"]:
            raise ValueError(f"Unexpected reuse map SHA-256 for {map_path}")
        naive = tradeoff_metric(pair, "Naive", dense)

        ditpa = dict(pair=pair, method="DiTPA")
        if pair in ditpa_success:
            success = ditpa_success[pair]
            ditpa.update(
                success_rate_pct=success["success_rate_pct_approx"],
                success_episodes=success["episodes_from_figure"],
                success_variant=success["condition"], success_hardware="Unreported in figure",
                success_source=DITPA_SUCCESS.as_posix(),
            )
        elif pair in DITPA_USER_SUCCESS:
            ditpa.update(
                success_rate_pct=DITPA_USER_SUCCESS[pair],
                success_variant="User-specified",
                success_source="User input",
            )
        if pair in ditpa_latency:
            timing, source, variant = ditpa_latency[pair]
            ditpa.update(
                e2e_p50_ms=timing["e2e_p50_ms"], latency_samples=timing["samples"],
                latency_variant=variant,
                latency_hardware="Jetson Thor", latency_source=source.as_posix(),
            )
        ours = dict(
            tradeoff_metric(pair, "Ours", selected),
            tradeoff_latency_rank=rank, map_path=map_path.as_posix(), map_sha256=digest,
        )
        baseline = float(naive["e2e_p50_ms"])
        for point in (naive, ditpa, ours):
            if "e2e_p50_ms" in point:
                point["e2e_p50_vs_naive"] = float(point["e2e_p50_ms"]) / baseline
            yield point


def plot(points, out):
    fig, (success_axis,) = style.layout(
        left=.097, right=.903, bottom=.305, top=.84, size_cm=(45, 13.5),
    )
    latency_axis = success_axis.twinx()
    success_axis.set_zorder(latency_axis.get_zorder() + 1)
    success_axis.patch.set_visible(False)
    style.axis(success_axis, grid=None)
    style.axis(latency_axis)
    style.ticks(success_axis, (0, 20, 40, 60, 80, 100))
    style.ticks(latency_axis, (0, .25, .5, .75, 1, 1.25))
    success_axis.set_ylabel("Success rate (%)", labelpad=9)
    latency_axis.set_ylabel("Normalized E2E P50\n(Naive = 1)", labelpad=7)
    success_style = dict(
        color=SUCCESS_COLOR, marker="o", markersize=7, markeredgewidth=1.6,
        markerfacecolor=style.WHITE,
    )

    ticks, method_labels = [], []
    for index, (pair, (label, _)) in enumerate(PAIRS.items()):
        start = 3.3 * index
        xs = [start + offset for offset in range(len(METHODS))]
        ticks.extend(xs)
        method_labels.extend(METHODS)
        group = [point for point in points if point["pair"] == pair]
        for x, point in zip(xs, group, strict=True):
            if "e2e_p50_vs_naive" in point:
                latency_axis.bar(
                    x, point["e2e_p50_vs_naive"], width=.72, color=LATENCY_COLORS[point["method"]],
                    zorder=3,
                )
            elif "success_rate_pct" not in point:
                success_axis.text(x, 9, "N/A", ha="center", va="center")

        success_axis.plot(
            xs, [float(point.get("success_rate_pct", nan)) for point in group],
            clip_on=False, zorder=7, **success_style,
        )
        if index:
            success_axis.axvline(start - .65, color=style.BLACK, linewidth=.8, zorder=2)
        success_axis.text(
            start + 1, -.196, label, transform=success_axis.get_xaxis_transform(),
            ha="center", va="top", weight="bold", clip_on=False,
        )

    success_axis.set_xticks(ticks, method_labels)
    success_axis.set_xlim(-.58, ticks[-1] + .58)
    handles = [
        Patch(facecolor=LATENCY_COLORS[method], label=label)
        for method, label in zip(METHODS, ("Dense latency", "DiTPA latency", "Ours latency"), strict=True)
    ]
    handles.append(Line2D([], [], label="Success rate", **success_style))
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(.5, .995), ncols=4, frameon=False,
        borderaxespad=0, columnspacing=2.0, handlelength=1.65, handletextpad=.52,
    )
    style.RECORDS.clear()
    stem = out / "ditpa_comparison"
    style.save(fig, stem)
    style.RECORDS[str(stem)]["series_colors"] = {
        "latency": LATENCY_COLORS, "success_rate": SUCCESS_COLOR,
    }
    style.write_report(out / "coco-validation.json")


def main(root):
    points = list(comparison_rows(root))
    out = root / "ditpa_comparison"
    plot(points, out)
    with (out / "points.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().summary)
