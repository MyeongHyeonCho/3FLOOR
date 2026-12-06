"""Build the slide comparison from the published trade-off and DiTPA tables."""
import argparse
import csv
from hashlib import sha256
import json
from math import nan
from pathlib import Path

import coco_style as style
from plot_tradeoff import rows


PAIRS = {
    "pi-libero": ("π0.5\nLIBERO", 2),
    "gr00t-libero": ("GR00T N1.6\nLIBERO", 1),
    "gr00t-robocasa": ("GR00T N1.6\nRoboCasa24", 2),
    "xiaomi-robocasa": ("Xiaomi-Robotics-1\nRoboCasa24", 3),
}
METHODS = ("Naive", "DiTPA", "Ours")
TRADEOFF = "data/success_latency_tradeoff.csv"
DITPA_SUCCESS = Path("../ditpa_eval/success_rate.csv")
DITPA_LATENCY = Path("../ditpa_eval/summary.csv")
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
        row["pair"]: row for row in rows(root / DITPA_LATENCY) if row["condition"] == "ditpa"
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
        if pair in ditpa_latency:
            timing = ditpa_latency[pair]
            ditpa.update(
                e2e_p50_ms=timing["e2e_p50_ms"], latency_samples=timing["samples"],
                latency_variant="Consecutive-step reuse on LIBERO-Long",
                latency_hardware="Jetson Thor", latency_source=DITPA_LATENCY.as_posix(),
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
    fig, (success_axis,) = style.layout(left=.086, right=.888, bottom=.36, top=.86)
    latency_axis = success_axis.twinx()
    style.axis(success_axis)
    style.axis(latency_axis, grid=None)
    style.ticks(success_axis, (0, 20, 40, 60, 80, 100))
    style.ticks(latency_axis, (0, .25, .5, .75, 1, 1.25))
    success_axis.set_ylabel("Success rate (%)", labelpad=9)
    latency_axis.set_ylabel("Normalized E2E P50\n(Naive = 1)", labelpad=7)
    marker_to_success_scale = success_axis.get_ylim()[1] / latency_axis.get_ylim()[1]

    ticks, method_labels = [], []
    for index, (pair, (label, _)) in enumerate(PAIRS.items()):
        start = 3.1 * index
        xs = [start + offset for offset in range(len(METHODS))]
        ticks.extend(xs)
        method_labels.extend(METHODS)
        group = [point for point in points if point["pair"] == pair]
        for x, point in zip(xs, group, strict=True):
            if "success_rate_pct" in point:
                rate = float(point["success_rate_pct"])
                success_axis.bar(x, rate, width=.72, color=style.BLACK, zorder=3)
                approx = "≈" if point["method"] == "DiTPA" else ""
                # Keep success labels clear of normalized latency markers above the bars.
                marker_height = marker_to_success_scale * point.get("e2e_p50_vs_naive", nan)
                label_height = marker_height if rate <= marker_height <= rate + 16 else rate
                success_axis.annotate(
                    f"{approx}{rate:.1f}", (x, label_height), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", clip_on=False,
                )
            elif "e2e_p50_ms" not in point:
                success_axis.text(x, 9, "N/A", ha="center", va="center")

        latency_axis.plot(
            xs, [point.get("e2e_p50_vs_naive", nan) for point in group],
            color=style.RED, marker="o", markersize=7, markeredgewidth=1.6,
            markerfacecolor=style.WHITE, zorder=5,
        )
        if index:
            success_axis.axvline(start - .55, color=style.BLACK, linewidth=.8, zorder=2)
        success_axis.text(
            start + 1, -.27, label, transform=success_axis.get_xaxis_transform(),
            ha="center", va="top", weight="bold", clip_on=False,
        )

    success_axis.set_xticks(ticks, method_labels)
    success_axis.set_xlim(-.58, ticks[-1] + .58)
    fig.text(
        .5, .022, "DiTPA-τ success · consecutive-step DiTPA latency on LIBERO-Long",
        ha="center", va="bottom",
    )
    style.RECORDS.clear()
    style.save(fig, out / "ditpa_comparison")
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
