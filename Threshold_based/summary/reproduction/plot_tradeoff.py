"""Compare primary success and Jetson Thor P50 policy latency by reuse condition."""
import argparse
import csv
from math import isfinite
from pathlib import Path

import coco_style as style


SUCCESS_HARDWARE = {
    "pi-libero": "RTX 5090",
    "gr00t-libero": "RTX 5090",
    "gr00t-robocasa": "H100",
    "xiaomi-robocasa": "H100",
}
SUCCESS_TABLE = "success_primary.csv"
LATENCY_TABLE = "latency_thor.csv"


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def tradeoff_rows(pair, data):
    successes = rows(data / SUCCESS_TABLE)
    timings = rows(data / LATENCY_TABLE)
    conditions = [row["condition"] for row in successes]
    if not conditions or conditions[0] != "dense" or len(set(conditions)) != len(conditions):
        raise ValueError(f"Expected Dense and unique threshold conditions for {pair}")
    if conditions != [row["condition"] for row in timings]:
        raise ValueError(f"Condition order differs for success and latency of {pair}")
    denom = int(successes[0]["episodes"])
    samples = int(timings[0]["samples_e2e"])
    if denom <= 0 or samples <= 0:
        raise ValueError(f"Missing success or latency samples for {pair}")
    points = []
    for success, timing in zip(successes, timings, strict=True):
        n_successes = int(success["successes"])
        p50 = float(timing["e2e_p50_ms"])
        if (int(success["episodes"]) != denom or int(timing["samples_e2e"]) != samples
                or not 0 <= n_successes <= denom or not isfinite(p50) or p50 <= 0):
            raise ValueError(f"Invalid sample size or result for {pair}/{success['condition']}")
        points.append(dict(
            pair=pair, condition=success["condition"], success_hardware=SUCCESS_HARDWARE[pair],
            success_episodes=denom, successes=n_successes, success_rate_pct=100 * n_successes / denom,
            success_source=SUCCESS_TABLE, latency_hardware="Jetson Thor", latency_samples_e2e=samples,
            latency_e2e_p50_ms=timing["e2e_p50_ms"], latency_source=LATENCY_TABLE,
        ))
    return points


def main(root):
    for pair, success_hardware in SUCCESS_HARDWARE.items():
        pair_root = root / pair
        data = pair_root / "data"
        points = tradeoff_rows(pair, data)
        x = [float(point["latency_e2e_p50_ms"]) for point in points]
        y = [point["success_rate_pct"] for point in points]
        fig, (ax,) = style.layout(left=0.12, right=0.965, bottom=0.33, top=0.88)
        style.axis(ax, grid="both")
        delta = max(x) - min(x)
        style.ticks(ax, style.nice_ticks(min(x) - 0.07 * delta, max(x) + 0.09 * delta), "x")
        style.ticks(ax, style.nice_ticks(max(0, min(y) - 0.75), min(100, max(y) + 0.75)))
        ax.tick_params(axis="x", pad=12)
        ax.plot(x, y, marker="o", markersize=6, color=style.BLACK, linewidth=1.55, zorder=3)
        any_dense, = ax.plot(x[0], y[0], marker="s", markersize=8, color=style.BLACK, zorder=4)
        any_dense.set_clip_on(False)
        ax.set_xlabel("Jetson Thor P50 policy latency (ms)")
        ax.set_ylabel("Success rate (%)")
        denom = points[0]["success_episodes"]
        samples = points[0]["latency_samples_e2e"]
        final_th = points[-1]["condition"].removeprefix("th")
        # Endpoint labels live in the caption so success values at 100% stay clear.
        style.caption(ax, f"{success_hardware} success (n={denom}) · Thor latency (n={samples}) · Dense (■) to Th {final_th}")
        out = pair_root / "figures" / "tradeoff"
        style.RECORDS.clear()
        style.save(fig, out / "06_latency_success")
        style.write_report(out / "coco-validation.json")
        with (data / "success_latency_tradeoff.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(points[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
