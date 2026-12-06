"""Connect success and P50 policy latency using cohorts on the same hardware."""
import argparse
import csv
from pathlib import Path

import coco_style as style


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main(root):
    for pair in ("pi-libero", "gr00t-libero", "gr00t-robocasa", "xiaomi-robocasa"):
        pair_root = root / pair
        data = pair_root / "data"
        libero = pair.endswith("-libero")
        successes = rows(data / ("success_primary.csv" if libero else "success_thor.csv"))
        timings = rows(data / ("latency_rtx5090.csv" if libero else "latency_thor.csv"))
        if [row["condition"] for row in successes] != [row["condition"] for row in timings]:
            raise ValueError(f"Condition order differs for success and latency of {pair}")
        denom = int(successes[0]["episodes"])
        samples = int(timings[0]["samples_e2e"])
        if any(int(a["episodes"]) != denom or int(b["samples_e2e"]) != samples
               for a, b in zip(successes, timings, strict=True)):
            raise ValueError(f"Inconsistent cohort sizes for {pair}")
        x = [float(row["e2e_p50_ms"]) for row in timings]
        y = [100 * int(row["successes"]) / denom for row in successes]
        fig, (ax,) = style.layout(left=0.12, right=0.965, bottom=0.33, top=0.88)
        style.axis(ax, grid="both")
        delta = max(x) - min(x)
        style.ticks(ax, style.nice_ticks(min(x) - 0.07 * delta, max(x) + 0.09 * delta), "x")
        style.ticks(ax, style.nice_ticks(max(0, min(y) - 0.75), min(100, max(y) + 0.75)))
        ax.tick_params(axis="x", pad=12)
        ax.plot(x, y, marker="o", markersize=6, color=style.BLACK, linewidth=1.55, zorder=3)
        any_dense, = ax.plot(x[0], y[0], marker="s", markersize=8, color=style.BLACK, zorder=4)
        any_dense.set_clip_on(False)
        ax.set_xlabel("P50 policy latency (ms)")
        ax.set_ylabel("Success rate (%)")
        source = "RTX 5090" if libero else "Jetson Thor"
        final_th = timings[-1]["condition"].removeprefix("th")
        # Endpoint labels live in the caption so success values at 100% stay clear.
        style.caption(ax, f"{source} · Dense (■) to Th {final_th} · {denom} rollouts, {samples} timing calls per condition")
        out = pair_root / "figures" / "tradeoff"
        style.RECORDS.clear()
        style.save(fig, out / "06_latency_success")
        style.write_report(out / "coco-validation.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
