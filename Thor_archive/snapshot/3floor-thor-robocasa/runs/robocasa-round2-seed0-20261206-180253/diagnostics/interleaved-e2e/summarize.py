"""Summarize repeated E2E replays and compare them to the condition-blocked run."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

PAIRS = ("gr00t-robocasa", "xiaomi-robocasa")
LABELS = ("GR00T N1.6", "Xiaomi-Robotics-1")
DIAGNOSTIC_CONTRASTS = {
    PAIRS[0]: [("0.90", "0.88"), ("0.90", "0.86"), ("0.86", "0.82"), ("0.82", "0.78")],
    PAIRS[1]: [("0.86", "0.84"), ("0.86", "0.82"), ("0.86", "0.80"), ("0.80", "0.76"), ("0.76", "0.72")],
}


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def median(x):
    return float(np.median(x))


def bin_mhz(clock_values):
    return round(median(clock_values) / 1e6, 1) if clock_values else ""


def main(root):
    out = root / "diagnostics/interleaved-e2e"
    with (root / "summary.csv").open(newline="", encoding="utf-8") as stream:
        primary = {(row["pair"], row["condition"]): row for row in csv.DictReader(stream)}
    with (out / "clock-samples.csv").open(newline="", encoding="utf-8") as stream:
        clocks = list(csv.DictReader(stream))
    timestamps = [int(row["monotonic_ns"]) for row in clocks]
    assert timestamps == sorted(timestamps), "Clock trace must be monotonic"

    summary = []
    comparisons = []
    for pair in PAIRS:
        meta = json.loads((out / pair / "metadata.json").read_text())
        modes = tuple(meta["map_sha256"])
        grouped = defaultdict(list)
        by_key = {}
        measured_clocks = defaultdict(lambda: defaultdict(list))
        for iteration in range(1, meta["rounds"] + 1):
            record = json.loads((out / pair / f"round-{iteration:02d}.json").read_text())
            assert record["metadata"] == meta and record["round"] == iteration
            assert len(record["samples"]) == 24 * len(modes)
            for row in record["samples"]:
                key = row["episode_id"]
                mode = row["condition"]
                run_key = (mode, iteration, key)
                assert run_key not in by_key and mode in modes
                assert np.isfinite(row["policy_ms"]) and row["policy_ms"] > 0
                by_key[run_key] = row["policy_ms"]
                grouped[mode].append(row["policy_ms"])
                start = bisect_left(timestamps, row["started_ns"])
                end = bisect_right(timestamps, row["stopped_ns"])
                if end > start:
                    for clock in ("gpu_gpc_hz", "emc_hz"):
                        measured_clocks[mode][clock].append(median([int(sample[clock]) for sample in clocks[start:end]]))
        base = median(grouped["dense"])
        original_samples = {}
        for mode in modes:
            measurements = grouped[mode]
            assert len(measurements) == 24 * meta["rounds"]
            original = primary[pair, mode]
            original_samples[mode] = {
                row["episode_id"]: row["policy_ms"]
                for row in json.loads((root / pair / "latency" / f"{mode}.json").read_text())["samples"]
            }
            summary.append(dict(pair=pair, condition=mode, samples=len(measurements),
                                block_e2e_p50_ms=float(original["e2e_p50_ms"]),
                                interleaved_e2e_p50_ms=median(measurements),
                                interleaved_e2e_p90_ms=float(np.percentile(measurements, 90)),
                                block_speedup=float(original["e2e_speedup_vs_dense"]),
                                interleaved_speedup=base / median(measurements),
                                calls_with_clock_samples=len(measured_clocks[mode]["gpu_gpc_hz"]),
                                median_gpu_mhz=bin_mhz(measured_clocks[mode]["gpu_gpc_hz"]),
                                median_emc_mhz=bin_mhz(measured_clocks[mode]["emc_hz"])))
        for high, low in DIAGNOSTIC_CONTRASTS[pair]:
            high = "th" + high
            low = "th" + low
            keys = list(original_samples[high])
            block = [original_samples[low][key] - original_samples[high][key] for key in keys]
            by_round = [
                [by_key[low, iteration, key] - by_key[high, iteration, key] for key in keys]
                for iteration in range(1, meta["rounds"] + 1)
            ]
            interleaved = np.median(by_round, axis=0)
            comparisons.append(dict(pair=pair, from_condition=high, to_condition=low, paired_tasks=len(keys),
                                    block_paired_delta_ms=median(block),
                                    block_slower_tasks=sum(delta > 0 for delta in block),
                                    interleaved_paired_delta_ms=median(interleaved),
                                    interleaved_slower_tasks=int(np.sum(interleaved > 0)),
                                    interleaved_round_median_ms=";".join(f"{median(values):.3f}" for values in by_round)))
    write_csv(out / "e2e_comparison.csv", summary)
    write_csv(out / "paired_e2e_contrasts.csv", comparisons)
    draw(summary, out)
    print(f"Verified {sum(row['samples'] for row in summary)} action-matched diagnostic samples, {len(clocks)} clock observations.")


def draw(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {x.name for x in font_manager.fontManager.ttflist}
    font = next(name for name in ("Liberation Sans", "DejaVu Sans") if name in fonts)
    plt.rcParams.update({"font.family": font, "font.size": 12})
    fig, plots = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    for axis, pair, name in zip(plots, PAIRS, LABELS, strict=True):
        rows = [row for row in summary if row["pair"] == pair]
        x = list(range(len(rows)))
        axis.axhline(1, color="#555555", linestyle=":", linewidth=1)
        axis.plot(x, [r["block_speedup"] for r in rows], "o--", color="#757575", label="Condition-blocked (24 calls)")
        axis.plot(x, [r["interleaved_speedup"] for r in rows], "s-", color="#006daa", label="Interleaved (72 calls)")
        axis.set_xticks(x, [r["condition"].replace("dense", "Dense").removeprefix("th") for r in rows])
        axis.set_xlabel("Cosine similarity threshold")
        axis.set_title(name)
        axis.grid(axis="y", alpha=0.22)
    plots[0].set_ylabel("E2E P50 speedup vs. Dense (×)")
    plots[1].legend(frameon=False, loc="upper left")
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"e2e_comparison.{suffix}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
