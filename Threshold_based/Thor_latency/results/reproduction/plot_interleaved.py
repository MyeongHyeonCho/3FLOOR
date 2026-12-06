"""Plot the published condition-blocked and interleaved E2E comparison."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NAMES = {"gr00t-robocasa": "GR00T N1.6", "xiaomi-robocasa": "Xiaomi-Robotics-1"}
BLOCKED = "#666b72"
INTERLEAVED = "#006c98"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    args = parser.parse_args()
    root = args.diagnostic
    summary = read_csv(root / "e2e_comparison.csv")
    pairs = read_csv(root / "paired_e2e_contrasts.csv")
    model = summary[0]["pair"]
    if {row["pair"] for row in summary + pairs} != {model}:
        parser.error("Provide the diagnostic directory for one model.")

    fig, (speed, delta) = plt.subplots(
        1, 2, figsize=(11.4, 4.3), width_ratios=(1.17, 1.0), layout="constrained")
    fig.suptitle(f"{NAMES[model]} · RoboCasa24 E2E repeatability", fontsize=15)
    for ax in (speed, delta):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    x = np.arange(len(summary))
    speed.axhline(1, ls=":", lw=1, color=BLOCKED)
    speed.grid(axis="y", alpha=0.24)
    speed.plot(x, [float(row["block_speedup"]) for row in summary], marker="o",
               ls="--", color=BLOCKED, label="Condition blocks · 24 calls")
    speed.plot(x, [float(row["interleaved_speedup"]) for row in summary], marker="s",
               color=INTERLEAVED, label="Interleaved · 72 calls")
    speed.set_xticks(x, [row["condition"].replace("dense", "Dense").removeprefix("th") for row in summary])
    speed.set(xlabel="Cosine similarity threshold", ylabel="E2E P50 speedup vs. Dense (×)")
    speed.set_ylim(0.98, speed.get_ylim()[1] + 0.10)
    speed.legend(loc="upper right", frameon=False, fontsize=8.5)

    y = np.arange(len(pairs))
    width = 0.30
    delta.axvline(0, ls=":", color=BLOCKED, lw=1)
    delta.grid(axis="x", alpha=0.24)
    delta.barh(y - width / 2, [float(r["block_paired_delta_ms"]) for r in pairs],
               height=width, color=BLOCKED)
    delta.barh(y + width / 2, [float(r["interleaved_paired_delta_ms"]) for r in pairs],
               height=width, color=INTERLEAVED)
    delta.set_yticks(y, [f"{r['from_condition'][2:]} → {r['to_condition'][2:]}" for r in pairs])
    delta.invert_yaxis()
    delta.set(xlabel="Median paired E2E change (ms)\nPositive values mean the lower Th was slower")
    for ext in ("png", "pdf"):
        fig.savefig(root / f"e2e_comparison.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
