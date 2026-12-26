"""Render the two Thor timing passes using the published CoCo layout."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

CHARTS = (
    ("e2e_latency", "End-to-end policy\nlatency (ms)", (("P50", "e2e_p50_ms"), ("P90", "e2e_p90_ms")), "numeric"),
    ("action_latency", "Action Transformer\nlatency (ms)", (("P50", "action_p50_ms"), ("P90", "action_p90_ms")), "numeric"),
    ("e2e_speedup", "End-to-end speedup\nvs. dense (×)", (("P50 speedup", "e2e_speedup_vs_dense"),), "speedup"),
    ("action_speedup", "Action Transformer\nspeedup vs. dense (×)", (("P50 speedup", "action_speedup_vs_dense"),), "speedup"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--style", required=True, type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("robocasa_coco_style", args.style)
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    family = style.configure_fonts_and_style()
    summary_path = args.out / "summary.csv"
    with summary_path.open(newline="", encoding="utf-8") as file:
        raw = list(csv.DictReader(file))
    plan = json.loads((args.out / "plan.json").read_text())
    summaries = {}
    for pair, _, _, _, _ in style.PANELS:
        rows = [row for row in raw if row["pair"] == pair]
        expected = ["dense", *(f"th{v}" for v in plan[pair]["thresholds"])]
        if [row["condition"] for row in rows] != expected or any(int(row["n"]) != 24 for row in rows):
            raise ValueError(f"Expected 24 fixed observations in each condition of {pair}")
        summaries[pair] = []
        for row in rows:
            values = {key: float(row[key]) for _, _, series, _ in CHARTS for _, key in series}
            if not all(math.isfinite(value) and value > 0 for value in values.values()):
                raise ValueError(f"Invalid timing statistics for {pair}/{row['condition']}")
            summaries[pair].append(dict(condition=row["condition"], **values))

    destination = args.out / "figures"
    destination.mkdir(exist_ok=True)
    dataset = {"caption": "Fixed-input replay (24 observations per model and condition, seed 0)",
               "observations_per_model_and_condition": 24, "seed": 0}
    provenance = {"summary.csv": hashlib.sha256(summary_path.read_bytes()).hexdigest()}
    reports = [style.draw_figure(destination, (*chart, "thor-fixed-input"), summaries, provenance,
                                 family, {"thor-fixed-input": dataset}) for chart in CHARTS]
    (destination / "figure_generation_report.json").write_text(json.dumps({
        "style_spec": "CoCo Style Figure v1.6", "benchmark": "RoboCasa Kitchen 24 on Jetson Thor",
        "dataset": dataset, "figures": reports,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
