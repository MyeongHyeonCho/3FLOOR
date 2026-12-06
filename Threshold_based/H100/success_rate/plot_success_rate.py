#!/usr/bin/env python3
"""Render the verified H100 Kitchen 24 success cohort in CoCo Style v1.6."""

import argparse
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Directory containing both success summaries")
    parser.add_argument("--out", type=Path, required=True, help="Directory for PDFs, PNGs and provenance")
    parser.add_argument("--plotter", type=Path, help="Source of the shared CoCo renderer; defaults to results/plot_h100.py")
    args = parser.parse_args()

    source = args.plotter or args.results / "plot_h100.py"
    spec = importlib.util.spec_from_file_location("h100_plotter", source)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load the shared CoCo renderer at {source}")
    plotter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plotter)

    summaries, provenance = plotter.load_summaries(args.results, include_latency=False)
    schedules = ("success-only", "dense-profile")
    datasets = {schedule: plotter.DATASETS[schedule] for schedule in schedules}
    configs = [config for config in plotter.FIGURES if config[4] in datasets]
    if {config[0] for config in configs} != {"success_rate", "reuse_cell_share", "paired_success_changes"}:
        raise ValueError("Expected the three success and reuse figure definitions")

    family = plotter.configure_fonts_and_style()
    args.out.mkdir(parents=True, exist_ok=True)
    figures = [plotter.draw_figure(args.out, config, summaries, provenance, family, datasets)
               for config in configs]
    report = {
        "style_spec": "CoCo Style Figure v1.6",
        "benchmark": "RoboCasa Kitchen 24",
        "datasets": datasets,
        "figures": figures,
        "matplotlib_version": plotter.matplotlib.__version__,
    }
    manifest = args.out / "figure_generation_report.json"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)


if __name__ == "__main__":
    main()
