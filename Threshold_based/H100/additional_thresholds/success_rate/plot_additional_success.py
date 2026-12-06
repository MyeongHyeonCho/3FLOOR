#!/usr/bin/env python3
"""Render all base and added H100 success cohorts in CoCo Style v1.6."""

import argparse
import importlib.util
import json
from pathlib import Path


def render(results, output, plotter_source):
    spec = importlib.util.spec_from_file_location("h100_coco_renderer", plotter_source)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load the CoCo renderer at {plotter_source}")
    plotter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plotter)
    plan = json.loads((results / "plan.json").read_text(encoding="utf-8"))
    plotter.PANELS = tuple(
        (pair, caption, tuple(plan[pair]["thresholds"]), steps, layers)
        for pair, caption, _, steps, layers in plotter.PANELS
    )
    summaries, provenance = plotter.load_summaries(results, include_latency=False)
    datasets = {name: dict(plotter.DATASETS[name]) for name in ("success-only", "dense-profile")}
    datasets["success-only"].update(total_episodes=4320, added_episodes=1920, base_episodes=2400)
    configs = [config for config in plotter.FIGURES if config[4] in datasets]
    output.mkdir(parents=True, exist_ok=True)
    family = plotter.configure_fonts_and_style()
    report = {
        "style_spec": "CoCo Style Figure v1.6",
        "benchmark": "RoboCasa Kitchen 24",
        "datasets": datasets,
        "figures": [plotter.draw_figure(output, config, summaries, provenance, family, datasets)
                    for config in configs],
        "matplotlib_version": plotter.matplotlib.__version__,
    }
    (output / "figure_generation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plotter", type=Path)
    args = parser.parse_args()
    render(args.results, args.out, args.plotter or args.results / "plot_h100.py")


if __name__ == "__main__":
    main()
