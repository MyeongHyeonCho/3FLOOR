"""Nominal repeated action-expert MAC savings per inference, vs the same model's dense 10 steps.

Mean step and branch MACs are the calibration-shape estimates saved by each benchmark.
One-off vision/language prefill and state encoding, CPU work and simulator steps are excluded.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "groot-libero": ("groot/n16/results/calibration/maps", "M_40",
                     {"base10": 10, "M_40": None, "S6": 6, "S4": 4, "U_r4": None, "M_60": None}),
    "groot-kitchen": ("groot16-robocasa/results/calibration/maps", "M_40",
                      {"base10": 10, "S6": 6, "M_40": None, "native4": 4, "S2": 2, "N4_native_M_40": None}),
    "xiaomi-kitchen": ("xiaomi/maps", "M40_N10",
                       {"S10": 10, "S6": 6, "M40_N10": None, "S5": 5, "S3": 3, "M40_N5": None}),
}


def _map_cost(folder, name):
    data = json.loads((folder / f"{name}.json").read_text())
    steps = data["steps"]
    if "cells" in data:  # Xiaomi uses the same two branch MAC costs in all 36 layers.
        costs = data["mean_branch_mac"]
        cells = [(k, cell // 2, cell % 2) for k, cell in data["cells"]]
        per_layer = [costs] * 36
        per_step = data["mean_step_mac"]
        stored_fraction = data["saved_expert_mac"]
    else:  # GR00T's self- and cross-attention blocks have different costs.
        branch_index = {"attn": 0, "mlp": 1}
        cells = [(k, layer, branch_index[branch]) for k, layer, branch in data["plan"]]
        per_layer = data["mean_branch_macs"]
        per_step = data["mean_dense_step_macs"]
        stored_fraction = data["saved_within_schedule"]
    if len(set(cells)) != len(cells) or any(not (0 < k < steps and 0 <= l < len(per_layer)) for k, l, _ in cells):
        raise ValueError(f"Invalid cells in {folder}/{name}.json")
    skipped = math.fsum(per_layer[layer][branch] for _, layer, branch in cells)
    if not math.isclose(skipped / (steps * per_step), stored_fraction, abs_tol=1e-9):
        raise ValueError(f"Map and stored MAC estimate disagree for {name}")
    return steps, per_step, skipped


def mac_savings(pair_key):
    """Return {measured condition: fraction of dense ten-step denoising MACs removed}."""
    directory, reference, modes = EXPERIMENTS[pair_key]
    folder = ROOT / directory
    reference_steps, dense_step, _ = _map_cost(folder, reference)
    if reference_steps != 10:
        raise ValueError(f"Expected ten-step calibration in {reference}")
    baseline = 10 * dense_step
    result = {}
    for name, dense_steps in modes.items():
        if dense_steps is None:
            steps, per_step, skipped = _map_cost(folder, name)
            remaining = steps * per_step - skipped
        else:
            remaining = dense_steps * dense_step
        result[name] = 1 - remaining / baseline
    return result
