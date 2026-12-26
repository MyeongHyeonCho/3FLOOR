#!/usr/bin/env python3
"""Render official LIBERO saved initial states for GR00T N1.7 latency replay."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np


SUITES = {
    "libero_spatial": (tuple(range(10)), 10, 1000),
    "libero_10": ((0, 8, 9), 20, 5000),
}
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def sha256(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def axis_angle(quaternion):
    """Match the official GR00T LIBERO adapter's xyzw conversion."""
    quat = np.asarray(quaternion).copy()
    scalar = float(np.clip(quat[3], -1.0, 1.0))
    denominator = math.sqrt(1.0 - scalar**2)
    if math.isclose(denominator, 0.0):
        return np.zeros(3)
    return quat[:3] * (2.0 * math.acos(scalar) / denominator)


def convert(obs, language):
    position = np.asarray(obs["robot0_eef_pos"])
    rotation = axis_angle(obs["robot0_eef_quat"])
    output = {
        "video.image": np.ascontiguousarray(obs["agentview_image"][None, ::-1, ::-1]),
        "video.wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][None, ::-1, ::-1]),
        "state.gripper": np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[None],
        "language.annotation.human.action.task_description": np.asarray([language]),
    }
    for key, value in zip(("x", "y", "z", "roll", "pitch", "yaw"), (*position, *rotation), strict=True):
        output[f"state.{key}"] = np.array([[value]], dtype=np.float32)
    return output


def reset_environment(bddl_file, preset, seed, skip_discarded_renders):
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=str(bddl_file), camera_heights=256, camera_widths=256)
    try:
        # The pinned LeRobot factory performs one unseeded reset at construction.
        env.reset()
        random.seed(seed)
        np.random.seed(seed)
        env.seed(seed)
        env.reset()
        env.set_init_state(preset)
        gate = None
        if skip_discarded_renders:
            from observation_render_gate import ObservationRenderGate

            gate = ObservationRenderGate(env.env)
        for step in range(10):
            if gate is not None:
                gate.capture = step == 9
            obs, _, _, _ = env.step(DUMMY_ACTION)
        if env.check_success():
            raise RuntimeError("Unexpected success before the policy takes an action")
        return env, obs, gate
    except BaseException:
        env.close()
        raise


def reset_observation(bddl_file, preset, seed, skip_discarded_renders):
    env, obs, _ = reset_environment(bddl_file, preset, seed, skip_discarded_renders)
    try:
        return obs, sha256(env.get_sim_state())
    finally:
        env.close()


def capture(suite_name, init_indices, output_dir, selected_tasks=None, skip_discarded_renders=False):
    import torch
    import mujoco
    from libero.libero import benchmark, get_libero_path

    task_ids, num_init, seed_base = SUITES[suite_name]
    if selected_tasks is not None:
        if len(set(selected_tasks)) != len(selected_tasks) or not set(selected_tasks).issubset(task_ids):
            raise ValueError(f"{suite_name} uses distinct tasks from {list(task_ids)}")
        task_ids = selected_tasks
    if not init_indices or len(set(init_indices)) != len(init_indices) or any(
        idx < 0 or idx >= num_init for idx in init_indices
    ):
        raise ValueError(f"{suite_name} uses distinct initial-state indices 0 through {num_init - 1}")
    suite = benchmark.get_benchmark_dict()[suite_name]()
    rows = []
    metadata = []
    for task_id in task_ids:
        task = suite.get_task(task_id)
        init_file = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        presets = torch.load(init_file, map_location="cpu", weights_only=False)
        for init_index in init_indices:
            seed = seed_base + 100 * task_id + init_index
            preset = np.asarray(presets[init_index])
            obs, state_hash = reset_observation(bddl_file, preset, seed, skip_discarded_renders)
            rows.append(convert(obs, task.language))
            metadata.append({
                "suite": suite_name, "task_id": task_id, "task": task.name, "init_index": init_index,
                "seed": seed, "init_states_file": init_file.name, "bddl_file": bddl_file.name,
                "preset_sha256": sha256(preset), "settled_state_sha256": state_hash,
            })
            print(f"{suite_name} task={task_id} init={init_index}", flush=True)
    arrays = {key: np.stack([sample[key] for sample in rows]) for key in rows[0]}
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / f"{suite_name}.npz", **arrays)
    manifest = {
        "kind": "rendered official simulator reset observations",
        "policy_adapter": "GR00T N1.7 LIBERO: 180-degree RGB rotation, xyzw to axis angle",
        "libero_source": str(Path(get_libero_path("benchmark_root"))),
        "mujoco_version": mujoco.__version__,
        "renderer": os.environ.get("MUJOCO_GL"),
        "discarded_settling_rgb_rendered": not skip_discarded_renders,
        "settle_steps": 10,
        "samples": metadata,
    }
    (output_dir / f"{suite_name}.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--init-indices", nargs="+", type=int)
    parser.add_argument("--task-ids", nargs="+", type=int)
    parser.add_argument("--skip-discarded-renders", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    capture(args.suite, args.init_indices if args.init_indices is not None else range(SUITES[args.suite][1]),
            args.out, args.task_ids, args.skip_discarded_renders)
