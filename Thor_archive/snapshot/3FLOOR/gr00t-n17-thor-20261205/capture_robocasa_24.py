"""Capture native RoboCasa Panda Omron reset observations for the 24 kitchen tasks."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
from itertools import repeat
import json
import multiprocessing
import os
from pathlib import Path
import random
import subprocess

import numpy as np


TAG = "robocasa_panda_omron"
TRAINED = {
    "CoffeeSetupMug",
    "PnPCounterToMicrowave",
    "PnPMicrowaveToCounter",
    "TurnOffStove",
}
CAMERAS = {
    "left_view": "res256_image_side_0",
    "right_view": "res256_image_side_1",
    "wrist_view": "res256_image_wrist_0",
}


def kitchen_tasks(config: Path) -> list[dict]:
    assignments = ast.parse(config.read_text()).body
    candidates = [
        ast.literal_eval(node.value)
        for node in assignments
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "TASKS" for target in node.targets)
    ]
    if len(candidates) != 1 or [task["task_id"] for task in candidates[0]] != list(range(24)):
        raise ValueError(f"Expected canonical ordered 24-task suite in {config}")
    return candidates[0]


def convert_observation(observation: dict, modalities: dict, task_name: str) -> dict:
    data = {}
    for key in modalities["video"]["modality_keys"]:
        image = observation[f"video.{CAMERAS[key]}"]
        if image.shape != (256, 256, 3) or image.dtype != np.uint8 or np.ptp(image) == 0:
            raise ValueError(f"{task_name}: invalid camera frame {key}")
        data[f"video.{key}"] = image[np.newaxis].copy()
    for key in modalities["state"]["modality_keys"]:
        state = np.asarray(observation[f"state.{key}"], dtype=np.float32)
        if state.ndim != 1 or not state.size or not np.isfinite(state).all():
            raise ValueError(f"{task_name}: invalid state {key}")
        data[f"state.{key}"] = state[np.newaxis].copy()
    for key in modalities["language"]["modality_keys"]:
        language = observation[key]
        if not isinstance(language, str) or not language.strip():
            raise ValueError(f"{task_name}: missing instruction")
        data[f"language.{key}"] = np.asarray([language])
    return data


def capture(task: dict, split: str, seed: int, modalities: dict) -> tuple[dict, dict]:
    import gymnasium as gym
    import robocasa.utils.gym_utils.gymnasium_groot  # noqa: F401

    name = task["task_name"]
    env_id = f"{TAG}/{name}_PandaOmron_Env"
    random.seed(seed)
    np.random.seed(seed)
    env = gym.make(env_id, enable_render=True, seed=seed, disable_env_checker=True)
    try:
        observation, _ = env.reset(seed=seed)
        source = env.unwrapped.env
        if source.action_dim != 12 or source.obj_instance_split != "B":
            raise ValueError(f"{name}: unexpected action or object-split contract")

        data = convert_observation(observation, modalities, name)
        hashes = {key: hashlib.sha256(data[f"video.{key}"].tobytes()).hexdigest()
                  for key in modalities["video"]["modality_keys"]}
        metadata = {
            "task": name,
            "task_id": task["task_id"],
            "env_id": env_id,
            "seed": seed,
            "split": split,
            "training_task": name in TRAINED,
            "layout_id": int(source.layout_id),
            "style_id": int(source.style_id),
            "object_split": source.obj_instance_split,
            "canonical_episode_step_cap": task["horizon"],
            "camera_sha256": hashes,
        }
        return data, metadata
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-config", type=Path, required=True)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    import robocasa

    tasks = kitchen_tasks(args.task_config)
    config = json.loads(args.processor.read_text())
    modalities = config["processor_kwargs"]["modality_configs"][TAG]
    resets = [("calibration", task, 20000 + task["task_id"]) for task in tasks if task["task_name"] in TRAINED]
    resets += [("evaluation", task, 10000 + task["task_id"]) for task in tasks]
    values = {}
    samples = []
    splits, reset_tasks, seeds = zip(*resets)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        captures = pool.map(capture, reset_tasks, splits, seeds, repeat(modalities))
        for arrays, info in captures:
            for key, array in arrays.items():
                values.setdefault(key, []).append(array)
            samples.append(info)
            print(f'{len(samples)}/{len(resets)} {info["split"]} {info["task"]} seed {info["seed"]}', flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    archive = args.out.with_suffix(".npz")
    pending_archive = args.out.with_suffix(".pending.npz")
    np.savez(pending_archive, **{key: np.stack(rows) for key, rows in values.items()})
    pending_archive.replace(archive)
    revision = subprocess.check_output(
        ["git", "-C", str(Path(robocasa.__file__).resolve().parents[1]), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    manifest = {
        "task_catalog_source": str(args.task_config.resolve()),
        "checkpoint_processor": str(args.processor.resolve()),
        "source": "Native simulator reset observations; no synthetic camera or proprioception values",
        "robocasa_revision": revision,
        "embodiment": TAG,
        "camera_mapping": CAMERAS,
        "renderer": os.environ.get("MUJOCO_GL"),
        "dependencies": {
            name: importlib.metadata.version(name) for name in ("numpy", "mujoco", "robosuite", "gymnasium")
        },
        "task_coverage": "All 24 original kitchen task names. Checkpoint training covers four of those tasks.",
        "samples": samples,
    }
    pending_manifest = args.out.with_suffix(".pending.json")
    pending_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    pending_manifest.replace(args.out.with_suffix(".json"))


if __name__ == "__main__":
    main()
