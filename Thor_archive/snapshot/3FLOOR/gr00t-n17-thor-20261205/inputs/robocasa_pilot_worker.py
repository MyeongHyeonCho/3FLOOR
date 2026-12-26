#!/usr/bin/env python3
"""Run paired simulator pilots on the four tasks used to train the BC2 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import random
import sys
import traceback

import numpy as np

from capture_robocasa_24 import TAG, TRAINED, convert_observation, kitchen_tasks


ACTION_DIMS = {
    "gripper_close": 1,
    "end_effector_position": 3,
    "end_effector_rotation": 3,
    "base_motion": 4,
    "control_mode": 1,
}


def native_action_chunks(actions):
    arrays = {}
    horizon = None
    for key, dimension in ACTION_DIMS.items():
        array = np.asarray(actions[key])
        if array.ndim != 3 or array.shape[0] != 1 or not array.shape[1] or array.shape[2] != dimension:
            raise ValueError(f"RoboCasa action {key} must be shaped [1, horizon, {dimension}]")
        if not np.isfinite(array).all() or (horizon is not None and array.shape[1] != horizon):
            raise ValueError(f"RoboCasa action {key} has invalid values or mismatched horizon")
        horizon = array.shape[1]
        arrays[f"action.{key}"] = array[0]
    return arrays, horizon


class Pilot:
    def __init__(self, task_config, processor, render_every_step):
        self.tasks = {
            task["task_id"]: task for task in kitchen_tasks(task_config) if task["task_name"] in TRAINED
        }
        config = json.loads(processor.read_text())
        self.modalities = config["processor_kwargs"]["modality_configs"][TAG]
        self.render_every_step = render_every_step
        self.gate_source = task_config.parent
        self.env = None
        self.stopped = True

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def observation_payload(self, observation):
        nested = {"video": {}, "state": {}, "language": {}}
        for key, value in convert_observation(observation, self.modalities, self.task_name).items():
            kind, name = key.split(".", 1)
            batch = value[np.newaxis]
            nested[kind][name] = batch.tolist() if kind == "language" else batch
        return nested

    def reset(self, suite, task_id, init_index):
        import gymnasium as gym
        import robocasa.utils.gym_utils.gymnasium_groot  # noqa: F401

        if suite != "robocasa_24" or task_id not in self.tasks or init_index < 0:
            raise ValueError("Pilot reset requires a BC2 training task and a nonnegative reset index")
        self.close()
        task = self.tasks[task_id]
        self.task_name = task["task_name"]
        self.horizon = task["horizon"]
        seed = 10000 + init_index * 100 + task_id
        random.seed(seed)
        np.random.seed(seed)
        env_id = f"{TAG}/{self.task_name}_PandaOmron_Env"
        self.env = gym.make(env_id, enable_render=True, seed=seed, disable_env_checker=True)
        observation, _ = self.env.reset(seed=seed)
        native_env = self.env.unwrapped.env
        if native_env.action_dim != 12 or native_env.obj_instance_split != "B":
            raise ValueError("Unexpected Panda Omron action or object-split contract")
        self.gate = None
        if not self.render_every_step:
            sys.path.insert(0, str(self.gate_source))
            from observation_render_gate import ObservationRenderGate

            self.gate = ObservationRenderGate(native_env)
        self.steps = 0
        self.stopped = False
        settled_state = native_env.sim.get_state().flatten()
        return {
            "observation": self.observation_payload(observation),
            "suite": suite,
            "task_id": task_id,
            "task": self.task_name,
            "init_index": init_index,
            "seed": seed,
            "env_id": env_id,
            "layout_id": int(native_env.layout_id),
            "style_id": int(native_env.style_id),
            "max_steps": self.horizon,
            "settled_state_sha256": hashlib.sha256(settled_state.tobytes()).hexdigest(),
            "success": False,
            "done": False,
            "steps": 0,
        }

    def step(self, actions, n_action_steps):
        if self.stopped or self.env is None or n_action_steps < 1:
            raise ValueError("Step requires a running episode and a positive action count")
        chunks, available = native_action_chunks(actions)
        count = min(n_action_steps, available, self.horizon - self.steps)
        success = False
        for index in range(count):
            if self.gate is not None:
                self.gate.capture = index == count - 1
            obs, _, terminated, truncated, info = self.env.step(
                {key: chunk[index] for key, chunk in chunks.items()}
            )
            self.steps += 1
            success = bool(info["success"])
            self.stopped = success or terminated or truncated or self.steps == self.horizon
            if self.stopped:
                break
        return {
            "observation": None if self.stopped else self.observation_payload(obs),
            "steps": self.steps,
            "executed_actions": index + 1,
            "max_steps": self.horizon,
            "done": bool(self.stopped),
            "success": success,
        }


def serve(socket_path, pilot):
    os.umask(0o077)
    with Listener(str(socket_path), family="AF_UNIX") as listener:
        print(f"Ready: {socket_path}", flush=True)
        with listener.accept() as connection:
            try:
                while True:
                    request = connection.recv()
                    op = request["op"]
                    if op == "close":
                        break
                    if op == "reset":
                        response = pilot.reset(request["suite"], request["task_id"], request["init_index"])
                    elif op == "step":
                        response = pilot.step(request["actions"], request.get("n_action_steps", 8))
                    else:
                        raise ValueError(f"Unexpected request {op!r}")
                    connection.send(response)
            except EOFError:
                pass
            except Exception:
                connection.send({"error": traceback.format_exc()})
                raise
            finally:
                pilot.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--task-config", type=Path, required=True)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--render-every-step", action="store_true")
    args = parser.parse_args()
    serve(args.socket, Pilot(args.task_config, args.processor, args.render_every_step))
