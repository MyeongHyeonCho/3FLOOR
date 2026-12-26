#!/usr/bin/env python3
"""CPU simulator worker for paired LIBERO rollout pilots."""

import argparse
from multiprocessing.connection import Listener
import os
from pathlib import Path
import traceback

import numpy as np
import torch

from capture_libero import SUITES, convert, reset_environment, sha256


ACTION_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
MAX_STEPS = {"libero_spatial": 280, "libero_10": 520}


def observation_payload(observation, language):
    nested = {"video": {}, "state": {}, "language": {}}
    for key, value in convert(observation, language).items():
        kind, name = key.split(".", 1)
        array = value[None, ...]
        nested[kind][name] = array.tolist() if kind == "language" else array
    return nested


def sim_actions(actions):
    arrays = [np.asarray(actions[key]) for key in ACTION_KEYS]
    shape = arrays[0].shape
    if len(shape) != 3 or shape[0] != 1 or shape[1] < 1 or shape[2] != 1:
        raise ValueError("LIBERO actions must be shaped [1, horizon, 1]")
    if any(array.shape != shape or not np.isfinite(array).all() for array in arrays):
        raise ValueError("Every predicted action field must be finite and match the same horizon")
    output = np.concatenate(arrays, axis=2)[0].copy()
    # Official GR00T LIBERO wrapper maps normalized gripper opening [0, 1]
    # to RoboSuite's signed control, with the opposite polarity.
    output[:, -1] = -np.sign(2.0 * output[:, -1] - 1.0)
    return output


class Pilot:
    def __init__(self):
        from libero.libero import benchmark

        self.suites = {name: benchmark.get_benchmark_dict()[name]() for name in SUITES}
        self.env = None
        self.stopped = True

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def reset(self, suite, task_id, init_index):
        from libero.libero import get_libero_path

        task_ids, num_presets, seed_base = SUITES[suite]
        if task_id not in task_ids or init_index < 0 or init_index >= num_presets:
            raise ValueError("Task or initial state is outside 3FLOOR's evaluation roster")
        self.close()
        self.suite = suite
        self.task = self.suites[suite].get_task(task_id)
        seed = seed_base + 100 * task_id + init_index
        bddl = Path(get_libero_path("bddl_files")) / self.task.problem_folder / self.task.bddl_file
        init_path = Path(get_libero_path("init_states")) / self.task.problem_folder / self.task.init_states_file
        preset = np.asarray(torch.load(init_path, map_location="cpu", weights_only=False)[init_index])
        self.env, observation, self.gate = reset_environment(bddl, preset, seed, skip_discarded_renders=True)
        self.steps = 0
        self.stopped = False
        return {
            "observation": observation_payload(observation, self.task.language),
            "task": self.task.name, "seed": seed, "suite": suite, "task_id": task_id, "init_index": init_index,
            "preset_sha256": sha256(preset), "settled_state_sha256": sha256(self.env.get_sim_state()),
            "success": False, "done": False, "steps": 0,
        }

    def step(self, actions, n_action_steps):
        if self.stopped or self.env is None:
            raise RuntimeError("Reset the simulator before stepping")
        if n_action_steps < 1:
            raise ValueError("n_action_steps must be positive")
        remaining = MAX_STEPS[self.suite] - self.steps
        chunk = sim_actions(actions)[:min(n_action_steps, remaining)]
        success = False
        for index, action in enumerate(chunk):
            self.gate.capture = index == len(chunk) - 1
            observation, _, terminated, _ = self.env.step(action)
            self.steps += 1
            success = bool(self.env.check_success())
            if success or terminated or self.steps == MAX_STEPS[self.suite]:
                self.stopped = True
                break
        return {
            "observation": None if self.stopped else observation_payload(observation, self.task.language),
            "steps": self.steps, "executed_actions": index + 1, "success": success,
            "done": self.stopped,
        }


def serve(socket_path):
    os.umask(0o077)
    with Listener(str(socket_path), family="AF_UNIX") as listener:
        print(f"Ready: {socket_path}", flush=True)
        with listener.accept() as connection:
            pilot = Pilot()
            try:
                while True:
                    request = connection.recv()
                    op = request["op"]
                    if op == "close":
                        break
                    if op == "reset":
                        reply = pilot.reset(request["suite"], request["task_id"], request["init_index"])
                    elif op == "step":
                        reply = pilot.step(request["actions"], request.get("n_action_steps", 8))
                    else:
                        raise ValueError(f"Unexpected request {op!r}")
                    connection.send(reply)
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
    serve(parser.parse_args().socket)
