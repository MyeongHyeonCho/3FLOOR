"""GR00T N1.6 PandaOmron closed-loop and fixed-observation policy adapters."""

import hashlib
import os
from pathlib import Path
import sys
from threading import Lock

import numpy as np
import torch


ACTIONS_PER_QUERY = 8
ACTION_WIDTH = 12
LANGUAGE_KEY = "annotation.human.action.task_description"


def checked_actions(actions):
    actions = np.ascontiguousarray(actions, dtype=np.float32)
    if actions.shape != (ACTIONS_PER_QUERY, ACTION_WIDTH) or not np.isfinite(actions).all():
        raise ValueError(f"Unexpected PandaOmron action chunk shape or values: {actions.shape}")
    return actions


def simulator_actions(chunk):
    if len(chunk) != ACTIONS_PER_QUERY:
        raise ValueError("The simulator action chunk has an unexpected step count")
    keys = sorted(chunk[0])
    if any(row.keys() != chunk[0].keys() for row in chunk):
        raise ValueError("The simulator action chunk has inconsistent steps or keys")
    columns = [np.asarray([row[key] for row in chunk], dtype=np.float32).reshape(len(chunk), -1)
               for key in keys]
    return checked_actions(np.concatenate(columns, axis=1))


class InitialCapture:
    """Pass all simulator messages through and inspect the first query only."""

    def __init__(self, connection):
        self.connection = connection
        self.observation = None
        self.actions = None

    def recv(self):
        item = self.connection.recv()
        if self.observation is None and not isinstance(item, dict):
            encoded, step, _, done, _ = item
            if step != 0 or done:
                raise ValueError("The first GR00T simulator reply must be the reset observation")
            self.observation = {
                key: value if isinstance(value, str) else
                np.frombuffer(value[2], dtype=value[0]).reshape(value[1]).copy()
                for key, value in encoded.items()
            }
        return item

    def send(self, item):
        if self.actions is None and "chunk" in item:
            self.actions = simulator_actions(item["chunk"])
        self.connection.send(item)


class Adapter:
    steps = 4

    def __init__(self, project, core, stack):
        self.project = Path(project).resolve()
        self.core = core
        self.stack = stack
        self.connection = None
        kitchen = self.project / "groot16-robocasa"
        sys.path.insert(0, str(self.project / "groot/n16"))
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from reuse import ReuseController

        self.kitchen = kitchen
        self.rc = core.load_module("thor_groot_kitchen_runner", kitchen / "run.py")
        if list(self.rc.TASKS.items()) != list(core.KITCHEN.items()):
            raise ValueError("GR00T ordered Kitchen task manifest differs from the plan")
        self.task_index = {task: index for index, task in enumerate(self.rc.TASKS)}
        self.policy = Gr00tPolicy(EmbodimentTag.ROBOCASA_PANDA_OMRON, str(self.rc.MODELDIR), device="cuda:0")
        self.controller = ReuseController(self.policy.model.action_head)
        if self.controller.head.num_inference_timesteps != self.steps or len(self.controller.blocks) != 32:
            raise ValueError("Expected the native 4-step, 32-layer GR00T action head")
        self.action_module = self.controller.dit

    def configure(self, plan):
        self.plan = tuple(tuple(cell) for cell in plan)
        self.controller.configure(self.steps, self.plan)

    def noise_seed(self, job):
        return 100000 * job["seed"] + 1000 * self.task_index[job["task"]]

    @staticmethod
    def observation_sha256(observation):
        digest = hashlib.sha256()
        keys = sorted(key for key in observation if key.startswith("video."))
        if not keys:
            raise ValueError("GR00T observation has no camera frames")
        for key in keys:
            digest.update(observation[key].tobytes())
        return digest.hexdigest()

    @staticmethod
    def load_observation(path):
        with np.load(path, allow_pickle=False) as archive:
            observation = {key: archive[key] for key in archive.files}
        language = observation[LANGUAGE_KEY]
        if language.ndim != 0 or language.dtype.kind != "U":
            raise ValueError("GR00T capture instruction is not a scalar Unicode string")
        observation[LANGUAGE_KEY] = language.item()
        return observation

    def simulator(self):
        if self.connection is None:
            xiaomi = self.project / "xiaomi"
            env = dict(os.environ)
            interpreter = Path(env["TH_ROBO_PY"])
            sim_lib = interpreter.parent.parent / "lib"
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
                str(sim_lib), env.get("TH_ROBO_LD_LIBRARY_PATH"),
            )))
            env["PYTHONPATH"] = os.pathsep.join(map(str, (
                self.kitchen / "cache/sim-overlay",
                xiaomi / "sim-overlay",
                self.kitchen / "upstream/external_dependencies/robocasa",
                xiaomi / "robosuite-src",
            )))
            self.connection = self.core.pipe_worker(
                self.stack, [str(interpreter), str(self.kitchen / "sim_worker.py"), "--fd"], env,
            )
        return self.connection

    def rollout(self, job, condition, observation_path=None):
        captured = InitialCapture(self.simulator())
        config = {"steps": self.steps, "plan": self.plan}
        result = self.rc.run_episode(
            captured, self.policy, self.controller, condition, config, job["task"], job["seed"], Lock(),
        )
        if captured.observation is None or captured.actions is None or result["calls"] < 1:
            raise ValueError(f"No valid GR00T policy query in {job['id']}")
        if self.observation_sha256(captured.observation) != result["initial_rgb_sha256"]:
            raise ValueError(f"GR00T captured RGB differs from the pinned runner for {job['id']}")
        if observation_path is not None:
            path = Path(observation_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, **captured.observation)
            temporary.replace(path)
        return {
            "success": bool(result["success"]),
            "steps_env": int(result["env_steps"]),
            "calls": int(result["calls"]),
            "initial_state": result["initial_state_sha256"],
            "initial_observation": result["initial_rgb_sha256"],
            "instruction": result["instruction"],
            "first_action_sha256": hashlib.sha256(captured.actions.tobytes()).hexdigest(),
        }

    @torch.inference_mode()
    def predict(self, observation, job):
        self.controller.begin(self.noise_seed(job))
        prediction, _ = self.policy.get_action(self.rc.nested(observation, self.policy))
        if self.controller.reused != len(self.plan):
            raise ValueError("Observed GR00T branch reuse count differs from the fixed map")
        columns = []
        for key in sorted(prediction):
            values = np.asarray(prediction[key])
            if values.ndim != 3 or values.shape[0] != 1 or values.shape[1] < ACTIONS_PER_QUERY:
                raise ValueError(f"Invalid GR00T action tensor for {key}: {values.shape}")
            columns.append(values[0, :ACTIONS_PER_QUERY])
        return checked_actions(np.concatenate(columns, axis=1))
