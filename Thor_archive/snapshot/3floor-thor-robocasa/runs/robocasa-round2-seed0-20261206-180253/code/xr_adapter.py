"""XR-1 RoboCasa adapter for closed-loop rollouts and in-process Thor replay."""
import ast
from contextlib import nullcontext
import hashlib
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor


STEPS = 5
ACTIONS = 10


def action_digest(actions):
    return hashlib.sha256(np.ascontiguousarray(actions[:ACTIONS]).tobytes()).hexdigest()


def encode_request(data):
    # Preserve the pinned LocalClient's tensor representation. The direct replay
    # path skips only IPC, not processor inputs, dtype conversion or decoding.
    arrays = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            value = (value.float() if value.dtype == torch.bfloat16 else value).numpy()
        arrays[key] = value
    return arrays


def load_eval_client(path):
    """Import the pinned EvalClient without importing simulator-only modules."""
    tree = ast.parse(path.read_text(), filename=str(path))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("STATE_DIM", "ROBOT_TYPE", "ACTION_DIM"):
                constants[name] = ast.literal_eval(node.value)
    if constants != {"STATE_DIM": 60, "ROBOT_TYPE": "robocasa_mg", "ACTION_DIM": 7}:
        raise ValueError("Xiaomi RoboCasa evaluator constants differ from the pinned contract")
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EvalClient"]
    if len(classes) != 1:
        raise ValueError("Expected the pinned Xiaomi EvalClient")
    scope = {"__name__": "_thor_xiaomi_replay", "np": np, **constants}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), "exec"), scope)
    return scope["EvalClient"]


class Adapter:
    def __init__(self, project, core, stack):
        self.xiaomi = Path(project) / "xiaomi"
        self.core, self.stack = core, stack
        sys.path.insert(0, str(self.xiaomi))
        from action_reuse import ActionReuse
        from run_server import load_model, to_device

        torch.set_float32_matmul_precision("highest")
        self.model = load_model()
        self.engine = ActionReuse(self.model)
        self.action_module = self.model.dit
        if len(self.action_module.layers) != 36 or len(self.engine.branches) != 72:
            raise ValueError("Xiaomi action Transformer differs from the 36-layer contract")
        self.to_device = to_device
        self.cells = set()
        self.conn = None
        eval_client = load_eval_client(self.xiaomi / "upstream/eval_robocasa/main.py")
        self.policy = eval_client.__new__(eval_client)
        self.policy.processor = AutoProcessor.from_pretrained(
            str(self.xiaomi / "ckpt"), trust_remote_code=True, use_fast=False
        )
        self.policy.client = self.decode_direct

    def configure(self, plan):
        self.cells = {(step, 2 * layer + int(branch == "mlp")) for step, layer, branch in plan}

    @staticmethod
    def noise_seed(job):
        # The official evaluator hardcodes this request seed for every query.
        return 42

    @staticmethod
    def load_observation(path):
        with np.load(path, allow_pickle=False) as saved:
            proprio = saved["proprio"]
            images = saved["images"]
            instruction = str(saved["instruction"].item())
        if proprio.shape != (8,) or images.shape != (3, 256, 256, 3) or images.dtype != np.uint8:
            raise ValueError("Invalid Xiaomi RoboCasa replay observation")
        return proprio, [Image.fromarray(image) for image in images], instruction

    def infer(self, arrays):
        if arrays["seed"] != self.noise_seed(None):
            raise ValueError("Xiaomi request seed changed")
        inputs = self.to_device(arrays, self.model)
        reuse = self.engine.activate("reuse", self.cells) if self.cells else nullcontext()
        with reuse:
            result = self.model(**inputs, num_steps=STEPS).actions
            if self.cells and self.engine.step != STEPS - 1:
                raise ValueError("Xiaomi denoising schedule changed")
        return result.float().cpu()

    def decode_direct(self, **data):
        actions = self.infer(encode_request(data))
        return self.policy.processor.decode_action(actions, robot_type=data["task_id"])

    @torch.inference_mode()
    def predict(self, observation, job):
        proprio, images, instruction = observation
        return self.policy(proprio, images, instruction)[:ACTIONS]

    @torch.inference_mode()
    def rollout(self, job, condition, observation_path=None):
        if self.conn is None:
            env = dict(os.environ)
            sim_python = Path(env["TH_ROBO_PY"])
            env["PYTHONPATH"] = ":".join(str(self.xiaomi / path) for path in (
                "sim-overlay", "sim-source", "robosuite-src"
            ))
            sim_libs = env.get("TH_ROBO_LD_LIBRARY_PATH", env.get("LD_LIBRARY_PATH", ""))
            env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(sim_python.parent.parent / "lib"), sim_libs)))
            self.conn = self.core.pipe_worker(
                self.stack,
                [str(sim_python), str(Path(__file__).resolve()), "worker", str(self.xiaomi)],
                env,
            )
        outfile = None if observation_path is None else str(Path(observation_path).resolve())
        self.conn.send((job, outfile))
        while True:
            mode, data = self.core.recv(self.conn)
            if mode == "episode":
                return data
            if mode != "native5":
                raise ValueError(f"Unexpected Xiaomi simulation message: {mode}")
            output = self.infer(data).numpy()
            self.conn.send(((output.shape, output.tobytes()), 0.0))


def worker(folder, fd):
    sys.path.insert(0, str(folder))
    import run_sim as sim

    processor = AutoProcessor.from_pretrained(
        str(folder / "ckpt"), trust_remote_code=True, use_fast=False
    )
    with Connection(fd) as conn:
        for request in iter(conn.recv, None):
            job, outfile = request
            if sim.xr.TASK_MAX_STEPS[job["task"]] != job["cap"]:
                raise ValueError("Xiaomi task horizon differs from the benchmark plan")
            captured = {}
            first_hash = None

            class CapturePolicy(sim.xr.EvalClient):
                def __call__(self, state, images, instruction, *args, **kwargs):
                    nonlocal first_hash
                    if first_hash is None and outfile is not None:
                        captured.update(
                            proprio=np.array(state, copy=True),
                            images=np.stack([np.asarray(image) for image in images]),
                            instruction=np.asarray(instruction),
                        )
                    actions = super().__call__(state, images, instruction, *args, **kwargs)
                    if actions.shape != (10, 7) or not np.isfinite(actions).all():
                        raise ValueError("Invalid Xiaomi action chunk")
                    if first_hash is None:
                        first_hash = action_digest(actions)
                    return actions

            try:
                policy = CapturePolicy.__new__(CapturePolicy)
                policy.processor = processor
                policy.client = sim.LocalClient(processor, conn)
                policy.client.variant = "native5"
                row = sim.episode(job["task"], job["seed"], "native5", policy, folder)
                if first_hash is None:
                    raise ValueError("Xiaomi episode returned no policy query")
                if outfile is not None:
                    path = Path(outfile)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".npz.partial")
                    with temporary.open("wb") as output:
                        np.savez_compressed(
                            output, **captured, initial_observation_sha256=np.asarray(row["initial_rgb_state_sha256"])
                        )
                    temporary.replace(path)
                conn.send(("episode", {
                    "success": bool(row["success"]),
                    "steps_env": row["steps"],
                    "calls": row["calls"],
                    "initial_state": row["initial_state_sha256"],
                    "initial_observation": row["initial_rgb_state_sha256"],
                    "instruction": row["instruction"],
                    "first_action_sha256": first_hash,
                }))
            except Exception:
                conn.send({"error": traceback.format_exc()})
                raise


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "worker":
        raise SystemExit("usage: xr_adapter.py worker XIAOMI_PROJECT FD")
    worker(Path(sys.argv[2]), int(sys.argv[3]))
