"""Capture the first LIBERO-Long observation before any action is executed."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np


SOURCE = Path(os.environ["TH_OUT"])
sys.path.insert(0, str(SOURCE))
import runner

TASKS = (0, 1, 2, 8, 9)
PAIR_NAMES = ("pi-libero", "gr00t-libero")
STATE_KEYS = ("pos", "quat", "gripper")
CAMERAS = ("image", "wrist")


def obs_hash(raw):
    return sha256(b"".join(np.ascontiguousarray(raw[key]).tobytes()
                           for key in (*STATE_KEYS, *CAMERAS))).hexdigest()


def capture(out):
    raw_dir = out / "latency_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{runner.G}/cache/sim-overlay:{runner.G}")
    manifest = []
    with ExitStack() as stack:
        connection = runner.pipe_worker(
            stack, [env["SIM_PYTHON"], str(runner.G / "simulation.py")], env
        )
        for task in TASKS:
            key = f"libero_10_t{task:02d}_i00"
            seed = 5000 + 100*task
            noise_seed = seed * 1000
            connection.send(("libero_10", task, 0, seed, False))
            raw, step, horizon, done, success, _ = runner.recv(connection)
            if step or done or success or horizon != 520:
                raise ValueError(f"Expected only the initial observation for {key}")
            if any(raw[k].shape != (256, 256, 3) or raw[k].dtype != np.uint8 for k in CAMERAS):
                raise ValueError(f"Invalid LIBERO RGB for {key}")
            if any(not np.isfinite(raw[k]).all() for k in STATE_KEYS):
                raise ValueError(f"Invalid LIBERO robot state for {key}")
            prompt = str(raw["prompt"])
            if not prompt.strip():
                raise ValueError(f"Missing task instruction for {key}")
            digest = obs_hash(raw)
            reference_actions = {}
            for pair in PAIR_NAMES:
                dense = SOURCE / pair / "eval" / "dense" / f"{key}.json"
                if dense.is_file():
                    row = runner.read(dense)
                    if digest != row["initial_observation"] or prompt != row["instruction"]:
                        raise ValueError(f"Reset differs from prior capture: {pair}/{key}")
                    record = runner.read(SOURCE / pair / "latency/dense.json")
                    sample = next(x for x in record["samples"] if x["episode_id"] == key)
                    if sample["noise_seed"] != noise_seed or sample["initial_observation_sha256"] != digest:
                        raise ValueError(f"Prior Dense replay mismatch for {pair}/{key}")
                    reference_actions[pair] = sample["action_sha256"]
            path = raw_dir / f"{key}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as stored:
                    if (obs_hash(stored) != digest or stored["prompt"].item() != prompt
                            or int(stored["noise_seed"].item()) != noise_seed):
                        raise ValueError(f"Existing snapshot changed: {path}")
            else:
                temp = path.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, **{k: raw[k] for k in (*STATE_KEYS, *CAMERAS)},
                                        prompt=prompt, noise_seed=np.int64(noise_seed))
                temp.replace(path)
            manifest.append(dict(id=key, suite="libero_10", task=task, init=0, seed=seed,
                                 noise_seed=noise_seed, prompt=prompt, snapshot=path.name,
                                 snapshot_sha256=runner.digest(path),
                                 initial_observation_sha256=digest,
                                 original_dense_action_sha256=reference_actions))
            print(f"{key}: captured reset observation, {len(reference_actions)} prior model hashes checked",
                  flush=True)
    runner.save(out / "input-manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    capture(parser.parse_args().out)
