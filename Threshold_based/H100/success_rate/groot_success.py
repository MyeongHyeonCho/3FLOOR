"""Run the original PandaOmron rollout contract for the success-only phase."""

from hashlib import sha256

import numpy as np


def run_episode(rc, pipe, policy, ctrl, name, cfg, task, seed):
    pipe.send({"reset": [task, seed]})
    noise_base = 100000 * seed + 1000 * list(rc.TASKS).index(task)
    expected_reuse = len(cfg["plan"])
    calls = 0
    initial_rgb = None
    instruction = None
    while True:
        message = pipe.recv()
        if isinstance(message, dict):
            raise RuntimeError(message["error"])
        encoded_obs, step, success, done, state_digest = message
        if done:
            break
        obs = {
            key: value if isinstance(value, str)
            else np.frombuffer(value[2], dtype=value[0]).reshape(value[1]).copy()
            for key, value in encoded_obs.items()
        }
        if calls == 0:
            rgb = b"".join(obs[key].tobytes() for key in sorted(obs) if key.startswith("video."))
            initial_rgb = sha256(rgb).hexdigest()
            instruction = obs["annotation.human.action.task_description"]
        ctrl.begin(noise_base + calls)
        actions, _ = policy.get_action(rc.nested(obs, policy))
        if ctrl.reused != expected_reuse:
            raise ValueError(f"Mismatch in observed reuse count for {name}")
        if any(not np.isfinite(value).all() or value.shape[1] < 8 for value in actions.values()):
            raise ValueError("Invalid policy actions")
        chunk = [
            {f"action.{key}": value[0, index].tolist() for key, value in actions.items()}
            for index in range(8)
        ]
        calls += 1
        pipe.send({"chunk": chunk})
    return {
        "success": bool(success),
        "env_steps": step,
        "calls": calls,
        "initial_state_sha256": state_digest,
        "initial_rgb_sha256": initial_rgb,
        "instruction": instruction,
    }
