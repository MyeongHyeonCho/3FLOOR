"""GR00T policy acquisition and LIBERO observation/action adapters."""
from pathlib import Path
import math
import numpy as np
from reuse import ReuseController

ROOT = Path(__file__).resolve().parent
MODELS = {suite: ROOT / "checkpoints/libero" for suite in ("libero_10", "libero_spatial")}
AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def make_policy(suite):
    import torch
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    from gr00t.data.embodiment_tags import EmbodimentTag
    policy = Gr00tPolicy(EmbodimentTag.LIBERO_PANDA, str(MODELS[suite]), device="cuda:0")
    return policy, ReuseController(policy.model.action_head)


def obs_for_policy(data, policy):
    quat = np.asarray(data["quat"], dtype=np.float64).copy()
    scalar = np.clip(quat[3], -1, 1)
    den = math.sqrt(1 - scalar * scalar)
    rot = np.zeros(3) if math.isclose(den, 0) else quat[:3] * (2 * math.acos(scalar) / den)
    state = dict(zip(AXES, np.concatenate((data["pos"], rot)), strict=True))
    state["gripper"] = data["gripper"]
    return {
        "video": {key: np.ascontiguousarray(data[source][::-1, ::-1])[None, None]
                  for key, source in [("image", "image"), ("wrist_image", "wrist")]},
        "state": {k: np.asarray(v, dtype=np.float32).reshape(1, 1, -1) for k, v in state.items()},
        "language": {policy.language_key: [[str(data["prompt"])]]},
    }


def actions_to_env(pred):
    # Official GR00T LIBERO adapter maps RLDS gripper (closed=0) into simulator sign.
    actions = np.concatenate([pred[k][0] for k in (*AXES, "gripper")], axis=-1)
    actions[:, -1] = -np.sign(2 * actions[:, -1] - 1)
    if actions.ndim != 2 or actions.shape[0] < 10 or actions.shape[1] != 7 or not np.all(np.isfinite(actions)):
        raise ValueError(f"Invalid LIBERO action chunk: {actions.shape}")
    return actions[:10]
