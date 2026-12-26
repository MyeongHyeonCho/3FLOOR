"""Render and step the two pinned benchmark environments before policy smoke."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np
from OpenGL import GL


def renderer():
    vendor = GL.glGetString(GL.GL_VENDOR)
    gpu = GL.glGetString(GL.GL_RENDERER)
    assert vendor and b"NVIDIA" in vendor and gpu, (vendor, gpu)
    return {"opengl_vendor": vendor.decode(), "opengl_renderer": gpu.decode()}


def frame_hashes(cameras):
    assert len(cameras) == 3
    for name, frame in cameras.items():
        assert frame.shape == (256, 256, 3), (name, frame.shape)
        assert frame.dtype == np.uint8 and np.ptp(frame) > 0, (name, frame.dtype)
    return {name: sha256(frame.tobytes()).hexdigest() for name, frame in cameras.items()}


def gr_smoke(project, task):
    sys.path.insert(0, str(project / "groot16-robocasa"))
    from sim_worker import LANG, filtered, reset

    env, raw, initial_state = reset(task, 0)
    try:
        initial = frame_hashes({key: image for key, image in raw.items() if key.startswith("video.res256")})
        assert all(np.isfinite(data).all() for key, data in raw.items() if key.startswith("state."))
        assert isinstance(raw[LANG], str) and raw[LANG].strip()
        action = {key: np.zeros(space.shape, dtype=np.float32)
                  for key, space in env.action_space.spaces.items()}
        stepped, _, term, trunc, info = env.step(action)
        stepped = filtered(stepped)
        cameras = {key: image for key, image in stepped.items() if key.startswith("video.res256")}
        native = env.unwrapped.env
        return dict(task=task, seed=0, instruction=raw[LANG], state_sha256=initial_state,
                    rgb_sha256=initial, rgb_step_sha256=frame_hashes(cameras),
                    layout_id=int(native.layout_id), style_id=int(native.style_id),
                    obj_registries=native.obj_registries, success=bool(info["success"]),
                    done=bool(term or trunc), action_keys=sorted(action), **renderer())
    finally:
        env.close()


def xiaomi_smoke(project, task):
    sys.path.insert(0, str(project / "xiaomi"))
    from run_sim import xr
    import torch

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    env = xr.create_env(task, seed=0)
    try:
        env.reset()
        controller = env.robots[0].composite_controller
        arm = controller.part_controllers[controller.arms[0]]
        base = np.eye(4)
        base[:3, :3], base[:3, 3] = arm.origin_ori, arm.origin_pos
        raw, proprio, _ = xr.render_obs(env, xr.camera_names, base)
        assert proprio.shape == (8,) and np.isfinite(proprio).all(), proprio.shape
        initial = frame_hashes(dict(zip(xr.camera_names, raw)))
        instruction = env.get_ep_meta()["lang"]
        assert isinstance(instruction, str) and instruction.strip()
        initial_state = sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
        action = np.zeros(env.action_spec[0].shape)
        env.step(action)
        raw_step, _, _ = xr.render_obs(env, xr.camera_names, base)
        return dict(task=task, seed=0, instruction=instruction, state_sha256=initial_state,
                    rgb_sha256=initial, rgb_step_sha256=frame_hashes(dict(zip(xr.camera_names, raw_step))),
                    layout_id=int(env.layout_id), style_id=int(env.style_id),
                    obj_registries=env.obj_registries, success=bool(env._check_success()),
                    action_shape=action.shape, **renderer())
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("pair", choices=("gr00t-robocasa", "xiaomi-robocasa"))
    parser.add_argument("--task", default="OpenDrawer")
    args = parser.parse_args()
    smoke = gr_smoke if args.pair == "gr00t-robocasa" else xiaomi_smoke
    print(json.dumps({"pair": args.pair, **smoke(args.project, args.task)}), flush=True)
