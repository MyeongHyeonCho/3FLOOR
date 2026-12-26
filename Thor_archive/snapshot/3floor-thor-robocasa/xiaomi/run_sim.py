"""Run XR-1's official RoboCasa observation and action loop, recording each episode separately."""
import argparse
import hashlib
import json
import multiprocessing.connection as ipc
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'upstream/eval_robocasa'))
import main as xr


class LocalClient:
    def __init__(self, processor, endpoint):
        self.processor = processor
        self.endpoint = endpoint
        self.save_input = None

    def __call__(self, **data):
        arrays = {}
        for k, v in data.items():
            if isinstance(v, torch.Tensor):
                if v.dtype == torch.bfloat16:
                    v = v.float()
                v = v.numpy()
            arrays[k] = v
        if self.save_input is not None:
            torch.save(data, self.save_input)
        self.endpoint.send((self.variant, arrays))
        (shape, buffer), self.last_latency = self.endpoint.recv()
        actions = np.frombuffer(buffer, dtype=np.float32).copy().reshape(shape)
        return self.processor.decode_action(torch.from_numpy(actions), robot_type=data['task_id'])


def episode(task, seed, variant, policy, save, record_inputs=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = xr.create_env(task, seed=seed)
    try:
        env.reset()
        ctrl = env.robots[0].composite_controller
        arm = ctrl.part_controllers[ctrl.arms[0]]
        base = np.eye(4)
        base[:3, :3], base[:3, 3] = arm.origin_ori, arm.origin_pos
        instruction = env.get_ep_meta()['lang']
        initial_hash = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
        initial_obs_hash = None
        steps, calls, times = 0, 0, []
        success = False
        # Different seeds/tasks for the calibration frames and evaluation trajectories.
        selected = list(range(1, 6))
        while steps < xr.TASK_MAX_STEPS[task] and not success:
            rgb, proprio, _ = xr.render_obs(env, xr.camera_names, base)
            if calls == 0:
                initial_obs_hash = hashlib.sha256(rgb.tobytes() + proprio.tobytes()).hexdigest()
            images = xr.center_crop_pil(xr.rgbs_to_pil_images(rgb), 0.95)
            policy.client.save_input = None
            if record_inputs and calls in selected:
                case = save / 'calibration_inputs' / f'{task}_{seed}_{calls}.pt'
                case.parent.mkdir(parents=True, exist_ok=True)
                policy.client.save_input = case
            action = policy(proprio, images, instruction)
            calls += 1
            times.append(policy.client.last_latency)
            pad = np.zeros(env.action_spec[0].shape)
            if record_inputs and calls > selected[-1]:
                break
            for a in action[:10]:
                pad[:7] = a
                env.step(pad)
                steps += 1
                success = bool(env._check_success())
                if success or steps >= xr.TASK_MAX_STEPS[task]:
                    break
    finally:
        env.close()
    return dict(task=task, seed=seed, mode=variant, success=success, steps=steps, calls=calls,
                instruction=instruction, initial_state_sha256=initial_hash, initial_rgb_state_sha256=initial_obs_hash,
                inference_ms=times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--tasks', nargs='+', default=list(xr.TASK_MAX_STEPS), choices=list(xr.TASK_MAX_STEPS))
    p.add_argument('--calibration', action='store_true')
    args = p.parse_args()
    save = ROOT / 'runs'
    proc = AutoProcessor.from_pretrained(str(ROOT / 'ckpt'), trust_remote_code=True, use_fast=False)
    policy = xr.EvalClient.__new__(xr.EvalClient)
    policy.processor = proc
    policy.client = LocalClient(proc, ipc.Client(str(ROOT / 'run_socket/model'), family='AF_UNIX'))
    policy.client.variant = args.variant
    for seed in args.seeds:
        for task in args.tasks:
            out = save / ('calibration' if args.calibration else 'eval') / args.variant / f'{task}_{seed}.json'
            if out.exists():
                continue
            start = time.monotonic()
            result = episode(task, seed, args.variant, policy, save, args.calibration)
            result['wall_seconds'] = time.monotonic() - start
            out.parent.mkdir(parents=True, exist_ok=True)
            temp = out.with_suffix('.tmp')
            temp.write_text(json.dumps(result) + '\n')
            os.replace(temp, out)
            print(task, seed, result['success'], result['steps'], round(result['wall_seconds'], 2), flush=True)
    policy.client.endpoint.close()


if __name__ == '__main__':
    main()
