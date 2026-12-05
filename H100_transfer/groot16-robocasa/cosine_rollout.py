"""Profile one native GR00T RoboCasa rollout on the standard simulator."""
import json
from multiprocessing import Pipe
from pathlib import Path
import subprocess
import sys
from threading import Lock
from unittest.mock import patch

import torch

import run

sys.path.insert(0, str(run.ROOT.parent))
from cosine_pilot import BranchCosineRecorder


def main():
    task, seed = "PnPCounterToCab", 0
    out = run.ROOT.parent / "cosine-pilot/groot-kitchen"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision("highest")
    policy = run.Gr00tPolicy(run.EmbodimentTag.ROBOCASA_PANDA_OMRON, str(run.MODELDIR), device="cuda:0")
    controller = run.ReuseController(policy.model.action_head)
    steps = int(controller.head.num_inference_timesteps)
    if steps != 4:
        raise ValueError(f"Expected native four-step schedule, got {steps}")
    cfg = run.config("native4")
    controller.configure(steps, cfg["plan"])

    pipe, child = Pipe()
    process = subprocess.Popen(
        ["bash", "-c", 'source "$1"; rc_sim "$2" --fd "$3"', "sim",
         str(run.ROOT / "sim_env.sh"), str(run.ROOT / "sim_worker.py"), str(child.fileno())],
        pass_fds=[child.fileno()],
    )
    child.close()
    try:
        with BranchCosineRecorder(run.core.cells(controller), steps, out / "samples.csv") as recorder:
            measure = recorder.wrap(policy.get_action)
            with patch.object(policy, "get_action", measure):
                result = run.run_episode(pipe, policy, controller, "native4", cfg, task, seed, Lock())
        if recorder.calls != result["calls"]:
            raise ValueError("Incomplete policy call coverage")
        result.pop("query_wall_ms")
        result.update(
            model="GR00T N1.6", benchmark="RoboCasa Kitchen 24",
            checkpoint="nvidia/GR00T-N1.6-3B@d0814e7ecb19202e7c8468b46098b0b7ef3a6d61",
            layers=len(controller.blocks), source="closed-loop dense native rollout",
            step_pairs="all earlier steps, zero-based",
        )
        temp = out / "metadata.tmp"
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(out / "metadata.json")
        print(result, flush=True)
    finally:
        run.close_sim(pipe, process)


if __name__ == "__main__":
    main()
