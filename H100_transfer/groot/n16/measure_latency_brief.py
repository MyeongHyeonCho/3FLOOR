"""Time exactly two full native policy calls per actual 3FLOOR LIBERO task and mode."""
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from execution import ROOT, make_policy, obs_for_policy
from measure_latency import assert_isolated, distribution
from run_libero import TASKS, config

MODES = ("base10", "M_40", "S6", "S4", "U_r4", "M_60")
FIELDS = ("full_policy_wall_ms", "action_head_gpu_ms", "vlm_gpu_ms", "total_gpu_ms")


def main():
    assert_isolated()
    policy, ctrl = make_policy("libero_spatial")
    head = policy.model.action_head
    events = None

    def backbone_start(module, args):
        events[0].record()

    def backbone_end(module, args, result):
        events[1].record()

    original = head.get_action

    def timed_head(*args, **kwargs):
        events[2].record()
        out = original(*args, **kwargs)
        events[3].record()
        return out

    policy.model.backbone.register_forward_pre_hook(backbone_start)
    policy.model.backbone.register_forward_hook(backbone_end)
    head.get_action = timed_head
    examples = []
    for suite, tasks in TASKS.items():
        for task in tasks:
            for init in (0,1):
                sample = f"{suite}_t{task}_i{init}/c000.npz"
                with np.load(ROOT/"observations"/sample, allow_pickle=False) as d:
                    obs = obs_for_policy(d, policy)
                    desc, seed = str(d["prompt"]), int(d["noise_seed"])
                examples.append((dict(suite=suite,task=f"{suite}:{task}",task_id=task,init=init,task_name=desc,call=0,
                                      observation=sample,noise_seed=seed),obs))
    report = dict(hardware=torch.cuda.get_device_name(0),host=platform.node(),torch=str(torch.__version__),
                  model="GR00T-N1.6-LIBERO", model_revision="d690a226ad06e81736786f56cf879d2ed1dd3f0f",
                  tasks=13, samples_per_task=2, conditions={},warmup_calls_per_condition=1,
                  method="B=1 eager, synchronized full Gr00tPolicy.get_action wall and CUDA stream events surrounding backbone and action head, fixed noise, real baseline init 0/1 observations",
                  gpu_process_policy="exclusive flock, nvidia-smi compute/graphics checks before model load and before/after each task; Xorg and gnome-shell allowed")
    if len(examples) != 26 or len({(r["suite"],r["task"],r["init"]) for r,_ in examples}) != 26:
        raise RuntimeError("Need two distinct observations for every task")
    out = ROOT / "results/latency_brief.json"
    with torch.inference_mode():
        for name in MODES:
            steps, plan = config(name)
            ctrl.configure(steps,plan)
            rows = []
            for i,(source,obs) in enumerate([examples[0], *examples]):
                if i == 0 or source["init"] == 0:
                    assert_isolated()
                ctrl.begin(source["noise_seed"])
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                torch.cuda.synchronize()
                start = time.perf_counter()
                action, _ = policy.get_action(obs)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter()-start)*1000
                if ctrl.reused != len(plan) or not all(np.isfinite(a).all() for a in action.values()):
                    raise RuntimeError("Unexpected policy output or number of reused cells")
                if i:
                    rows.append(dict(source,policy_ms=elapsed,expert_ms=events[2].elapsed_time(events[3]),full_policy_wall_ms=elapsed,vlm_gpu_ms=events[0].elapsed_time(events[1]),
                                     action_head_gpu_ms=events[2].elapsed_time(events[3]),
                                     total_gpu_ms=events[0].elapsed_time(events[3]),reused_cells=ctrl.reused))
                if source["init"] == 1:
                    assert_isolated()
            record = dict(steps=steps, samples=rows, n_samples=len(rows), tasks=len({(r["suite"],r["task"]) for r in rows}),
                          metrics={field:distribution([r[field] for r in rows]) for field in FIELDS},
                          )
            for field in FIELDS:
                if len(rows)!=26 or any(not np.isfinite(r[field]) or r[field]<=0 for r in rows):
                    raise RuntimeError("Missing or invalid timing sample")
            report["conditions"][name] = record
            report["complete"] = len(report["conditions"]) == len(MODES)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False,allow_nan=False))
            tmp.replace(out)
            print(name,record["n_samples"],{k:round(v["median"],3) for k,v in record["metrics"].items()},flush=True)


if __name__ == "__main__":
    main()
