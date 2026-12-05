"""Two synchronized full-policy timings on a saved seed-101 observation of each Kitchen task."""
from contextlib import ExitStack
import platform
import time
from unittest.mock import patch

import numpy as np
import torch

from measure import numbers
from measure_latency import assert_isolated
from run import EmbodimentTag, Gr00tPolicy, MODELDIR, OUT, ROOT, TASKS, ReuseController, config, core, nested

MODES = ("base10", "S6", "M_40", "native4", "S2", "N4_native_M_40")
METRICS = ("prefix", "expert", "policy_wall", "policy_stream")


@torch.inference_mode()
def main():
    assert_isolated()
    report_file = OUT / "latency_brief.json"
    files = sorted((ROOT / "observations/heldout").glob("*.npz"))
    if {f.stem for f in files} != set(TASKS) or len(files) != 24:
        raise ValueError("Expected all 24 distinct Kitchen-24 observation files")
    policy = Gr00tPolicy(EmbodimentTag.ROBOCASA_PANDA_OMRON, str(MODELDIR), device="cuda:0")
    head = policy.model.action_head
    controller = ReuseController(head)
    data = {}
    for path in files:
        with np.load(path, allow_pickle=False) as source:
            data[path.stem] = nested(source, policy), int(source["noise_seed"]), str(source["initial_state_digest"])
        if data[path.stem][1] != 100000 * 101 + 1000 * list(TASKS).index(path.stem):
            raise ValueError(f"{path.stem} does not have its saved seed-101 query identifier")
    output = {
        "device": torch.cuda.get_device_name(), "host": platform.node(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "batch_size": 1,
        "environment_seed": 101, "warmup_per_mode": 1, "calls_per_task": 2,
        "measured_per_mode": 48, "tasks": list(data),
        "definitions": {"prefix": "Eagle backbone.forward CUDA events",
                        "expert": "action_head.get_action CUDA events, including state/VL feature encoding and denoising",
                        "policy_wall": "wall time around policy.get_action, including CPU pre/post and final CUDA synchronize",
                        "policy_stream": "CUDA event elapsed from policy entry to exit, possibly including device idle time"},
        "conditions": {},
    }
    if report_file.exists():
        prior = core.read(report_file)
        for key in output:
            if key != "conditions" and prior[key] != output[key]:
                raise ValueError(f"Timing run metadata changed on resume: {key}")
        output = prior
    events = {name: torch.cuda.Event(enable_timing=True) for name in (
        "begin", "end", "prefix_start", "prefix_end", "expert_start", "expert_end")}
    original = head.get_action

    def time_head(*args, **kwargs):
        events["expert_start"].record()
        result = original(*args, **kwargs)
        events["expert_end"].record()
        return result

    def one(obs, seed, expected_reuse):
        controller.begin(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        events["begin"].record()
        policy.get_action(obs)
        events["end"].record()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - start) * 1000
        if controller.reused != expected_reuse:
            raise ValueError(f"Requested {expected_reuse} reused cells but observed {controller.reused}")
        return {"prefix": events["prefix_start"].elapsed_time(events["prefix_end"]),
                "expert": events["expert_start"].elapsed_time(events["expert_end"]),
                "policy_wall": wall, "policy_stream": events["begin"].elapsed_time(events["end"])}

    with ExitStack() as stack:
        backbone = policy.model.backbone
        for event, install in (("prefix_start", backbone.register_forward_pre_hook),
                               ("prefix_end", backbone.register_forward_hook)):
            def record(*unused, event=event):
                events[event].record()
            stack.callback(install(record).remove)
        stack.enter_context(patch.object(head, "get_action", time_head))
        for name in MODES:
            if name in output["conditions"]:
                continue
            assert_isolated()
            cfg = config(name)
            controller.configure(cfg["steps"], cfg["plan"])
            expected = len(cfg["plan"])
            first, first_seed, _ = next(iter(data.values()))
            one(first, first_seed, expected)
            records = []
            per_task = {}
            values = {metric: [] for metric in METRICS}
            for task, (obs, seed, digest) in data.items():
                assert_isolated()
                pair = {metric: [] for metric in METRICS}
                for repeat in range(2):
                    sample = one(obs, seed + repeat, expected)
                    records.append({"task": task, "repeat": repeat + 1, "noise_seed": seed + repeat,
                                    "policy_ms": sample["policy_wall"], "expert_ms": sample["expert"],
                                    "prefix_ms": sample["prefix"], "policy_stream_ms": sample["policy_stream"]})
                    for metric, value in sample.items():
                        if not np.isfinite(value) or value <= 0:
                            raise ValueError(f"Invalid {name}/{task}/{metric} timing {value}")
                        values[metric].append(value)
                        pair[metric].append(value)
                per_task[task] = {"observation": task + ".npz", "initial_state_sha256": digest,
                                  "noise_seeds": [seed, seed + 1], "samples_ms": pair}
            assert_isolated()
            output["conditions"][name] = {"steps": cfg["steps"], "reused_cells": expected, "samples": records,
                                          "per_task": per_task, "samples_ms": values,
                                          "ms": {metric: numbers(vals) for metric, vals in values.items()}}
            core.save(report_file, output)
            print(name, len(records), output["conditions"][name]["ms"], flush=True)


if __name__ == "__main__":
    main()
