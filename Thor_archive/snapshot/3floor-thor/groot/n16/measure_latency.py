"""Isolated eager RTX 5090 GR00T latency using three fixed real LIBERO observations."""
import argparse
import json
import os
import platform
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/latency"
CONFIGS = ["base10", "M_40", "S6", "S4", "U_r4", "M_60"]
SAMPLES = ["libero_spatial_t0_i0/c000.npz", "libero_spatial_t5_i1/c003.npz", "libero_10_t8_i0/c008.npz"]
DESKTOP = {"/usr/lib/xorg/Xorg", "/usr/bin/gnome-shell"}


def other_gpu_work():
    data = subprocess.check_output(["nvidia-smi", "-i", "0", "-q", "-x"], timeout=10)
    gpu = ET.fromstring(data).find("gpu")
    other = []
    for process in gpu.findall("processes/process_info"):
        name = process.findtext("process_name")
        pid = int(process.findtext("pid"))
        kind = process.findtext("type")
        if pid == os.getpid() or (kind == "G" and name in DESKTOP):
            continue
        other.append([pid, kind, name])
    return other


def assert_isolated():
    other = other_gpu_work()
    if other:
        print("GPU occupied", other, flush=True)
        raise SystemExit(75)


def distribution(values):
    import numpy as np
    return {k: float(v) for k, v in {"median": np.median(values), "p90": np.percentile(values,90),
                                      "mean": np.mean(values)}.items()}


def save(name, record):
    p = OUT / (name + ".json")
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=1, allow_nan=False))
    temp.replace(p)


def measure():
    import numpy as np
    import torch
    from execution import make_policy, obs_for_policy
    from gr00t.policy.gr00t_policy import MessageType, _rec_to_dtype
    from run_libero import config

    assert_isolated()
    OUT.mkdir(parents=True, exist_ok=True)
    policy, ctrl = make_policy("libero_spatial")
    model = policy.model
    samples = []
    for name in SAMPLES:
        with np.load(ROOT / "observations" / name) as data:
            raw = obs_for_policy(data, policy)
            seed = int(data["noise_seed"])
        single, = policy._unbatch_observation(raw)
        step = policy._to_vla_step_data(single)
        sample = policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
        inputs = _rec_to_dtype(policy.collate_fn([sample]), dtype=torch.bfloat16)
        backbone_in, action_in = model.prepare_input(**inputs)
        shape = (1, ctrl.head.config.action_horizon, ctrl.head.action_dim)
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(device="cuda",dtype=torch.bfloat16)
        samples.append((raw, seed, backbone_in, action_in, noise))
    reference = None
    warmup, iters = 5, 50
    with torch.inference_mode():
        for name in CONFIGS:
            assert_isolated()
            steps, plan = config(name)
            ctrl.configure(steps,plan)
            metrics = {n: [] for n in ("vlm_gpu_ms","action_head_gpu_ms","total_gpu_ms","full_policy_wall_ms")}
            for i in range(warmup + iters):
                if i % 5 == 0:
                    assert_isolated()
                _, seed, bb, act, noise = samples[i % len(samples)]
                ctrl.begin(seed)
                ctrl.head.paired_noise_tensor = noise
                events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                events[0].record()
                prefix = model.backbone(bb)
                events[1].record()
                prediction = model.action_head.get_action(prefix, act)["action_pred"]
                events[2].record()
                torch.cuda.synchronize()
                if ctrl.reused != len(plan):
                    raise RuntimeError("Reuse map not applied in network timing")
                if i == 0:
                    ctrl.begin(seed)
                    check = model.action_head.get_action(model.backbone(bb), act)["action_pred"]
                    if not torch.equal(check, prediction):
                        raise RuntimeError("Precreated fixed noise and seeded rollout paths differ")
                if i >= warmup:
                    for key,a,b in (("vlm_gpu_ms",0,1),("action_head_gpu_ms",1,2),("total_gpu_ms",0,2)):
                        metrics[key].append(events[a].elapsed_time(events[b]))
            for i in range(warmup + iters):
                if i % 5 == 0:
                    assert_isolated()
                raw, seed, *_ = samples[i % len(samples)]
                ctrl.begin(seed)
                torch.cuda.synchronize()
                t = time.perf_counter()
                policy.get_action(raw)
                torch.cuda.synchronize()
                ms = (time.perf_counter()-t)*1000
                if i >= warmup:
                    metrics["full_policy_wall_ms"].append(ms)
            assert_isolated()
            summaries = {key: distribution(values) for key,values in metrics.items()}
            if name == "base10":
                reference = summaries
            speedup = {k: reference[k]["median"]/v["median"] for k,v in summaries.items()}
            save(name,dict(config=name,steps=steps,actual_reused_cells_per_call=len(plan),device=torch.cuda.get_device_name(0),
                           host=platform.node(),torch=str(torch.__version__),inputs=SAMPLES,warmup=warmup,iterations=iters,
                           method="eager,batch=1,prepacked GPU network and separately timed full policy",
                           isolation="nvidia-smi compute+graphics before and every 5 calls; idle desktop permitted",
                           summaries=summaries,speedup_relative_to_base10_median=speedup,raw=metrics))
            print(name, summaries, flush=True)
    save("complete", {"configs":CONFIGS, "samples":SAMPLES, "iterations":iters})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-idle",action="store_true")
    if parser.parse_args().check_idle:
        assert_isolated()
    else:
        measure()
