#!/usr/bin/env python3
"""Reproducible real-checkpoint profiling. GPU admission happens before torch import."""
from __future__ import annotations
import argparse
from collections.abc import Mapping
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import importlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gpu_guard import require_clear, wait_until_clear


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    tmp.replace(path)


def output_arrays(output):
    import numpy as np
    import torch
    if isinstance(output, torch.Tensor):
        yield output.detach().float().cpu().numpy()
    elif isinstance(output, np.ndarray) and output.dtype.kind in "fiu":
        yield output
    elif isinstance(output, Mapping):
        for v in output.values():
            yield from output_arrays(v)
    elif isinstance(output, (list, tuple)):
        for v in output:
            yield from output_arrays(v)


def sanity(output):
    import numpy as np
    arrays = list(output_arrays(output))
    if not arrays or not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("No numeric actions or nonfinite action values")
    return [{"shape": list(x.shape), "min": float(x.min()), "max": float(x.max()),
             "mean": float(x.mean()), "std": float(x.std()), "finite": True} for x in arrays]


def measure(adapter, n, check_every=5):
    import torch
    wall, device = [], []
    for i in range(n):
        if i % check_every == 0:
            require_clear(allow_self=True)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        begin.record()
        output = adapter.run()
        end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - start) * 1000)
        device.append(begin.elapsed_time(end))
    return {"wall_ms": wall, "device_ms": device}, sanity(output)


def stats(samples):
    import numpy as np
    a = np.asarray(samples, dtype=float)
    rng = np.random.default_rng(1847)
    means = rng.choice(a, size=(5000, len(a)), replace=True).mean(axis=1)
    return {"n": len(a), "mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
            "std_ms": float(a.std(ddof=1)) if len(a)>1 else 0,
            "min_ms": float(a.min()), "max_ms": float(a.max()),
            "p90_ms": float(np.percentile(a,90)), "p95_ms": float(np.percentile(a,95)),
            "mean_bootstrap_ci95_ms": np.percentile(means,[2.5,97.5]).tolist(),
            "ci_note": "Within-run IID bootstrap; does not cover run-to-run/thermal variation."}


def parameter_inventory(model):
    from collections import defaultdict
    grouped = defaultdict(lambda: {"parameters": 0, "bytes": 0, "tensors": 0})
    items = []
    for name, p in model.named_parameters():
        dtype = str(p.dtype)
        grouped[dtype]["parameters"] += p.numel()
        grouped[dtype]["bytes"] += p.numel()*p.element_size()
        grouped[dtype]["tensors"] += 1
        items.append({"name": name, "shape": list(p.shape), "dtype": dtype,
                      "numel": p.numel(), "bytes": p.numel()*p.element_size()})
    return {"by_dtype": dict(grouped), "total_parameters": sum(v["parameters"] for v in grouped.values()),
            "total_bytes": sum(v["bytes"] for v in grouped.values()), "tensors": items}


def trace_pass(adapter, output_dir):
    import torch
    from torch.autograd import DeviceType
    import functools
    require_clear(allow_self=True)
    trace_path = output_dir / "torch_trace.json"
    start = time.perf_counter()
    originals=[]
    for obj,method,label in adapter.stage_targets():
        original=getattr(obj,method)
        existed=method in getattr(obj,"__dict__",{})
        def make_wrapper(original,label):
            @functools.wraps(original)
            def wrapped(*args,**kwargs):
                with torch.profiler.record_function("stage::"+label):
                    return original(*args,**kwargs)
            return wrapped
        setattr(obj,method,make_wrapper(original,label))
        originals.append((obj,method,original,existed))
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True, profile_memory=True, with_stack=False) as prof:
            with torch.profiler.record_function("VLA_policy_request"):
                adapter.run()
                torch.cuda.synchronize()
    finally:
        for obj,method,original,existed in reversed(originals):
            if existed: setattr(obj,method,original)
            else: delattr(obj,method)
    profiler_wall = (time.perf_counter()-start)*1000
    prof.export_chrome_trace(str(trace_path))
    operators = []
    for e in prof.key_averages(group_by_input_shape=True):
        # Raw CUDA events also appear in key_averages. Including them here would
        # count kernels twice (once attributed to CPU ops, once as device rows).
        if e.device_type != DeviceType.CPU:
            continue
        operators.append({"name": e.key, "input_shapes": e.input_shapes, "calls": e.count,
            "device_type":"CPU", "is_user_annotation":bool(e.is_user_annotation),
            "self_cuda_ms": float(getattr(e,"self_device_time_total",0))/1000,
            "total_cuda_ms": float(getattr(e,"device_time_total",0))/1000,
            "self_cpu_ms": e.self_cpu_time_total/1000, "total_cpu_ms": e.cpu_time_total/1000,
            "self_device_memory_bytes": int(getattr(e,"self_device_memory_usage",0))})
    operators.sort(key=lambda x: x["self_cuda_ms"], reverse=True)
    from collections import defaultdict
    kernels = defaultdict(lambda: {"calls":0,"total_ms":0.})
    data = json.loads(trace_path.read_text())
    intervals = []
    for e in data.get("traceEvents",[]):
        if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"} and e.get("ph")=="X":
            k = kernels[(e["cat"], e["name"])]
            k["calls"] += 1
            k["total_ms"] += e.get("dur",0)/1000
            intervals.append((e["ts"], e["ts"]+e.get("dur",0)))
    union, end = 0., float("-inf")
    for lo, hi in sorted(intervals):
        union += max(0.,hi-max(lo,end))
        end = max(end,hi)
    kernel_rows = [{"category":cat,"name":name,**v} for (cat,name),v in kernels.items()]
    kernel_rows.sort(key=lambda x:x["total_ms"],reverse=True)
    with trace_path.open("rb") as src, gzip.open(str(trace_path)+".gz","wb") as dest:
        import shutil
        shutil.copyfileobj(src,dest)
    trace_path.unlink()
    save(output_dir/"kernels.json",kernel_rows)
    save(output_dir/"operators.json",operators)
    return operators, {"trace_file": str(trace_path)+".gz", "profiler_wall_ms":profiler_wall,
        "kernel_and_transfer_sum_ms":sum(x["total_ms"] for x in kernel_rows),
        "kernel_and_transfer_union_ms":union/1000, "kernel_count":sum(x["calls"] for x in kernel_rows),
        "notes":["Separate intrusive CUPTI pass; kernel sums are not baseline end-to-end latency."]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model",choices=["pi05","groot_n17"])
    p.add_argument("--checkpoint")
    p.add_argument("--iterations",type=int,default=50)
    p.add_argument("--warmup",type=int,default=10)
    p.add_argument("--profile-iterations",type=int,default=3)
    p.add_argument("--sweep-iterations",type=int,default=20)
    p.add_argument("--wait",action="store_true")
    p.add_argument("--skip-trace",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    args = p.parse_args()
    lock = (ROOT/"environment/profile.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if args.wait:
        wait_until_clear()
    before = require_clear()
    # Nothing above this line imports torch, JAX, or creates a CUDA context.
    import numpy as np
    import torch
    from hierarchical_profiler import HierarchicalProfiler,aggregate_runs,flatten_tree,step_and_layer_summaries,denoise_heatmap
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261024)
    np.random.seed(20261024)
    module = importlib.import_module("pi05_adapter" if args.model=="pi05" else "groot_adapter")
    checkpoint = args.checkpoint or str(ROOT/"checkpoints"/("pi05_base" if args.model=="pi05" else "groot_n17"))
    output_dir = ROOT/"results"/args.model
    output_dir.mkdir(parents=True,exist_ok=True)
    target = ROOT/"results"/(args.model+ ("_smoke" if args.smoke else "") +".json")
    result = {"schema_version":1,"status":"running","model":{"id":args.model,
        "label":"π0.5" if args.model=="pi05" else "GR00T N1.7","checkpoint":checkpoint},
        "metadata":{"started_utc":datetime.now(timezone.utc).isoformat(),"hardware":before,
            "software":{"python":sys.version,"torch":torch.__version__,"cuda":torch.version.cuda,
                        "platform":platform.platform()},"threads":args.threads,"seed":20261024,
            "warmup":args.warmup,"iterations":args.iterations,
            "process_nice":os.getpriority(os.PRIO_PROCESS,0),
            "cpu_affinity":sorted(os.sched_getaffinity(0))},"limitations":[
        "Synthetic observations with pretrained weights: latency experiment, not task-success evaluation.",
        "Native model workloads differ; cross-model ratio is not controlled architecture speedup.",
        "CUDA event intervals include host launch gaps; they are not GPU busy kernel duration.",
        "Desktop compositor remains active; no clock or power mode was modified.",
        "This is PyTorch eager execution, not TensorRT or CUDA graph optimized deployment."]}
    save(target,result)
    telemetry = None
    try:
        print("Loading real checkpoint",args.model,flush=True)
        load_start=time.perf_counter()
        adapter=module.build_adapter(checkpoint=checkpoint,device="cuda")
        result["metadata"]["load_seconds"] = time.perf_counter()-load_start
        result["metadata"]["gpu_properties"] = str(torch.cuda.get_device_properties(0))
        native = {"num_cameras":2 if args.model=="pi05" else 1,"batch_size":1,
                  "steps":10 if args.model=="pi05" else 4,"seed":20261024}
        case = adapter.prepare_case(**native)
        result["metadata"].update(adapter.describe())
        result["metadata"]["numeric_runtime"]={
            "float32_matmul_precision":torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32":torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark":torch.backends.cudnn.benchmark,
            "deterministic_algorithms":torch.are_deterministic_algorithms_enabled()}
        result["model"]["revision"]=result["metadata"].get("checkpoint_revision",result["metadata"].get("checkpoint_manifest_sha256"))
        result["model"]["checkpoint"]=(result["metadata"].get("checkpoint_url") or
            result["metadata"].get("checkpoint",checkpoint))
        result["metadata"]["provenance"]=[
            {"label":"Official openpi source","url":"https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479"},
            {"label":"Official GR00T source","url":"https://github.com/NVIDIA/Isaac-GR00T/tree/944fe70c4fd54e3fcb80a7d7258a328f9c061176"},
            {"label":"GR00T exact checkpoint","url":"https://huggingface.co/nvidia/GR00T-N1.7-3B/tree/2fc962b973bccdd5d8ce4f67cc63b264d6886495"}]
        result["metadata"]["case"] = case
        result["metadata"].update({"batch_size":1,"denoise_steps":native["steps"]})
        inventory=parameter_inventory(adapter.model)
        save(output_dir/"parameters.json",inventory)
        result["metadata"]["parameter_summary"]={k:v for k,v in inventory.items() if k!="tensors"}
        try:
            log=(output_dir/"tegrastats.log").open("w")
            telemetry=subprocess.Popen(["tegrastats","--interval","1000"],stdout=log,stderr=subprocess.STDOUT)
        except FileNotFoundError:
            pass
        warmup_n=2 if args.smoke else args.warmup
        baseline_n=3 if args.smoke else args.iterations
        with torch.inference_mode():
            print("Warmup",warmup_n,flush=True)
            warmup,output_sanity=measure(adapter,warmup_n)
            result["warmup"] = warmup
            torch.cuda.reset_peak_memory_stats()
            baseline,output_sanity=measure(adapter,baseline_n)
            result["end_to_end"]=baseline
            result["statistics"]=stats(baseline["wall_ms"])
            result["output_sanity"]=output_sanity
            result["memory"]={"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                              "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                              "allocated_bytes":torch.cuda.memory_allocated()}
            save(target,result)
            print("Baseline",result["statistics"],flush=True)
            if not args.smoke:
                for full,key in [(False,"coarse"),(True,"detailed")]:
                    require_clear(allow_self=True)
                    torch.manual_seed(9900)
                    reference = list(output_arrays(adapter.run()))
                    torch.cuda.synchronize()
                    runs,walls=[],[]
                    with HierarchicalProfiler(adapter,modules=full) as hp:
                        for i in range(args.profile_iterations):
                            if i == 0:
                                torch.manual_seed(9900)
                            wall,raw,output=hp.measure()
                            sanity(output)
                            if i == 0:
                                actual = list(output_arrays(output))
                                if len(reference) != len(actual):
                                    raise ValueError("Instrumented output structure changed")
                                comparisons=[{"allclose":bool(np.allclose(a,b,atol=1e-5,rtol=1e-4)),
                                    "max_abs_error":float(np.abs(a-b).max()),"shape":list(a.shape)}
                                    for a,b in zip(reference,actual)]
                                result.setdefault("output_equivalence",{})[key]=comparisons
                                if not all(x["allclose"] for x in comparisons):
                                    raise ValueError("Instrumentation changed seeded outputs")
                            runs.append(raw);walls.append(wall)
                    tree=aggregate_runs(runs)
                    result["hierarchy" if full else "coarse_hierarchy"]=tree
                    result["profiling" if full else "coarse_profiling"]={"wall_ms":walls,
                        "mean_overhead_ratio":statistics.mean(walls)/statistics.mean(baseline["wall_ms"]),
                        "notes":["CUDA event stream spans include CPU launch gaps and instrumentation overhead."]}
                    flat=list(flatten_tree(tree))
                    with (output_dir/(key+"_hierarchy.csv")).open("w") as f:
                        fields=["path","kind","source","inclusive_ms","exclusive_ms","calls","cpu_inclusive_ms","cpu_exclusive_ms"]
                        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
                        writer.writeheader();writer.writerows(flat)
                    with gzip.open(output_dir/(key+"_events.json.gz"),"wt") as f:
                        json.dump(runs,f)
                    if full:
                        result["steps"],result["layers"]=step_and_layer_summaries(runs)
                        result["denoise_heatmap"]=denoise_heatmap(runs)
                    result.setdefault("accounting",{})[key]={"min_exclusive_ms":min(x["exclusive_ms"] for x in flat),
                        "root_ms":tree["inclusive_ms"],"sum_exclusive_ms":sum(x["exclusive_ms"] for x in flat),
                        "node_count":len(flat),"events_per_request":len(runs[0])}
                    account=result["accounting"][key]
                    if account["min_exclusive_ms"] < -0.05:
                        raise ValueError("Overlapping/invalid nested CUDA event intervals exceed 0.05 ms tolerance")
                    if abs(account["root_ms"]-account["sum_exclusive_ms"]) > 0.05:
                        raise ValueError("Exclusive timing sum does not close to root interval")
                    save(target,result)
                    print(key,"profile",result["accounting"][key],flush=True)
                if not args.skip_trace:
                    result["operators"],result["torch_profile"]=trace_pass(adapter,output_dir)
                    save(target,result)
                result["sweeps"]=[]
                # Fixed seeded permutation limits monotonic warmup/thermal confounding.
                order=[4,1,10,2,8]
                for steps in order:
                    case=adapter.prepare_case(**{**native,"steps":steps})
                    measure(adapter,3)
                    samples,_=measure(adapter,args.sweep_iterations)
                    result["sweeps"].append({"parameter":"denoise_steps","value":steps,
                        **samples,"case":case,"statistics":stats(samples["wall_ms"])})
                    save(target,result)
                    print("NFE",steps,statistics.mean(samples["wall_ms"]),flush=True)
                extra_cases=[("batch_size",b,{"batch_size":b}) for b in [1,2,4]]
                extra_cases += [("camera_count" if args.model=="groot_n17" else "active_camera_masks",c,
                                 {"num_cameras":c}) for c in [1,2,3]]
                if args.model=="groot_n17":
                    extra_cases += [("history_frames",h,{"history_frames":h}) for h in [1,2]]
                for parameter,value,override in extra_cases:
                    case=adapter.prepare_case(**{**native,**override})
                    measure(adapter,3)
                    samples,_=measure(adapter,min(args.sweep_iterations,15))
                    result["sweeps"].append({"parameter":parameter,"value":value,
                        **samples,"case":case,"statistics":stats(samples["wall_ms"])})
                    save(target,result)
                    print(parameter,value,statistics.mean(samples["wall_ms"]),flush=True)
                adapter.prepare_case(**native)
                measure(adapter,3)
                result["end_to_end_repeat"],_=measure(adapter,20)
                result["repeat_statistics"]=stats(result["end_to_end_repeat"]["wall_ms"])
        result["status"]="measured" if not args.smoke else "smoke_passed"
        result["metadata"]["finished_utc"]=datetime.now(timezone.utc).isoformat()
        result["hardware_after"]=require_clear(allow_self=True)
        save(target,result)
    except Exception as exc:
        result["status"]="failed"
        result["error"]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
        save(target,result)
        raise
    finally:
        if telemetry:
            telemetry.terminate()
            telemetry.wait(timeout=10)


if __name__=="__main__":
    main()
