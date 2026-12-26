"""Closed-loop evaluation and fixed-input timing for the two RoboCasa policies."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np

from gpu_isolation import assert_isolated

PAIRS = ("gr00t-robocasa", "xiaomi-robocasa")
WARMUPS = 3
SEED = 0
ADDITIONAL_THRESHOLDS = {
    "gr00t-robocasa": ("0.92", "0.90", "0.88", "0.86", "0.82", "0.78"),
    "xiaomi-robocasa": ("0.86", "0.84", "0.82", "0.80", "0.76", "0.72"),
}
ADDITIONAL_SCHEDULE = [
    {"pair": pair, "condition": f"th{threshold}"}
    for group in zip(*(ADDITIONAL_THRESHOLDS[pair] for pair in PAIRS), strict=True)
    for pair, threshold in zip(PAIRS, group, strict=True)
]
REFERENCE_MAP_COUNTS = {
    "gr00t-robocasa": (38, 77, 99, 111, 126, 129, 137, 152, 162),
    "xiaomi-robocasa": (33, 46, 63, 86, 105, 135, 144, 151, 162, 173, 185),
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def action_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_text())


def planned(core):
    return {
        pair: {
            "thresholds": list(core.SPECS[pair][2]),
            "eval": [job for job in core.jobs(pair, False) if job["seed"] == SEED],
        }
        for pair in PAIRS
    }


def conditions(spec):
    return ("dense", *(f"th{value}" for value in spec["thresholds"]))


def keep_json(core, path, value):
    if path.exists():
        require(read(path) == value, f"Frozen run data changed at {path}")
    else:
        core.save(path, value)


def prepare(core, out, reference, additional_reference):
    manifest = planned(core)
    index = {}
    base_verification = read(reference / "map-verification.json")
    base_plan = read(reference / "plan.json")
    additional_verification = read(additional_reference / "map-verification.json")
    additional_plan = read(additional_reference / "plan.json")
    schedule = read(additional_reference / "additional-schedule.json")
    require(schedule == ADDITIONAL_SCHEDULE, "The additional condition order differs from the runbook")
    for pair, spec in manifest.items():
        extra = ADDITIONAL_THRESHOLDS[pair]
        require(len(spec["eval"]) == 24, f"Expected 24 evaluation keys for {pair}")
        require(spec["thresholds"] == base_plan[pair]["thresholds"] + list(extra)
                and spec["thresholds"] == additional_plan[pair]["thresholds"], f"Thresholds differ for {pair}")
        require(all(spec["eval"] == [j for j in p[pair]["eval"] if j["seed"] == SEED]
                    for p in (base_plan, additional_plan)), f"Task order or horizon differs for {pair}")
        base_entries = base_verification[pair]["maps"]
        new_entries = additional_verification[pair]["maps"]
        require([row["condition"] for row in new_entries] == [f"th{threshold}" for threshold in extra],
                f"Additional map names differ for {pair}")
        entries = base_entries + new_entries
        require(tuple(row["reuse_cells"] for row in entries) == REFERENCE_MAP_COUNTS[pair],
                f"Wrong H100 map set for {pair}")
        for mode, row in zip(conditions(spec)[1:], entries, strict=True):
            rel = Path(pair) / "maps" / f"{mode}.json"
            origin = (additional_reference if mode[2:] in extra else reference) / rel
            require(row["condition"] == mode and sha(origin) == row["sha256"],
                    f"H100 map hash mismatch at {origin}")
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                temporary = target.with_suffix(".tmp")
                shutil.copyfile(origin, temporary)
                temporary.replace(target)
            require(sha(target) == row["sha256"], f"Staged map hash mismatch at {rel}")
            plan, checksum = core.static_map(pair, out / pair, mode)
            require(read(target)["threshold"] == mode[2:] and checksum == row["sha256"]
                    and len(plan) == row["reuse_cells"], f"Wrong staged map at {target}")
            index[str(rel)] = row
    require(len(index) == 20 and sum(len(conditions(s)) * len(s["eval"]) for s in manifest.values()) == 528,
            "Unexpected experiment size")
    keep_json(core, out / "plan.json", manifest)
    keep_json(core, out / "map-index.json", index)
    keep_json(core, out / "additional-schedule.json", schedule)
    print("528 rollouts, 48 saved observations, 528 E2E samples, 528 action samples")


def verified_plan(core, out):
    manifest = read(out / "plan.json")
    require(manifest == planned(core), "The frozen plan differs from the bootstrap task manifest")
    return manifest


def load_map(core, out, pair, mode):
    plan, checksum = core.static_map(pair, out / pair, mode)
    if mode != "dense":
        relative = Path(pair) / "maps" / f"{mode}.json"
        data = read(out / relative)
        source = read(out / "map-index.json")[str(relative)]
        require(data["threshold"] == mode[2:] and checksum == source["sha256"]
                and len(plan) == source["reuse_cells"], f"Wrong map at {relative}")
    return plan, checksum


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def device_info(torch, pair):
    import transformers
    import flash_attn

    p = torch.cuda.get_device_properties(0)
    if platform.machine() != "aarch64":
        raise RuntimeError("Use the Thor ARM64 host or an ARM64 container with access to its GPU")
    return dict(
        pair=pair, hostname=platform.node(), arch=platform.machine(), gpu=p.name,
        gpu_uuid=str(getattr(p, "uuid", "") or ""), capability=list(torch.cuda.get_device_capability(0)),
        memory_bytes=p.total_memory, torch_version=torch.__version__, cuda_version=torch.version.cuda,
        transformers_version=transformers.__version__, flash_attn_version=flash_attn.__version__,
    )


def validate_episode(row, job, mode, checksum, steps, device):
    require((row["job"], row["condition"], row["map_sha256"], row["steps"], row["device"])
            == (job, mode, checksum, steps, device), f"Episode identity differs: {mode}/{job['id']}")
    require(type(row["success"]) is bool and 0 < row["steps_env"] <= job["cap"] and row["calls"] > 0,
            f"Invalid completion: {mode}/{job['id']}")
    require(all(row.get(key) for key in ("initial_state", "initial_observation", "instruction", "first_action_sha256")),
            f"Missing pairing metadata: {mode}/{job['id']}")


def rollout(core, adapter, out, pair, mode, jobs, device):
    plan, checksum = load_map(core, out, pair, mode)
    adapter.configure(plan)
    base = out / pair
    for job in jobs:
        key = job["id"]
        target = base / "eval" / mode / f"{key}.json"
        snapshot = base / "latency_inputs" / f"{key}.npz" if mode == "dense" else None
        if target.exists():
            saved = read(target)
            validate_episode(saved, job, mode, checksum, core.SPECS[pair][0], device)
            if snapshot is not None:
                require(snapshot.is_file() and sha(snapshot) == saved["snapshot_sha256"],
                        f"Dense snapshot hash differs: {key}")
            continue

        temporary = None
        if snapshot is not None:
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            temporary = snapshot.with_name(f"{snapshot.stem}.partial.npz")
        row = adapter.rollout(job, mode, temporary)
        row.update(job=job, condition=mode, map_sha256=checksum,
                   steps=core.SPECS[pair][0], device=device, noise_seed=adapter.noise_seed(job))
        if snapshot is not None:
            temporary.replace(snapshot)
            row["snapshot_sha256"] = sha(snapshot)
        validate_episode(row, job, mode, checksum, core.SPECS[pair][0], device)
        core.save(target, row)
        print(pair, mode, key, row["success"], row["steps_env"], row["calls"], flush=True)


class StepEvents:
    def __init__(self, torch, module, steps, stack):
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in range(steps)]
        stack.callback(module.register_forward_pre_hook(self.before).remove)
        stack.callback(module.register_forward_hook(self.after).remove)
        self.index = 0

    def before(self, *_):
        require(self.index < len(self.events), "Too many action Transformer calls")
        self.events[self.index][0].record()

    def after(self, *_):
        self.events[self.index][1].record()
        self.index += 1

    def values(self):
        require(self.index == len(self.events), "Action Transformer step count differs")
        return [start.elapsed_time(stop) for start, stop in self.events]


def snapshots(core, out, pair, jobs, device):
    base = out / pair
    result = {}
    for job in jobs:
        key = job["id"]
        dense = read(base / "eval" / "dense" / f"{key}.json")
        validate_episode(dense, job, "dense", None, core.SPECS[pair][0], device)
        path = base / "latency_inputs" / f"{key}.npz"
        require(sha(path) == dense["snapshot_sha256"], f"Dense snapshot differs: {pair}/{key}")
        result[key] = dict(snapshot_sha256=dense["snapshot_sha256"], initial_observation=dense["initial_observation"],
                           initial_state=dense["initial_state"], instruction=dense["instruction"])
    keep_json(core, base / "latency_inputs" / "manifest.json", result)
    return result


def replay(core, torch, adapter, out, pair, mode, jobs, device, metric):
    base = out / pair
    plan, checksum = load_map(core, out, pair, mode)
    count = core.SPECS[pair][0]
    inputs = snapshots(core, out, pair, jobs, device)
    header = dict(pair=pair, condition=mode, map_sha256=checksum, reused_cells=len(plan), steps=count,
                  device=device, batch_size=1, warmups=WARMUPS, input_manifest_sha256=json_sha(inputs))
    destination = base / ("latency" if metric == "e2e" else "component") / f"{mode}.json"
    if destination.exists():
        previous = read(destination)
        require(all(previous.get(k) == v for k, v in header.items())
                and [row["episode_id"] for row in previous["samples"]] == [job["id"] for job in jobs],
                f"Timing resume mismatch: {destination}")
        return

    adapter.configure(plan)
    obs = [adapter.load_observation(base / "latency_inputs" / f"{job['id']}.npz") for job in jobs]
    for _ in range(WARMUPS):
        adapter.predict(obs[0], jobs[0])
    torch.cuda.synchronize()

    samples = []
    with ExitStack() as stack:
        events = StepEvents(torch, adapter.action_module, count, stack) if metric == "component" else None
        for job, observation in zip(jobs, obs, strict=True):
            assert_isolated()
            torch.cuda.synchronize()
            if events is None:
                start = time.perf_counter_ns()
                action = adapter.predict(observation, job)
                torch.cuda.synchronize()
                value = dict(policy_ms=(time.perf_counter_ns() - start) / 1_000_000)
            else:
                events.index = 0
                action = adapter.predict(observation, job)
                torch.cuda.synchronize()
                by_step = events.values()
                value = dict(component_ms=sum(by_step), step_ms=by_step)
            key = job["id"]
            samples.append(dict(episode_id=key, **inputs[key], noise_seed=adapter.noise_seed(job),
                                action_sha256=action_sha(action), **value))
    assert_isolated()
    core.save(destination, dict(**header, samples=samples))
    print(pair, mode, metric, len(samples), flush=True)


def tables(out, name, rows):
    target = out / name
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def positive(value):
    return math.isfinite(value) and value > 0


def report(core, out, manifest):
    summary, tasks, steps_rows = [], [], []
    counts = [0, 0, 0]
    for pair, spec in manifest.items():
        base = out / pair
        modes = conditions(spec)
        jobs = spec["eval"]
        keys = [job["id"] for job in jobs]
        steps = core.SPECS[pair][0]
        device = read(base / "eval" / "dense" / f"{keys[0]}.json")["device"]
        inputs = snapshots(core, out, pair, jobs, device)
        for folder, suffix in (("latency", ".json"), ("component", ".json")):
            require({p.stem for p in (base / folder).glob(f"*{suffix}")} == set(modes),
                    f"Wrong {folder} conditions for {pair}")
        require({p.name for p in (base / "eval").iterdir() if p.is_dir()} == set(modes),
                f"Wrong rollout conditions for {pair}")

        for mode in modes:
            plan, checksum = load_map(core, out, pair, mode)
            directory = base / "eval" / mode
            require({path.stem for path in directory.glob("*.json")} == set(keys),
                    f"Wrong rollout keys for {pair}/{mode}")
            e2e = read(base / "latency" / f"{mode}.json")
            component = read(base / "component" / f"{mode}.json")
            for timing in (e2e, component):
                require((timing["pair"], timing["condition"], timing["map_sha256"], timing["steps"], timing["device"])
                        == (pair, mode, checksum, steps, device), f"Timing provenance mismatch for {pair}/{mode}")
                require((timing["batch_size"], timing["warmups"], timing["input_manifest_sha256"], timing["reused_cells"])
                        == (1, WARMUPS, json_sha(inputs), len(plan)), f"Timing settings mismatch for {pair}/{mode}")
                require([s["episode_id"] for s in timing["samples"]] == keys,
                        f"Timing sample order differs for {pair}/{mode}")
            if mode == "dense":
                dense_e2e = e2e["samples"]
                dense_component = component["samples"]

            observations_changed = successes = 0
            for job, a, b, da, db in zip(jobs, e2e["samples"], component["samples"],
                                          dense_e2e, dense_component, strict=True):
                key = job["id"]
                episode = read(directory / f"{key}.json")
                validate_episode(episode, job, mode, checksum, steps, device)
                reference = inputs[key]
                require(all(episode[k] == reference[k] for k in ("initial_state", "instruction")),
                        f"Initial simulator state or instruction differs for {pair}/{mode}/{key}")
                for sample in (a, b):
                    require(all(sample[k] == v for k, v in reference.items())
                            and sample["noise_seed"] == episode["noise_seed"],
                            f"Replay input or noise mismatch: {pair}/{mode}/{key}")
                require(a["action_sha256"] == b["action_sha256"], f"Replay action mismatch: {pair}/{mode}/{key}")
                if episode["initial_observation"] == reference["initial_observation"]:
                    require(a["action_sha256"] == episode["first_action_sha256"],
                            f"Replay differs from first rollout action: {pair}/{mode}/{key}")
                else:
                    observations_changed += 1
                require(positive(a["policy_ms"]) and len(b["step_ms"]) == steps
                        and all(map(positive, b["step_ms"])) and positive(b["component_ms"])
                        and math.isclose(b["component_ms"], sum(b["step_ms"]), abs_tol=1e-6, rel_tol=0),
                        f"Invalid samples for {pair}/{mode}/{key}")
                successes += episode["success"]
                tasks.append(dict(pair=pair, condition=mode, task=job["task"], seed=job["seed"],
                                  success=int(episode["success"]), env_steps=episode["steps_env"], calls=episode["calls"],
                                  e2e_ms=a["policy_ms"], action_ms=b["component_ms"],
                                  e2e_saved_ms=da["policy_ms"]-a["policy_ms"],
                                  action_saved_ms=db["component_ms"]-b["component_ms"]))
            e2e_ms = [v["policy_ms"] for v in e2e["samples"]]
            action_ms = [v["component_ms"] for v in component["samples"]]
            e2e_p50, e2e_p90 = np.percentile(e2e_ms, [50, 90])
            action_p50, action_p90 = np.percentile(action_ms, [50, 90])
            if mode == "dense":
                dense_e2e_p50, dense_action_p50 = e2e_p50, action_p50
            summary.append(dict(pair=pair, condition=mode, n=len(jobs), success=successes,
                                reuse_cells=len(plan), initial_observation_mismatches=observations_changed,
                                e2e_p50_ms=e2e_p50, e2e_p90_ms=e2e_p90,
                                action_p50_ms=action_p50, action_p90_ms=action_p90,
                                e2e_speedup_vs_dense=dense_e2e_p50/e2e_p50,
                                action_speedup_vs_dense=dense_action_p50/action_p50,
                                e2e_reduction_pct=100*(1-e2e_p50/dense_e2e_p50),
                                action_reduction_pct=100*(1-action_p50/dense_action_p50)))
            for step in range(steps):
                p50, p90 = np.percentile([v["step_ms"][step] for v in component["samples"]], [50, 90])
                steps_rows.append(dict(pair=pair, condition=mode, step=step, n=len(jobs), p50_ms=p50, p90_ms=p90))
            counts = [a + len(jobs) for a in counts]
    require(counts == [528, 528, 528] and len(summary) == 22 and len(steps_rows) == 100, "Unexpected final counts")
    tables(out, "summary.csv", summary)
    tables(out, "paired_task_latency.csv", tasks)
    tables(out, "component_by_step.csv", steps_rows)
    print("Verified rollouts=528, E2E=528, action=528")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "rollout", "e2e", "component", "report"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--additional-reference", type=Path)
    parser.add_argument("--pair", choices=PAIRS)
    parser.add_argument("--condition", action="append")
    parser.add_argument("--only", help="Run one rollout key in the selected condition.")
    arg = parser.parse_args()
    project = Path(os.environ["TH_PROJECT"]).resolve()
    out = arg.out.resolve()
    core = import_file("bootstrap_runner", project / "runner.py")
    for pair in PAIRS:
        steps, layers, thresholds = core.SPECS[pair]
        core.SPECS[pair] = (steps, layers, (*thresholds, *ADDITIONAL_THRESHOLDS[pair]))
    if arg.phase == "prepare":
        if arg.reference is None or arg.additional_reference is None:
            parser.error("prepare requires --reference and --additional-reference")
        prepare(core, out, arg.reference.resolve(), arg.additional_reference.resolve())
        return
    manifest = verified_plan(core, out)
    if arg.phase == "report":
        report(core, out, manifest)
        return
    if not arg.pair:
        parser.error("rollout and replay phases require --pair")
    if arg.only and arg.phase != "rollout":
        parser.error("--only applies to smoke rollouts")
    spec = manifest[arg.pair]
    jobs = [job for job in spec["eval"] if arg.only is None or job["id"] == arg.only]
    modes = arg.condition or conditions(spec)
    require(jobs and all(m in conditions(spec) for m in modes), "Unknown condition or episode key")

    assert_isolated()
    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Thor CUDA BF16 is required")
    device = device_info(torch, arg.pair)
    keep_json(core, out / arg.pair / "device.json", device)
    filename = "gr_adapter.py" if arg.pair == PAIRS[0] else "xr_adapter.py"
    module = import_file("thor_pair_adapter", Path(__file__).with_name(filename))
    with torch.inference_mode(), ExitStack() as stack:
        adapter = module.Adapter(project, core, stack)
        for mode in modes:
            if arg.phase == "rollout":
                rollout(core, adapter, out, arg.pair, mode, jobs, device)
            else:
                replay(core, torch, adapter, out, arg.pair, mode, jobs, device, arg.phase)


if __name__ == "__main__":
    main()
