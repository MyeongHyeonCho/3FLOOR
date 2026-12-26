"""Isolated matched-input timings of the full LIBERO policy path on Thor."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import runner


REQUIRED = ("image", "wrist", "pos", "quat", "gripper", "prompt", "noise_seed")
STATEMENT = ("Synchronized wall time from the start of the runner's LIBERO predict() through its "
             "action array on CPU. Includes policy preprocessing, noise or GR00T controller setup, "
             "GPU inference and postprocessing of the executed ten-action chunk. Excludes simulator, "
             "sample file I/O, policy reset, and first-input stock/empty equivalence check.")


def get_cases(pair, work):
    jobs = list(runner.jobs(pair, False))
    paths = {p.stem: p for p in (work / "latency_inputs").glob("*.npz")}
    if len(jobs) != 13 or set(paths) != {j["id"] for j in jobs}:
        raise ValueError(f"Expected the first dense observation of all 13 Thor eval episodes, found {len(paths)}")
    cases = []
    for job in jobs:
        name = job["id"]
        with np.load(paths[name], allow_pickle=False) as z:
            if not set(REQUIRED) <= set(z.files):
                raise ValueError(f"Missing keys in {paths[name]}")
            raw = {k: np.ascontiguousarray(z[k]) for k in REQUIRED[:5]}
            prompt = z["prompt"].item()
            raw["prompt"] = prompt.decode() if isinstance(prompt, bytes) else str(prompt)
            noise_seed = int(z["noise_seed"].item())
        digest = hashlib.sha256(b"".join(raw[k].tobytes() for k in ("pos","quat","gripper","image","wrist"))).hexdigest()
        baseline = runner.read(work/"eval"/"dense"/f"{name}.json")
        if (baseline["job"] != job or baseline["condition"] != "dense" or
                digest != baseline["initial_observation"] or raw["prompt"] != baseline["instruction"] or
                noise_seed != job["seed"] * 1000):
            raise ValueError(f"Saved input or noise differs from first dense request for {name}")
        cases.append((job, raw, noise_seed, digest))
    return cases


def validate_replay(record, path, cases, expected):
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError(f"Replay header differs from the run inputs or runtime: {path}")
    samples = record["samples"]
    if len(samples) != len(cases):
        raise ValueError(f"Replay sample count differs from the plan: {path}")
    for sample, (job, _, seed, digest) in zip(samples, cases, strict=True):
        fields = (sample["episode_id"], sample["suite"], sample["task"], sample["init"],
                  sample["noise_seed"], sample["initial_observation_sha256"])
        entry = (job["id"], job["suite"], job["task"], job["init"], seed, digest)
        if fields != entry or len(sample["action_sha256"]) != 64:
            raise ValueError(f"Replay sample differs from the saved input: {path}, {job['id']}")
    return samples


def pi_predictor():
    import torch
    import pi05_reuse_map as reuse
    pi = runner.load_module("pi05_isolated_latency_adapter", runner.P/"run.py")
    torch.set_float32_matmul_precision("highest")
    policy, pre, post, env_pre, env_post, _ = pi.init_policy()
    if policy.config.num_inference_steps != 10 or policy.config.n_action_steps != 10:
        raise ValueError("Unexpected pi0.5 denoising or action schedule")

    def set_mode(plan):
        cells = {}
        for step, layer, branch in plan:
            cells.setdefault(str(step), {}).setdefault(str(layer), []).append(branch)
        cfg = dict(num_steps=10, map=cells, guards=dict(always_compute_steps=[0], max_consecutive_reuse=None))
        reuse.validate(cfg)
        reuse.apply_reuse_map(policy, cfg, compile_mode=None, exact_opts=None)
        return cfg

    def check_empty(case, cfg):
        job, raw, seed, _ = case
        policy.reset()
        torch.manual_seed(job["seed"])
        np.random.seed(job["seed"])
        noise = torch.randn((1,50,32), generator=torch.Generator().manual_seed(seed)).cuda()
        batch = pi.get_inputs(raw, env_pre, pre)
        reuse.remove_reuse_map(policy)
        stock = policy.predict_action_chunk(batch, noise=noise)
        reuse.apply_reuse_map(policy, dict(cfg, map={}), compile_mode=None, exact_opts=None)
        dense = policy.predict_action_chunk(batch, noise=noise)
        if not torch.equal(stock, dense):
            raise ValueError("pi0.5 empty wrapper differs from stock on fixed input")
        reuse.apply_reuse_map(policy, cfg, compile_mode=None, exact_opts=None)

    def predict(raw, seed):
        noise = torch.randn((1,50,32), generator=torch.Generator().manual_seed(seed)).cuda()
        batch = pi.get_inputs(raw, env_pre, pre)
        chunk = policy.predict_action_chunk(batch, noise=noise)
        if chunk.shape != (1, 50, 7) or not torch.isfinite(chunk).all():
            raise ValueError("Invalid pi0.5 action chunk")
        return torch.stack([env_post({"action":post(a)})["action"][0]
                            for a in chunk[:, :10].transpose(0,1)]).cpu().numpy()

    return policy, set_mode, check_empty, predict


def groot_predictor():
    from execution import make_policy, obs_for_policy, actions_to_env
    policy, ctrl = make_policy("libero_spatial")
    if ctrl.head.num_inference_timesteps != 4:
        raise ValueError("Expected the native four-step GR00T checkpoint")
    size = 0

    def set_mode(plan):
        nonlocal size
        ctrl.configure(4, plan)
        size = len(plan)

    def predict(raw, seed):
        ctrl.begin(seed)
        pred, _ = policy.get_action(obs_for_policy(raw, policy))
        if ctrl.reused != size:
            raise ValueError(f"GR00T reused {ctrl.reused} cells; expected {size}")
        return actions_to_env(pred)

    return policy, set_mode, None, predict


def main(pair, output, requested):
    import torch
    assert_isolated = runner.load_module(
        "th5090_gpu_isolation", runner.G / "measure_latency.py"
    ).assert_isolated

    work = output.resolve()/pair
    valid = ("dense", *[f"th{x}" for x in runner.SPECS[pair][2]])
    conditions = requested or list(valid)
    if any(name not in valid for name in conditions) or len(set(conditions)) != len(conditions):
        raise ValueError(f"Conditions must be distinct members of {valid}")
    cases = get_cases(pair, work)
    assert_isolated()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    with torch.inference_mode():
        policy, configure, check_empty, predict = pi_predictor() if pair == "pi-libero" else groot_predictor()
        def one(case):
            job, raw, seed, digest = case
            policy.reset()
            torch.manual_seed(job["seed"])
            np.random.seed(job["seed"])
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            actions = predict(raw, seed)
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - start) / 1e6
            if actions.shape != (10, 7) or not np.isfinite(actions).all() or not np.isfinite(ms) or ms <= 0:
                raise ValueError(f"Invalid inference for {job['id']}")
            return dict(episode_id=job["id"], suite=job["suite"], task=job["task"], init=job["init"],
                        noise_seed=seed, initial_observation_sha256=digest, policy_ms=ms,
                        action_sha256=hashlib.sha256(actions.tobytes()).hexdigest())

        input_sha = hashlib.sha256(json.dumps(
            [(job["id"],digest,raw["prompt"],seed) for job,raw,seed,digest in cases],
            ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        runtime = dict(**runner.runtime_metadata(torch),
                       matmul_precision=torch.get_float32_matmul_precision())
        for condition in conditions:
            assert_isolated()
            plan, map_sha = runner.static_map(pair, work, condition)
            filename = work/"latency"/f"{condition}.json"
            metadata = dict(pair=pair, condition=condition, map_sha256=map_sha,
                            reused_cells_per_call=len(plan), steps=runner.SPECS[pair][0],
                            n=len(cases), warmups=3, batch_size=1, input_manifest_sha256=input_sha,
                            **runtime)
            if filename.is_file():
                samples = validate_replay(runner.read(filename), filename, cases, metadata)
                if any(not np.isfinite(s["policy_ms"]) or s["policy_ms"] <= 0 for s in samples):
                    raise ValueError(f"Invalid completed E2E timings: {filename}")
                print(pair, condition, "retained", len(samples), flush=True)
                continue
            cfg = configure(plan)
            if check_empty is not None:
                check_empty(cases[0], cfg)
            for _ in range(3):
                one(cases[0])
            samples = []
            for case in cases:
                assert_isolated()
                samples.append(one(case))
            assert_isolated()
            times = [s["policy_ms"] for s in samples]
            payload = dict(**metadata, sample_unit="one first dense request per episode",
                           warmup_case=cases[0][0]["id"],
                           pi_stock_empty_bitwise_verified=check_empty is not None, timing_boundary=STATEMENT,
                           median_ms=float(np.median(times)), p90_ms=float(np.percentile(times,90)), samples=samples)
            runner.save(filename, payload)
            print(pair,condition,len(samples),payload["median_ms"],payload["p90_ms"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=("pi-libero","gr00t-libero"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--condition", nargs="+", help="Default: dense and all eleven thresholds")
    args = parser.parse_args()
    main(args.pair, args.out, args.condition)
