"""Replay the twelve LIBERO conditions and time their action transformer on Thor."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


OUTPUT = Path(__file__).resolve().parent
EXTENSION = OUTPUT.parent
NATIVE = EXTENSION
CONDITIONS = dict.fromkeys(('dense', 'th0.98', 'th0.96', 'th0.94', 'th0.92', 'th0.90', 'th0.88', 'th0.86', 'th0.84', 'th0.82', 'th0.80', 'th0.78'), EXTENSION)

BOUNDARIES = {
    "gr00t-libero": (
        "GR00T N1.6 action head's AlternateVLDiT.forward, summed over four calls; "
        "includes DiT timestep encoding, 32 transformer blocks and internal output modulation/normalization/projection; "
        "excludes backbone, action encoder, external action decoder, Euler update and policy processing."
    ),
    "pi-libero": (
        "Pi0.5 Gemma _expert_forward, summed over ten calls; "
        "includes RoPE, the 18 layer stack and final expert normalization; "
        "excludes PaliGemma prefix, action and timestep embedding, mask preparation, action output projection, "
        "Euler update and policy processing."
    ),
}

sys.path.insert(0, str(EXTENSION))
from time_5090 import get_cases, groot_predictor, pi_predictor, runner, validate_replay


class StepEvents:
    def __init__(self, cuda, count):
        self.cuda = cuda
        self.stream = cuda.current_stream()
        self.events = [(cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)) for _ in range(count)]
        self.count = 0
        self.active = False

    def wrap(self, forward):
        def timed_forward(*args, **kwargs):
            if not self.active:
                return forward(*args, **kwargs)
            if self.count == len(self.events) or self.cuda.current_stream() != self.stream:
                raise RuntimeError("Unexpected component call or CUDA stream")
            start, stop = self.events[self.count]
            start.record(self.stream)
            output = forward(*args, **kwargs)
            stop.record(self.stream)
            self.count += 1
            return output

        return timed_forward

    def measure(self, predict, raw, seed):
        self.count = 0
        self.active = True
        try:
            actions = predict(raw, seed)
        finally:
            self.active = False
        self.cuda.synchronize()
        if self.count != len(self.events):
            raise RuntimeError(f"Expected {len(self.events)} component calls; got {self.count}")
        steps = [start.elapsed_time(stop) for start, stop in self.events]
        if not np.isfinite(steps).all() or min(steps) <= 0:
            raise RuntimeError(f"Invalid component times {steps}")
        return actions, steps


def condition_inputs(pair, condition, count, layers):
    root = CONDITIONS[condition] / pair
    reference = runner.read(root / "latency" / f"{condition}.json")
    if condition == "dense":
        plan, digest = [], None
    else:
        map_path = root / "maps" / f"{condition}.json"
        reuse_map = runner.read(map_path)
        if (reuse_map["pair"], reuse_map["steps"], reuse_map["layers"]) != (pair, count, layers):
            raise ValueError(f"Map identity mismatch in {map_path}")
        plan = [tuple(cell) for cell in reuse_map["plan"]]
        digest = runner.digest(map_path)
    if (reference["pair"], reference["condition"], reference["map_sha256"], reference["steps"],
            reference["reused_cells_per_call"], reference["batch_size"]) != (pair, condition, digest, count, len(plan), 1):
        raise ValueError(f"Saved timing does not match {pair} {condition}")
    if len(set(plan)) != len(plan) or any(
        not (0 < step < count and 0 <= layer < layers and branch in runner.BRANCHES) for step, layer, branch in plan
    ):
        raise ValueError(f"Invalid {pair} {condition} reuse plan")
    return plan, digest, reference


def measure(pair, requested):
    import torch

    assert_isolated = runner.load_module("action_component_gpu_isolation", runner.G / "measure_latency.py").assert_isolated
    count, layers, _ = runner.SPECS[pair]
    cases = get_cases(pair, NATIVE / pair)
    cohort_sha = sha256(json.dumps(
        [(job["id"], digest, raw["prompt"], seed) for job, raw, seed, digest in cases],
        ensure_ascii=False, separators=(",", ":"),
    ).encode()).hexdigest()
    conditions = requested or list(CONDITIONS)
    if len(conditions) != len(set(conditions)):
        raise ValueError("Duplicate timing condition")
    assert_isolated()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    with torch.inference_mode():
        if pair == "pi-libero":
            import pi05_reuse_map

            policy, configure, check_empty, predict = pi_predictor()
            owner, name = pi05_reuse_map, "_expert_forward"
        else:
            policy, configure, check_empty, predict = groot_predictor()
            owner, name = policy.model.action_head.model, "forward"
        timer = StepEvents(torch.cuda, count)
        timed_forward = timer.wrap(getattr(owner, name))
        runtime = dict(**runner.runtime_metadata(torch),
                       matmul_precision=torch.get_float32_matmul_precision())

        def one(case):
            job, raw, seed, digest = case
            policy.reset()
            torch.manual_seed(job["seed"])
            np.random.seed(job["seed"])
            actions, steps = timer.measure(predict, raw, seed)
            if actions.shape != (10, 7) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid action for {job['id']}")
            return dict(episode_id=job["id"], suite=job["suite"], task=job["task"], init=job["init"],
                        noise_seed=seed, initial_observation_sha256=digest,
                        action_sha256=sha256(actions.tobytes()).hexdigest(),
                        component_ms=sum(steps), step_ms=steps)

        for condition in conditions:
            assert_isolated()
            plan, map_sha, reference = condition_inputs(pair, condition, count, layers)
            metadata = dict(pair=pair, condition=condition, map_sha256=map_sha, steps=count,
                            reused_cells_per_call=len(plan), batch_size=1, warmups=3, n=len(cases),
                            input_manifest_sha256=cohort_sha, **runtime)
            reference_path = CONDITIONS[condition] / pair / "latency" / f"{condition}.json"
            baseline = validate_replay(reference, reference_path, cases, metadata)
            indexed = {sample["episode_id"]: sample for sample in baseline}
            filename = OUTPUT / pair / f"{condition}.json"
            if filename.is_file():
                samples = validate_replay(runner.read(filename), filename, cases, metadata)
                for sample, prior in zip(samples, baseline, strict=True):
                    steps = sample["step_ms"]
                    if (sample["action_sha256"] != prior["action_sha256"] or len(steps) != count
                            or any(not math.isfinite(step) or step <= 0 for step in steps)
                            or not math.isclose(sum(steps), sample["component_ms"], rel_tol=0, abs_tol=1e-6)):
                        raise ValueError(f"Invalid completed action timing: {filename}, {sample['episode_id']}")
                print(pair, condition, "retained", len(samples), flush=True)
                continue
            configured = configure(plan)
            if check_empty is not None:
                check_empty(cases[0], configured)
            samples = []
            with patch.object(owner, name, timed_forward):
                for _ in range(3):
                    one(cases[0])
                for case in cases:
                    assert_isolated()
                    sample = one(case)
                    prior = indexed[sample["episode_id"]]
                    keys = ("suite", "task", "init", "initial_observation_sha256", "noise_seed", "action_sha256")
                    if any(sample[key] != prior[key] for key in keys):
                        raise ValueError(f"Instrumented action or input differs for {pair} {condition} {sample['episode_id']}")
                    samples.append(sample)
            assert_isolated()
            values = [record["component_ms"] for record in samples]
            median, p90 = map(float, np.percentile(values, [50, 90]))
            result = dict(**metadata, timing_boundary=BOUNDARIES[pair],
                          measurement="sum of same-stream CUDA event spans, one span per denoising forward",
                          verified_matching_action_hashes=len(samples), median_ms=median, p90_ms=p90,
                          samples=samples)
            runner.save(filename, result)
            print(f"{pair} {condition} n={len(samples)} p50={median:.4f} ms p90={p90:.4f} ms", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=BOUNDARIES)
    parser.add_argument("--condition", nargs="+", choices=CONDITIONS)
    args = parser.parse_args()
    measure(args.pair, args.condition)
