"""3FLOOR calibration for the GR00T N1.6 LIBERO checkpoint. Run with the GR00T Python.

split                    requires all 35 baseline episode completion markers
sensitivity --suite ...  same-noise single-cell normalized action MSE, first 10 train calls/suite
maps                     one equal-suite mean sensitivity table and map per budget
offline --suite ...      held-out calls and same-noise step-only/reuse comparisons

The per-call metric uses every actual action token and every non-padding action dimension
of the fine-tuned embodiment. The MAC denominator is the dense repeated action head.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
OBS = ROOT / "observations"
OUT = ROOT / "results/calibration"
SUITES = ("libero_spatial", "libero_10")
BRANCHES = ("attn", "mlp")
BASE_STEPS = 10


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, allow_nan=False, ensure_ascii=False)
        tmp = Path(stream.name)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def split():
    rng = random.Random(0)
    output = {"train": [], "test": [], "seed": 0}
    for suite in SUITES:
        candidates = []
        tasks = range(10) if suite == SUITES[0] else [0, 8, 9]
        inits = range(2) if suite == SUITES[0] else range(5)
        for task in tasks:
            for init in inits:
                directory = OBS / f"{suite}_t{task}_i{init}"
                marker = read(directory / "complete.json")
                files = [directory / f"c{c:03d}.npz" for c in range(marker["n_calls"])]
                if not files or any(not p.is_file() for p in files):
                    raise RuntimeError(f"Incomplete observation files under {directory}")
                candidates.extend(str(f.relative_to(OBS)) for f in files)
        if len(candidates) < 140:
            raise RuntimeError(f"{suite} has {len(candidates)} completed calls, 140 required")
        rng.shuffle(candidates)
        output["train"].extend(candidates[:70])
        output["test"].extend(candidates[70:140])
    save(OUT / "split.json", output)


def cells(controller):
    for layer, block in enumerate(controller.blocks):
        yield layer, "attn", block.attn1
        yield layer, "mlp", block.ff


def prepare(policy, paths):
    """Follow the public inference processor path; execute the frozen prefix once per batch."""
    import torch
    from gr00t.policy.gr00t_policy import MessageType, _rec_to_dtype
    from execution import obs_for_policy

    examples, seeds = [], []
    for path in paths:
        with np.load(OBS / path, allow_pickle=False) as data:
            obs = obs_for_policy(data, policy)
            seeds.append(int(data["noise_seed"]))
        single, = policy._unbatch_observation(obs)
        step = policy._to_vla_step_data(single)
        examples.append(policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}]))
    inputs = _rec_to_dtype(policy.collate_fn(examples), dtype=torch.bfloat16)
    backbone_in, action_in = policy.model.prepare_input(**inputs)
    backbone_out = policy.model.backbone(backbone_in)
    head = policy.model.action_head
    features = head._encode_features(backbone_out, action_in)
    return dict(backbone_features=features.backbone_features, state_features=features.state_features,
                embodiment_id=action_in.embodiment_id, backbone_output=backbone_out), seeds


class Batch:
    def __init__(self, policy, controller, paths):
        self.controller = controller
        self.features, self.seeds = prepare(policy, paths)
        action_cfg = policy.modality_configs["action"]
        self.horizon = len(action_cfg.delta_indices)
        params = policy.processor.state_action_processor.norm_params[policy.embodiment_tag.value]["action"]
        self.width = sum(int(params[key]["dim"].item()) for key in action_cfg.modality_keys)
        if (self.horizon, self.width) != (16, 7):
            raise ValueError(f"Unexpected LIBERO action envelope {(self.horizon, self.width)}")

    def run(self):
        ctrl = self.controller
        ctrl.begin(self.seeds[0])
        ctrl.head.paired_noise_seeds = list(self.seeds)
        result = ctrl.head.get_action_with_features(**self.features)["action_pred"]
        return result[:, :self.horizon, :self.width].float()


def measure_dense(batch, steps):
    """Record prior-step branch outputs and per-example executed dense matmul MACs."""
    import torch
    ctrl = batch.controller
    ctrl.configure(steps)
    history = defaultdict(list)
    costs = defaultdict(float)
    hooks = []
    modules = dict(ctrl.head.named_modules())
    branch_cost_group = {}
    for l, name, module in cells(ctrl):
        for sub in module.modules():
            branch_cost_group[sub] = (l, name)
        def cache(m, args, result, key=(l, name)):
            history[key].append(result)
        hooks.append(module.register_forward_hook(cache))
        if name == "attn":
            def attention(m, args, kwargs, out, key=(l, name)):
                query = args[0] if args else kwargs["hidden_states"]
                context = kwargs.get("encoder_hidden_states")
                key_len = query.shape[1] if context is None else context.shape[1]
                costs[key] += 2 * query.shape[1] * key_len * m.to_q.out_features
            hooks.append(module.register_forward_hook(attention, with_kwargs=True))
    def linear(m, args, result):
        # Batch dimension is excluded. Norm/time projections may take (B,D).
        rows = args[0].numel() // (args[0].shape[0] * args[0].shape[-1])
        costs[branch_cost_group.get(m, "other")] += rows * args[0].shape[-1] * result.shape[-1]
    for m in modules.values():
        if isinstance(m, torch.nn.Linear) or type(m).__name__ == "CategorySpecificLinear":
            hooks.append(m.register_forward_hook(linear))
    step_outputs = []
    hooks.append(ctrl.dit.register_forward_hook(lambda m, args, result: step_outputs.append(result)))
    try:
        baseline = batch.run()
    finally:
        for hook in hooks:
            hook.remove()
    if len(step_outputs) != steps or any(len(v) != steps for v in history.values()):
        raise RuntimeError("Denoiser step count differed from calibration schedule")
    if not costs["other"] or any(costs[key] <= 0 for key in history):
        raise RuntimeError("Could not count all branch costs and other denoiser projections")
    macs = [[costs[(l, b)] / steps for b in BRANCHES] for l in range(len(ctrl.blocks))]
    return baseline, history, step_outputs, macs, sum(costs.values()) / steps


def sensitivity_paths(suite, steps, offset):
    return OUT / "sensitivity" / f"N{steps}_{suite}_{offset:02d}.json"


def row_mse(pred, baseline):
    arr = (pred - baseline).square().mean(dim=(1, 2)).cpu().numpy()
    if not np.isfinite(arr).all():
        raise FloatingPointError("Nonfinite action MSE")
    return arr.tolist()


def sensitivity_batch(batch, paths, args, offset):
    import torch
    ctrl = batch.controller
    path = sensitivity_paths(args.suite, args.steps, offset)
    data = read(path) if path.exists() else {"paths": paths, "steps": args.steps, "rows": {}}
    if data["paths"] != paths:
        raise ValueError(f"Conflicting split/batch in {path}")
    if data.get("complete"):
        return
    base, history, outputs, branch_macs, total = measure_dense(batch, args.steps)
    fingerprint = hashlib.sha256(base.cpu().numpy().tobytes()).hexdigest()
    if "dense_fingerprint" in data and fingerprint != data["dense_fingerprint"]:
        raise ValueError("Baseline changed on resume; keep different runs in separate output directories")
    data.update(branch_macs=branch_macs, total_step_macs=total, envelope=list(base.shape[1:]),
                gpu=torch.cuda.get_device_name(base.device) if base.is_cuda else str(base.device),
                torch_version=str(torch.__version__), dense_fingerprint=fingerprint)
    original = ctrl.dit.forward
    for k in range(1, args.steps):
        for l, branch, module in cells(ctrl):
            key = f"{k},{l},{branch}"
            if key in data["rows"]:
                continue
            current = -1
            def forward(*a, **kw):
                nonlocal current
                current += 1
                if current < k:
                    return outputs[current]
                return original(*a, **kw)
            original_branch = module.forward
            def override(*a, **kw):
                if current == k:
                    return history[(l, branch)][k - 1]
                return original_branch(*a, **kw)
            with patch.object(ctrl.dit, "forward", forward), patch.object(module, "forward", override):
                result = batch.run()
            if not data["rows"]:
                # An independently executed full-step replay must reproduce the cached-prefix path.
                ctrl.configure(args.steps, [(k, l, branch)])
                direct = batch.run()
                if not torch.equal(result, direct) or ctrl.reused != 1:
                    raise RuntimeError("Single-cell replay differs from rollout hook")
                ctrl.configure(args.steps)
            data["rows"][key] = row_mse(result, base)
            if len(data["rows"]) % 16 == 0:
                save(path, data)
        print(args.suite, f"batch {offset}, step {k}/{args.steps-1}", flush=True)
    data["complete"] = True
    save(path, data)


def solve_chain(costs, cap):
    """Minimize sum of selected costs with at most cap consecutive selected indices."""
    table = {0: (0.0, ())}
    for step, cost in costs:
        fresh = {0: min(table.values())}
        for run, (score, selected) in table.items():
            if run < cap:
                fresh[run + 1] = (score + cost, selected + (step,))
        table = fresh
    return min(table.values())[1]


def fixed_map(sensitivity, branch_macs, step_macs, goal, keep_last, cap, reference_steps=BASE_STEPS):
    """Use a Lagrange multiplier per MAC and DP per branch as in the original M maps."""
    n_steps = sensitivity.shape[0]
    base_macs = reference_steps * step_macs
    dense_saving = 1 - n_steps / reference_steps
    reusable = range(1, n_steps - 1 if keep_last else n_steps)
    cap = len(reusable) if cap is None else cap
    max_uses = len(reusable) - len(reusable) // (cap + 1)
    maximum = dense_saving + max_uses * branch_macs.sum() / base_macs
    budget = min(goal, maximum)
    # Normalize terms to avoid loss of precision from large MAC magnitudes.
    norm_macs = branch_macs / branch_macs.max()
    scale = max(float(np.median(sensitivity[list(reusable)])), 1e-30) if reusable else 1
    scaled = sensitivity / scale
    def at(lam):
        plan = []
        amount = 0.0
        for l in range(branch_macs.shape[0]):
            for b, branch in enumerate(BRANCHES):
                costs = [(k, scaled[k, l, b] - lam * norm_macs[l, b]) for k in reusable]
                indices = solve_chain(costs, cap)
                plan.extend((k, l, branch) for k in indices)
                amount += len(indices) * branch_macs[l, b]
        return sorted(plan), dense_saving + amount / base_macs
    if goal <= dense_saving + 1e-12 or not reusable:
        return [], dense_saving, maximum
    high = 1.0
    while at(high)[1] + 1e-10 < budget:
        high *= 4
        if high > 1e30:
            raise RuntimeError("Unreachable reuse budget")
    low = 0.0
    for _ in range(53):
        mid = (low + high) / 2
        if at(mid)[1] + 1e-10 >= budget:
            high = mid
        else:
            low = mid
    plan, actual = at(high)
    return plan, actual, maximum


def threshold_map(scores, macs, total, target):
    candidates = sorted((scores[k, l, b] / macs[l, b], k, l, BRANCHES[b], macs[l, b])
                        for k in range(1, scores.shape[0]) for l in range(macs.shape[0]) for b in range(2))
    plan, saved = [], 1 - scores.shape[0] / BASE_STEPS
    for _, k, l, branch, cost in candidates:
        if saved >= target - 1e-10:
            break
        plan.append((k, l, branch))
        saved += cost / (BASE_STEPS * total)
    return sorted(plan), saved


def maps(steps):
    manifest = read(OUT / "split.json")
    arrays, all_costs, all_totals = [], [], []
    for suite in SUITES:
        wanted = [p for p in manifest["train"] if p.startswith(suite + "_t")][:10]
        processed = []
        for p in sorted((OUT / "sensitivity").glob(f"N{steps}_{suite}_*.json")):
            d = read(p)
            if not d.get("complete"):
                raise RuntimeError(f"Pending sensitivity batch {p}")
            processed.extend(d["paths"])
            costs = np.asarray(d["branch_macs"])
            n = len(d["paths"])
            scores = np.full((n, steps, len(costs), len(BRANCHES)), np.nan, dtype=np.float64)
            for key, values in d["rows"].items():
                k, l, branch = key.split(",")
                scores[:, int(k), int(l), BRANCHES.index(branch)] = values
            if not np.isfinite(scores[:, 1:]).all():
                raise ValueError(f"Incomplete sensitivity table {p}")
            arrays.append(scores)
            all_costs.extend([costs] * n)
            all_totals.extend([d["total_step_macs"]] * n)
        if processed != wanted:
            raise ValueError(f"Expected exactly the 10 scheduled calibration calls for {suite}")
    scores = np.mean(np.concatenate(arrays), axis=0)
    costs, total = np.mean(all_costs, axis=0), np.mean(all_totals)
    write_maps(scores, costs, total, sum(len(x) for x in arrays), OUT / "maps")
    if steps in (4, BASE_STEPS):
        project = ROOT.parent.parent
        config = "M_40" if steps == BASE_STEPS else f"N{steps}_native_M_40"
        stem = "groot16_libero_M40" if steps == BASE_STEPS else "groot16_libero_native_M40"
        title = f"GR00T N1.6 · LIBERO   |   {steps}-step M_40 재사용 맵"
        subprocess.run([sys.executable, str(project / "plot_map.py"), str(OUT / "maps" / f"{config}.json"),
                        str(project / "figures" / stem), "--title", title, "--layers", str(scores.shape[1])],
                       check=True)


def write_maps(scores, costs, total, n_calls, destination, native_steps=4):
    """Export a measured (N,L,2) mean sensitivity table and dense per-step MACs as GR00T plans."""
    scores = np.asarray(scores, dtype=np.float64)
    costs = np.asarray(costs, dtype=np.float64)
    steps, layers, modules = scores.shape
    if steps < 2 or modules != len(BRANCHES) or costs.shape != (layers, modules):
        raise ValueError("Invalid (step, layer, branch) calibration geometry")
    if not np.isfinite(scores[1:]).all() or np.any(scores[1:] < 0):
        raise ValueError("Single-cell MSE must be finite and nonnegative at every reusable step")
    if not np.isfinite(costs).all() or np.any(costs <= 0) or not np.isfinite(total) or total < costs.sum():
        raise ValueError("Invalid branch MACs or dense-step MAC denominator")
    reports = []
    def export(name, target, chosen, actual, last, run, reference_steps=BASE_STEPS):
        out = {"name": name, "steps": steps, "plan": chosen, "saved_nominal": actual,
               "target": target, "guards": {"always_compute_steps": [0, steps-1] if last else [0],
                                            "max_consecutive_reuse": run},
               "train_calls": n_calls, "reference_steps": reference_steps,
               "saved_vs_10": 1 - (1 - actual) * reference_steps / BASE_STEPS,
               "saved_within_schedule": 1 - (1 - actual) * reference_steps / steps,
               "mean_dense_step_macs": total, "mean_branch_macs": costs.tolist()}
        save(destination / (name + ".json"), out)
        reports.append((name, len(chosen), round(actual, 5)))
    if steps == BASE_STEPS:
        # Exact schedules from 3FLOOR analyze.even_steps for the U and A controls.
        schedules = [(5,), (3, 6), (2, 5, 8), (1, 3, 5, 7), (1, 2, 4, 6, 7), (1, 2, 4, 5, 7, 8)]
        for count, slots in enumerate(schedules, start=1):
            for family, branches in (("U", BRANCHES), ("A", ("attn",))):
                chosen = [(k, l, b) for k in slots for l in range(layers) for b in branches]
                actual = sum(costs[l, BRANCHES.index(b)] for _, l, b in chosen) / (BASE_STEPS * total)
                export(f"{family}_r{count}", actual, chosen, actual, True, 2)
        for level in range(10, 61, 10):
            target = level / 100
            plan, achieved, _ = fixed_map(scores, costs, total, target, True, 2)
            export(f"M_{level}", target, plan, achieved, True, 2)
        for level in range(10, 91, 10):
            target = level / 100
            plan, achieved = threshold_map(scores, costs, total, target)
            export(f"Mx_{level}", target, plan, achieved, False, None)
    if steps == native_steps and native_steps != BASE_STEPS:
        for level in (10, 20, 30, 40, 50, 60):
            target = level / 100
            plan, achieved, _ = fixed_map(scores, costs, total, target, True, 2, reference_steps=steps)
            export(f"N{steps}_native_M_{level}", target, plan, achieved, True, 2, reference_steps=steps)
    targets = [i/100 for i in range(10, 91, 10)] if steps == BASE_STEPS else [i/1000 for i in range(100, 851, 25)]
    for target in targets:
        if target <= 1 - steps / BASE_STEPS + 1e-9:
            continue
        for cap in [2, 3, 4, None]:
            n = steps - 1
            cap_value = n if cap is None else cap
            maximum = (1 - steps / BASE_STEPS
                       + (n - n // (cap_value + 1)) * costs.sum() / (BASE_STEPS * total))
            if cap is None or maximum >= target - 0.011:
                break
        plan, achieved, _ = fixed_map(scores, costs, total, target, False, cap)
        name = f"Mg_{round(target*100)}" if steps == BASE_STEPS else f"N{steps}_s{round(target*1000):03d}"
        export(name, target, plan, achieved, False, cap)
    print(reports)


def evaluate_batch(batch, paths, configs, path):
    import torch
    ctrl = batch.controller
    results = read(path) if path.exists() else {"paths": paths, "mse": {}, "gpu": torch.cuda.get_device_name()}
    if results["paths"] != paths:
        raise ValueError(f"Conflicting input paths in {path}")
    ctrl.configure(BASE_STEPS)
    base = batch.run()
    native_steps = int(ctrl.head.config.num_inference_timesteps)
    ctrl.configure(native_steps)
    native = batch.run()
    native_rows = results.setdefault("mse_vs_native", {})
    results["native_steps"] = native_steps
    digest = hashlib.sha256(base.cpu().numpy().tobytes()).hexdigest()
    if results.setdefault("dense_fingerprint", digest) != digest:
        raise ValueError(f"Baseline changed on resume in {path}")
    for name, cfg in configs.items():
        signature = hashlib.sha256(json.dumps([cfg["steps"],cfg["plan"]],sort_keys=True).encode()).hexdigest()
        prior = results.setdefault("config_hash", {}).get(name)
        if name in results["mse"] and name in native_rows and signature == prior:
            continue
        ctrl.configure(cfg["steps"], cfg["plan"])
        pred = batch.run()
        results["mse"][name] = row_mse(pred, base)
        native_rows[name] = row_mse(pred, native)
        results["config_hash"][name] = signature
        save(path, results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["split", "sensitivity", "maps", "offline", "summary"])
    ap.add_argument("--suite", choices=SUITES)
    ap.add_argument("--steps", type=int, default=BASE_STEPS, choices=range(2, BASE_STEPS+1))
    ap.add_argument("--batch-size", type=int, default=10, choices=[1,2,5,10])
    ap.add_argument("--partition", choices=["train","test"], default="test")
    args = ap.parse_args()
    if args.command == "split":
        split()
        return
    if args.command == "maps":
        maps(args.steps)
        return
    files = sorted((OUT / "maps").glob("*.json"))
    configs = {f"S{i}":{"steps":i,"plan":[]} for i in range(1, BASE_STEPS+1)}
    for file in files:
        cfg = read(file)
        configs[cfg["name"]] = cfg
    if args.command == "summary":
        all_rows = {}
        all_native = defaultdict(dict)
        valid = set(read(OUT/"split.json")[args.partition])
        for f in sorted((OUT / "offline" / args.partition).glob("*.json")):
            d = read(f)
            for name, values in d["mse"].items():
                rows = all_rows.setdefault(name, {})
                for p, value in zip(d["paths"], values, strict=True):
                    if p in rows:
                        raise ValueError(f"Duplicate held-out observation {p}")
                    rows[p] = value
                all_native[name].update(zip(d["paths"], d["mse_vs_native"][name], strict=True))
        absent = sorted(set(configs) - set(all_rows))
        if absent:
            raise ValueError(f"Offline results missing configurations: {absent}")
        stats = {}
        for name, rows in all_rows.items():
            if set(rows) != valid:
                raise ValueError(f"{name} has {len(rows)}/{len(valid)} distinct calls")
            ids = sorted(rows)
            values = np.array([rows[key] for key in ids])
            worst = np.sort(values)[-max(1, len(values) // 20):].sum()
            bootstrap = np.random.default_rng(0).choice(values, size=(2000, len(values))).mean(axis=1)
            result = {"calls": len(values), "median": float(np.median(values)),
                      "mean": float(values.mean()), "p90": float(np.percentile(values, 90)),
                      "mean_ci95_bootstrap": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                      "top5pct_share": float(worst / max(1e-30, values.sum()))}
            native_vals = np.array([all_native[name][key] for key in ids])
            result["vs_native_median"] = float(np.median(native_vals))
            result["vs_native_mean"] = float(native_vals.mean())
            if name in configs and configs[name]["plan"]:
                cfg = configs[name]
                # Compare to the nearest pure step count by actual MAC removal.
                reference = f"S{min(10, max(1, round(10 * (1 - cfg['saved_vs_10']))))}"
                if reference in all_rows and set(all_rows[reference]) == valid:
                    ref = np.array([all_rows[reference][key] for key in ids])
                    delta = values - ref
                    half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
                    result.update(reference=reference, fraction_lower=float(np.mean(values < ref)),
                                  paired_mean_difference=float(delta.mean()),
                                  paired_difference_ci95=[float(delta.mean()-half), float(delta.mean()+half)])
            stats[name] = result
        if not stats:
            raise ValueError("No complete evaluation batch")
        save(OUT / f"offline_{args.partition}_summary.json", stats)
        return
    if not args.suite:
        ap.error("Select one LIBERO suite with --suite")
    import torch
    from execution import make_policy
    partition = "train" if args.command == "sensitivity" else args.partition
    paths = [p for p in read(OUT / "split.json")[partition] if p.startswith(args.suite + "_t")]
    if args.command == "sensitivity":
        paths = paths[:10]
    policy, ctrl = make_policy(args.suite)
    with torch.inference_mode():
        for off in range(0, len(paths), args.batch_size):
            selected = paths[off:off + args.batch_size]
            batch = Batch(policy, ctrl, selected)
            if args.command == "sensitivity":
                sensitivity_batch(batch, selected, args, off)
            else:
                target = OUT / "offline" / partition / f"{args.suite}_{off:02d}.json"
                evaluate_batch(batch, selected, configs, target)


if __name__ == "__main__":
    main()
