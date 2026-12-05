"""Audit already-written 5090 LIBERO maps and episode records; never run a policy."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
MODELS = {"pi-libero": (10, 18), "gr00t-libero": (4, 32)}
THRESHOLDS = ("0.98", "0.96", "0.94")
BRANCHES = ("attn", "mlp")
COLUMNS = ("call", "layer", "branch", "ref_step", "step", "cosine")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def expected_jobs(profile):
    jobs = {}
    for suite, tasks, offset, cap in (("libero_spatial", range(10), 1000, 280),
                                     ("libero_10", (0, 8, 9), 5000, 520)):
        for task, init in product(tasks, (20, 21) if profile else range(10)):
            name = f"{suite}_t{task:02d}_i{init:02d}"
            jobs[name] = dict(id=name, suite=suite, task=task, init=init,
                              seed=offset+100*task+init, cap=cap)
    return jobs


def validate_episode(row, job, condition, steps, digest):
    require(row["job"] == job, ("manifest", job, row["job"]))
    require(row["condition"] == condition and row["map_sha256"] == digest, (job, "condition or map"))
    require(row["steps_native"] == row["steps"] == steps, (job, "native steps"))
    require(0 < row["steps_env"] <= job["cap"], (job, "horizon"))
    require(row["calls"] == math.ceil(row["steps_env"]/10), (job, "action chunk count"))
    require(type(row["success"]) is bool and row["instruction"], (job, "outcome"))
    for name in ("initial_state", "initial_observation"):
        require(len(row[name]) == 64 and int(row[name], 16) >= 0, (job, name))
    if condition == "dense-profile":
        require(row["latency_ms"] == [] and row["latency_include_from"] is None, job)
    else:
        times = row["latency_ms"]
        require(len(times) == row["calls"] and all(math.isfinite(v) and v > 0 for v in times), job)
        require(0 <= row["latency_include_from"] <= min(3, len(times)), (job, "timed offset"))
    return tuple(row[k] for k in ("hostname", "gpu", "gpu_uuid", "torch_version", "cuda_version"))


def read_profile_file(path, calls, layers, pairs, pair_index):
    # Independent indexes ensure duplicated and missing columns cannot cancel each other.
    shape = (calls, layers, 2, len(pairs))
    seen = np.zeros(shape, dtype=bool)
    values = np.empty(shape, dtype=np.float64)
    count = 0
    with path.open(newline="") as f:
        reader = csv.reader(f)
        require(tuple(next(reader)) == COLUMNS, path)
        for call, layer, name, j, k, score in reader:
            c, l = int(call), int(layer)
            br = BRANCHES.index(name)
            idx = (c, l, br, pair_index[int(j), int(k)])
            value = float(score)
            require(0 <= c < calls and 0 <= l < layers and not seen[idx], (path, idx))
            require(math.isnan(value) or -1 <= value <= 1, (path, idx, value))
            seen[idx] = True
            values[idx] = value
            count += 1
    require(seen.all() and count == values.size, (path, "incomplete", count, shape))
    return values


def exact_q10(matrices):
    # Integer equivalent of a weight 1 / (E * C) for each call in an E-episode corpus.
    # This independently resolves a value on exactly the P10 boundary without epsilon.
    counts = [len(m) for m in matrices]
    common = math.lcm(*counts)
    total = len(counts)*common
    target = (total+9)//10
    weights = [common//n for n in counts for _ in range(n)]
    require(sum(weights) == total, "invalid total weight")
    values = np.concatenate(matrices).reshape(sum(counts), -1)
    out = np.full(values.shape[1], np.nan)
    for idx, sample in enumerate(values.T):
        if not np.isfinite(sample).all():
            continue
        cumulative = 0
        for row in np.argsort(sample):
            cumulative += weights[int(row)]
            if cumulative >= target:
                out[idx] = sample[row]
                break
    return out.reshape(matrices[0].shape[1:])


def audit(pair, require_eval):
    n, layers = MODELS[pair]
    work = BASE/pair
    profiles = expected_jobs(True)
    evaluations = expected_jobs(False)
    require(profiles.keys().isdisjoint(evaluations.keys()), "leaking episode ID")
    plan = read(BASE/"plan.json")[pair]
    for key, expected in (("profile", profiles), ("eval", evaluations)):
        require(len(plan[key]) == len(expected), key)
        require({r["id"]: r for r in plan[key]} == expected, ("plan", key))
    require(tuple(plan["thresholds"]) == THRESHOLDS, "manifest thresholds")
    require({p.parent.name for p in (work/"profile").glob("*/episode.json")} == set(profiles), "PROFILE PENDING")
    pairs = list(combinations(range(n), 2))
    pair_index = {p: i for i,p in enumerate(pairs)}
    matrices, source_list, runtimes = [], [], set()
    for name, job in profiles.items():
        path = work/"profile"/name
        row = read(path/"episode.json")
        runtimes.add(validate_episode(row, job, "dense-profile", n, None))
        matrix = read_profile_file(path/"samples.csv", row["calls"], layers, pairs, pair_index)
        matrices.append(matrix)
        source_list.append(dict(episode=name, calls=row["calls"], csv_sha256=sha(path/"samples.csv")))
    q10 = exact_q10(matrices)
    require(len(runtimes) == 1, "profile runtime mix")
    hashes = {"dense": None}
    counts, eval_counts = {}, {}
    expect_files = {f"th{th}.json" for th in THRESHOLDS}
    require({p.name for p in (work/"maps").glob("*.json")} == expect_files, "MAPS PENDING")
    for th in THRESHOLDS:
        cond = f"th{th}"
        path = work/"maps"/(cond+".json")
        doc = read(path)
        require((doc["threshold"],doc["pair"],doc["steps"],doc["layers"]) == (th,pair,n,layers), (path, "identity"))
        require(doc["always_compute_steps"] == [0] and doc["max_consecutive_reuse"] is None, (path, "guards"))
        require(doc["profile_episodes"] == source_list, (path, "source digests"))
        actual = {(r["step"],r["layer"],r["branch"]):r for r in doc["cells"]}
        require(len(actual) == len(doc["cells"]) == n*layers*2, (path, "full decision table"))
        actual_plan = []
        for layer, br in product(range(layers), range(2)):
            last = 0
            for k in range(n):
                key = k,layer,BRANCHES[br]
                cell = actual[key]
                v = q10[layer,br,pair_index[last,k]] if k else np.nan
                saved = bool(k and np.isfinite(v) and v >= float(th))
                require(cell["compared_step"] == (last if k else None), (path,key,"reference"))
                require(cell["q10"] == (float(v) if np.isfinite(v) else None), (path,key,"q10",v,cell["q10"]))
                require(cell["reuse"] is saved, (path,key,"decision"))
                if saved:
                    actual_plan.append(list(key))
                else:
                    last = k
                require(cell["source_step"] == last, (path,key,"cached source"))
        require(doc["plan"] == sorted(actual_plan), (path,"execution plan"))
        hashes[cond] = sha(path)
        counts[cond] = len(actual_plan)
    anchors = {}
    rgb_mismatches, excluded = Counter(), Counter()
    for cond, map_hash in hashes.items():
        evals = {p.stem:p for p in (work/"eval"/cond).glob("*.json")}
        require(set(evals) <= evaluations.keys(), (cond, "extra episode IDs"))
        if require_eval:
            require(set(evals) == evaluations.keys(), (cond, "EVAL PENDING", len(evals)))
        for name,path in evals.items():
            row = read(path)
            require(validate_episode(row, evaluations[name], cond, n, map_hash) in runtimes, (name, "different runtime"))
            if cond == "dense":
                anchors[name] = row
            elif name in anchors:
                require((row["initial_state"],row["instruction"]) ==
                        (anchors[name]["initial_state"],anchors[name]["instruction"]), (cond,name, "reset mismatch"))
                rgb_mismatches[cond] += row["initial_observation"] != anchors[name]["initial_observation"]
            excluded[cond] += row["latency_include_from"]
        eval_counts[cond] = len(evals)
    return dict(pair=pair, profile_episodes=len(matrices), raw_calls=sum(len(v) for v in matrices),
                raw_rows=sum(v.size for v in matrices), invalid_q10_pairs=int(np.isnan(q10).sum()),
                reuse_cells=counts, map_sha256=hashes, eval_records=eval_counts,
                excluded_initial_timings=dict(excluded), observation_hash_mismatches=dict(rgb_mismatches))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("pairs", nargs="*", choices=tuple(MODELS), default=None)
    args.add_argument("--require-eval", action="store_true")
    options = args.parse_args()
    for pair in options.pairs or MODELS:
        print(json.dumps(audit(pair, options.require_eval), indent=2))
