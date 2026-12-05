"""CPU-only independent validation of the two lower LIBERO cosine thresholds."""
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
THRESHOLDS = ("0.84", "0.82", "0.80", "0.78")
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


ORIGINAL = BASE.parent / "th-cosine-native-results"
# SHA-256 values were recorded when the original 26-episode profiles were first audited.
ANCHORS = {
    "pi-libero": "0dda6385e644e17be700ee16277377e419a10221e9610bc48bc73f5a0dba5241",
    "gr00t-libero": "cda79fe8c484729833cd2e74dd5b1c3be3eb0d1c31ba0ce58ce27f007290aabb",
}
INPUT_SHA = "8a7931b24d2021c8367449cbf8b11a9e9c91b9b57b3428f012dad28b8d635a5f"


def map_audit(pair, final):
    checked = audit(pair, final)
    result = {k: checked[k] for k in (
        "profile_episodes","raw_calls","raw_rows","invalid_q10_pairs","reuse_cells","map_sha256")}
    anchor_path = ORIGINAL/pair/"maps"/"th0.98.json"
    require(sha(anchor_path) == ANCHORS[pair], ("historical map anchor", pair))
    anchors = read(anchor_path)["profile_episodes"]
    result["original_th0.98_sha256"] = ANCHORS[pair]
    result["profile_manifest_sha256"] = hashlib.sha256(json.dumps(
        anchors, sort_keys=True, separators=(",",":")).encode()).hexdigest()
    result["threshold_maps"] = {}
    for th in THRESHOLDS:
        condition = f"th{th}"
        data = read(BASE/pair/"maps"/f"{condition}.json")
        require(data["profile_episodes"] == anchors, (condition, "changed original profiles"))
        entry = {"all_cells":len(data["cells"]), "reuse_cells":len(data["plan"]), "by_branch":{},
                 "max_consecutive":max(c["step"]-c["source_step"] for c in data["cells"]),
                 "map_sha256":checked["map_sha256"][condition]}
        for branch in BRANCHES:
            entry["by_branch"][branch] = sum(c["reuse"] for c in data["cells"] if c["branch"] == branch)
        result["threshold_maps"][condition] = entry
    return result


def input_cohort(pair, work, jobs):
    files = {p.stem:p for p in (work/"latency_inputs").glob("*.npz")}
    require(set(files) == set(jobs), "Expected all 130 real baseline input files")
    inputs = {}
    manifest = []
    for name,job in jobs.items():
        dense = read(work/"eval"/"dense"/f"{name}.json")
        with np.load(files[name],allow_pickle=False) as data:
            h = hashlib.sha256()
            for k in ("pos","quat","gripper","image","wrist"):
                h.update(data[k].tobytes())
            prompt = data["prompt"].item()
            if isinstance(prompt,bytes):
                prompt = prompt.decode()
            seed = int(data["noise_seed"].item())
        digest = h.hexdigest()
        require((digest,prompt,seed) ==
                (dense["initial_observation"],dense["instruction"],job["seed"]*1000), (pair,name,"input"))
        inputs[name] = (digest,seed)
        manifest.append([name,digest,prompt,seed])
    digest = hashlib.sha256(json.dumps(manifest,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    require(digest == INPUT_SHA, (pair, "original dense input cohort changed"))
    return inputs,digest


def final_audit(pair, maps):
    work = BASE/pair
    jobs = expected_jobs(False)
    cohort,manifest_sha = input_cohort(pair,work,jobs)
    dense = {name:read(work/"eval"/"dense"/f"{name}.json") for name in jobs}
    expected_runtime = tuple(dense[next(iter(jobs))][k] for k in ("hostname","gpu","gpu_uuid","torch_version","cuda_version"))
    result = {"input_manifest_sha256":manifest_sha,"per_arm":{}}
    for cond in ("dense", *(f"th{x}" for x in THRESHOLDS)):
        record = read(work/"latency"/f"{cond}.json")
        require(tuple(record[k] for k in ("hostname","gpu","gpu_uuid","torch_version","cuda_version")) == expected_runtime,
                (pair,cond,"GPU or environment"))
        require((record["pair"],record["condition"],record["steps"],record["input_manifest_sha256"],record["map_sha256"],
                 record["n"],record["batch_size"],record["warmups"],record["warmup_case"],record["reused_cells_per_call"]) ==
                (pair,cond,MODELS[pair][0],manifest_sha,maps["map_sha256"][cond],130,1,3,next(iter(jobs)),
                 maps["reuse_cells"].get(cond,0)), (pair,cond,"timing protocol"))
        require(record["pi_stock_empty_bitwise_verified"] == (pair == "pi-libero"), (pair,cond,"stock parity"))
        sample = {r["episode_id"]:r for r in record["samples"]}
        require(len(record["samples"]) == len(sample) == len(jobs) and set(sample) == set(jobs),
                (pair,cond,"timing cardinality"))
        success = gain = loss = same_rgb = first_action_matches = 0
        times = []
        for name,job in jobs.items():
            dense_row = dense[name]
            row = read(work/"eval"/cond/f"{name}.json")
            r = sample[name]
            require((r["suite"],r["task"],r["init"],r["initial_observation_sha256"],r["noise_seed"]) ==
                    (job["suite"],job["task"],job["init"],*cohort[name]), (pair,cond,name,"timing pair"))
            require(all(len(h) == 64 and int(h,16) >= 0 for h in
                        (r["action_sha256"],row["first_action_sha256"],row["action_trace_sha256"])),(cond,name,"action digests"))
            require(math.isfinite(r["policy_ms"]) and r["policy_ms"] > 0, (pair,cond,name,"timing"))
            same_input = dense_row["initial_observation"] == row["initial_observation"]
            same_rgb += same_input
            if same_input and row["first_action_sha256"] == r["action_sha256"]:
                first_action_matches += 1
            if same_input:
                require(row["first_action_sha256"] == r["action_sha256"], (pair,cond,name,"fixed-input action replay"))
            times.append(r["policy_ms"])
            success += row["success"]
            gain += row["success"] and not dense_row["success"]
            loss += dense_row["success"] and not row["success"]
        median, p90 = map(float,np.percentile(times,[50,90]))
        require(np.allclose([record["median_ms"],record["p90_ms"]],[median,p90],rtol=0,atol=1e-8),
                (pair,cond,"timing aggregate"))
        result["per_arm"][cond] = dict(episodes=len(jobs),success=success,gained=gain,lost=loss,
                paired_reset_states=len(jobs),identical_initial_observations=same_rgb,
                first_action_replay_matches_on_identical_inputs=first_action_matches,
                timing_samples=len(times),median_ms=median,p90_ms=p90)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--require-eval",action="store_true",help="Require 130 rollouts and 130 isolated timings per arm.")
    ap.add_argument("--output",type=Path,help="Default: audit-extension-maps.json or audit-extension-final.json.")
    args = ap.parse_args()
    result = {"schema":1,"status":"pass","phase":"full" if args.require_eval else "maps","pairs":{}}
    for pair in MODELS:
        maps = map_audit(pair,args.require_eval)
        if args.require_eval:
            maps["evaluation"] = final_audit(pair,maps)
        result["pairs"][pair] = maps
    path = args.output or BASE/("audit-extension-final.json" if args.require_eval else "audit-extension-maps.json")
    path.parent.mkdir(parents=True,exist_ok=True)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile("w",dir=path.parent,delete=False) as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")
        tmp=Path(stream.name)
    tmp.replace(path)
    for key,item in result["pairs"].items():
        print(key,item["profile_episodes"],item["raw_calls"],item["raw_rows"],item["reuse_cells"])
    print(path)


if __name__ == "__main__":
    main()
