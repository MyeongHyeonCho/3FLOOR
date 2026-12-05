"""Check original CUDA-event samples and stage the twelve-condition transformer comparison."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


OLD_DIGEST_SHA256 = "b0ce54adbf8af64bce386569d4b30f3b8bb0ff2ec17c40fb8f724e222884b3aa"
STEPS = {"pi-libero": 10, "gr00t-libero": 4}
SUMMARY_FILES = {"gr00t-libero": "gr00t-action-dit.csv", "pi-libero": "pi-action-expert.csv"}
REPORT_FILES = {"summary.csv", "by_step.csv", "gr00t-action-dit.csv", "pi-action-expert.csv", "report.ko.md"}
REPORT_FILES.update(f"figures/{pair}.{ext}" for pair in STEPS for ext in ("png", "pdf"))
IDENTITY = ("episode_id", "suite", "task", "init", "noise_seed", "initial_observation_sha256", "action_sha256")
ENVIRONMENT = ("gpu", "gpu_uuid", "hostname", "torch_version", "cuda_version", "matmul_precision")
COMPARED = ("pair", "condition", "map_sha256", "steps", "input_manifest_sha256", "reused_cells_per_call",
            "batch_size", "warmups", "n", *ENVIRONMENT)


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def require(passed, detail):
    if not passed:
        raise ValueError(str(detail))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def percentile90(values):
    values = sorted(values)
    pos = (len(values)-1)*0.9
    lo = int(pos)
    return values[lo] + (pos-lo)*(values[math.ceil(pos)]-values[lo])


def equal(x, y):
    return math.isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-9)


def get_old_index(results):
    path = results/"historical_component_sha256.json"
    data = path.read_bytes()
    require(checksum(data) == OLD_DIGEST_SHA256, path)
    return json.loads(data)


def summarize(raw, pair, mode, policy):
    data = json.loads(raw)
    require(all(data[k] == policy[k] for k in COMPARED), (pair, mode, "hardware or E2E reference identity"))
    require((data["pair"], data["condition"], data["n"], data["batch_size"], data["warmups"], data["steps"],
             data["verified_matching_action_hashes"]) == (pair, mode, 130, 1, 3, STEPS[pair], 130), (pair,mode))
    require(data["timing_boundary"] and "same-stream CUDA event" in data["measurement"], (pair,mode,"boundary"))
    times, step_times = [], [[] for _ in range(STEPS[pair])]
    indices = {row["episode_id"]:row for row in policy["samples"]}
    require(len(indices)==len(policy["samples"])==len(data["samples"])==130,(pair,mode,"cardinality"))
    observed = set()
    for row in data["samples"]:
        key = row["episode_id"]
        require(key not in observed and key in indices, (pair,mode,key))
        observed.add(key)
        require(all(row[k] == indices[key][k] for k in IDENTITY),(pair,mode,key,"matched policy input/action"))
        steps = row["step_ms"]
        require(len(steps)==STEPS[pair] and all(math.isfinite(v) and v>0 for v in steps) and
                equal(row["component_ms"],sum(steps)),(pair,mode,key,"invalid CUDA step spans"))
        times.append(row["component_ms"])
        for dest,v in zip(step_times,steps,strict=True):
            dest.append(v)
    med, p90 = statistics.median(times), percentile90(times)
    require(equal(med,data["median_ms"]) and equal(p90,data["p90_ms"]),(pair,mode,"summary"))
    summary = {"pair":pair,"condition":mode,"n":len(times), "p50_component_ms":med,"p90_component_ms":p90,
               "prior_p50_full_policy_ms":statistics.median(v["policy_ms"] for v in policy["samples"])}
    per_step = [{"pair":pair,"condition":mode,"step":i,"n":len(t),"p50_step_ms":statistics.median(t),
                 "p90_step_ms":percentile90(t)} for i,t in enumerate(step_times)]
    return summary, per_step, data["timing_boundary"]


def preflight(results, sources):
    index = get_old_index(results)
    checked = 0
    for pair in STEPS:
        for mode, source in sources.items():
            key = f"{pair}/{mode}.json"
            data = (results.parent/"action-dit-latency-5090"/key).read_bytes()
            require(checksum(data) == index[key],key)
            summary, _, _ = summarize(data,pair,mode,json.loads((source/pair/"latency"/(mode+".json")).read_bytes()))
            checked += summary["n"]
    require(len(index) == len(STEPS)*len(sources),"unexpected prior component records")
    return checked


def verify_table(path, expected, keys):
    records = read_csv(path)
    require(len(records) == len(expected),(path, "row count"))
    found = set()
    for row in records:
        key = tuple(int(row[k]) if k=="step" else row[k] for k in keys)
        require(key not in found and key in expected,(path,key))
        found.add(key)
        for k,val in row.items():
            want = expected[key][k]
            require(val==want if isinstance(want,str) else equal(val,want), (path,key,k,val,want))


def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)


def stage_results(results, stage, sources, new, policy_summaries):
    root = results/"component"
    historical = results.parent/"action-dit-latency-5090"
    marker = json.loads((root/"component-complete.json").read_bytes())
    require((marker["status"],marker["measured_calls"],marker["fresh_measured_calls"],
             marker["summary_rows"],marker["by_step_rows"]) == ("complete",3120,1040,24,168),"Component report incomplete")
    require(set(marker["artifacts_sha256"])==REPORT_FILES,"Wrong component artifacts")
    index = get_old_index(results)
    mode_rows, step_rows, boundaries = {}, {}, {}
    e2e = {(r["pair"],r["condition"]):r for r in policy_summaries}
    fingerprints = {}
    for pair in STEPS:
        for mode, source in sources.items():
            key = f"{pair}/{mode}.json"
            raw = ((root if mode in new else historical)/key).read_bytes()
            digest = checksum(raw)
            require(digest == marker["raw_sha256"][key], (key,"component final report hash"))
            if mode not in new:
                require(digest == index[key],(key,"captured prior data changed"))
            policy = json.loads((source/pair/"latency"/(mode+".json")).read_bytes())
            row, steps, boundary = summarize(raw,pair,mode,policy)
            if pair in boundaries:
                require(boundary==boundaries[pair],(pair,mode,"component measurement boundary changed"))
            else:
                boundaries[pair] = boundary
            ref_median = row["p50_component_ms"] if mode=="dense" else mode_rows[pair,"dense"]["p50_component_ms"]
            row["p50_speedup_vs_dense"] = ref_median/row["p50_component_ms"]
            require(equal(row["prior_p50_full_policy_ms"],e2e[pair,mode]["median_ms"]),(key,"E2E comparison value"))
            mode_rows[pair,mode] = row
            step_rows.update({(pair,mode,r["step"]):r for r in steps})
            fingerprints[key] = digest
            save(stage/"component"/key,raw)
    require(fingerprints==marker["raw_sha256"],"unexpected component raw records")
    verify_table(root/"summary.csv",mode_rows,("pair","condition"))
    verify_table(root/"by_step.csv",step_rows,("pair","condition","step"))
    for pair,name in SUMMARY_FILES.items():
        require("prior_p50_full_policy_ms" not in read_csv(root/name)[0], (name,"component-only CSV"))
        verify_table(root/name,{k:v for k,v in mode_rows.items() if k[0]==pair},("pair","condition"))
    for name,digest in marker["artifacts_sha256"].items():
        data=(root/name).read_bytes()
        require(checksum(data)==digest,name)
        if name.endswith(".pdf"):
            require(data.startswith(b"%PDF"),name)
        elif name.endswith(".png"):
            require(data.startswith(b"\x89PNG\r\n\x1a\n"),name)
        save(stage/"component"/name,data)
    save(stage/"component/component-complete.json", (root/"component-complete.json").read_bytes())
    repro = stage/"reproduction/th-cosine-5090-084-078/component"
    for name in ("build_report.py", "measure_component.py"):
        save(repro/name,(root/name).read_bytes())
    save(stage/"reproduction/action-dit-latency-5090/measure_component.py", (historical/"measure_component.py").read_bytes())
    return {"total_recorded_calls":3120,"new_recorded_calls":1040,"historical_recorded_calls":2080,
            "calls_per_pair_condition":130,"new_thresholds":list(new),
            "component_timing_boundary":boundaries,
            "historical_component_sha256_index":"provenance/historical_component_sha256.json",
            "raw_sha256":fingerprints,"verifier":"component/component-complete.json"}
