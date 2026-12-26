import csv, hashlib, json, math, os
from pathlib import Path

out = Path(os.environ["TH_OUT"])
def load(path):
    return json.loads(path.read_text())

def percentile(values, q):
    ordered = sorted(values)
    rank = q * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (rank - low) * (ordered[high] - ordered[low])

def write_csv(name, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

plan = load(out / "plan.json")
map_index = load(out / "map-index.json")
assert len(map_index) == 22
totals = [0, 0, 0]
summary, by_task, by_step = [], [], []
for pair, spec in plan.items():
    work = out / pair
    expected = {job["id"]: job for job in spec["eval"]}
    assert len(expected) == 13
    modes = ["dense", *[f"th{v}" for v in spec["thresholds"]]]
    assert {p.name for p in (work / "eval").iterdir() if p.is_dir()} == set(modes)
    assert {p.stem for p in (work / "latency_inputs").glob("*.npz")} == set(expected)
    assert {p.stem for p in (work / "latency").glob("*.json")} == set(modes)
    assert {p.stem for p in (out / "component" / pair).glob("*.json")} == set(modes)
    runtime = None
    input_manifest = None
    for mode in modes:
        maps = None if mode == "dense" else map_index[f"{pair}/maps/{mode}.json"]["sha256"]
        if maps is not None:
            assert hashlib.sha256((work / "maps" / f"{mode}.json").read_bytes()).hexdigest() == maps
        files = {p.stem:p for p in (work / "eval" / mode).glob("*.json")}
        assert set(files) == set(expected)
        episodes = {id_:load(file) for id_,file in files.items()}
        for id_, row in episodes.items():
            assert row["job"] == expected[id_] and row["condition"] == mode and row["map_sha256"] == maps
            assert type(row["success"]) is bool
        e2e = load(work / "latency" / f"{mode}.json")
        component = load(out / "component" / pair / f"{mode}.json")
        steps = 10 if pair == "pi-libero" else 4
        runtime_keys = ("hostname", "gpu_uuid", "torch_version", "cuda_version")
        fingerprint = tuple(e2e[key] for key in runtime_keys)
        if mode == "dense":
            runtime = fingerprint
            input_manifest = e2e["input_manifest_sha256"]
            dense_episodes = episodes
        assert fingerprint == runtime
        for obj in (e2e, component):
            assert (obj["pair"], obj["condition"], obj["map_sha256"], obj["steps"]) == (pair, mode, maps, steps)
            assert tuple(obj[key] for key in runtime_keys) == runtime
            assert obj["input_manifest_sha256"] == input_manifest
            assert obj["batch_size"] == 1 and obj["warmups"] == 3
            assert len(obj["samples"]) == 13 and {s["episode_id"] for s in obj["samples"]} == set(expected)
        component_samples = {s["episode_id"]:s for s in component["samples"]}
        prior = {s["episode_id"]:s for s in e2e["samples"]}
        if mode == "dense":
            dense_times = prior
            dense_components = component_samples
        obs_mismatches = 0
        for id_, s in component_samples.items():
            a = prior[id_]
            episode = episodes[id_]
            reference = dense_episodes[id_]
            assert tuple(episode[key] for key in runtime_keys) == runtime
            assert episode["initial_state"] == reference["initial_state"]
            assert episode["instruction"] == reference["instruction"]
            assert a["initial_observation_sha256"] == reference["initial_observation"]
            if episode["initial_observation"] == reference["initial_observation"]:
                assert a["action_sha256"] == episode["first_action_sha256"]
            else:
                obs_mismatches += 1
            for key in ("initial_observation_sha256", "noise_seed", "action_sha256"):
                assert s[key] == a[key]
            assert s["noise_seed"] == expected[id_]["seed"] * 1000
            assert math.isfinite(a["policy_ms"]) and a["policy_ms"] > 0
            assert len(s["step_ms"]) == steps and all(math.isfinite(t) and t > 0 for t in s["step_ms"])
            assert math.isclose(sum(s["step_ms"]), s["component_ms"], rel_tol=0, abs_tol=1e-6)
            job = expected[id_]
            by_task.append(dict(pair=pair, condition=mode, episode_id=id_, suite=job["suite"], task=job["task"],
                                init=job["init"], seed=job["seed"], success=int(episode["success"]),
                                env_steps=episode["steps_env"], policy_calls=episode["calls"],
                                e2e_ms=a["policy_ms"], component_ms=s["component_ms"],
                                e2e_saved_ms=dense_times[id_]["policy_ms"] - a["policy_ms"],
                                component_saved_ms=dense_components[id_]["component_ms"] - s["component_ms"]))
        e2e_values = [v["policy_ms"] for v in prior.values()]
        comp_values = [v["component_ms"] for v in component_samples.values()]
        e2e_p50, comp_p50 = percentile(e2e_values, .5), percentile(comp_values, .5)
        if mode == "dense":
            dense_e2e_p50, dense_comp_p50 = e2e_p50, comp_p50
        summary.append(dict(pair=pair, condition=mode, n=13, success=sum(r["success"] for r in episodes.values()),
                            reused_cells=e2e["reused_cells_per_call"], initial_observation_mismatches=obs_mismatches,
                            e2e_p50_ms=e2e_p50, e2e_p90_ms=percentile(e2e_values, .9),
                            action_p50_ms=comp_p50, action_p90_ms=percentile(comp_values, .9),
                            e2e_speedup_vs_dense=dense_e2e_p50 / e2e_p50,
                            action_speedup_vs_dense=dense_comp_p50 / comp_p50,
                            e2e_reduction_pct=100 * (1 - e2e_p50 / dense_e2e_p50),
                            action_reduction_pct=100 * (1 - comp_p50 / dense_comp_p50)))
        for step in range(steps):
            values = [v["step_ms"][step] for v in component_samples.values()]
            by_step.append(dict(pair=pair, condition=mode, step=step, n=13,
                                p50_ms=percentile(values, .5), p90_ms=percentile(values, .9)))
        totals[0] += len(episodes)
        totals[1] += len(e2e["samples"])
        totals[2] += len(component["samples"])
assert totals == [312, 312, 312], totals
assert (len(summary), len(by_task), len(by_step)) == (24, 312, 168)
write_csv("summary.csv", summary)
write_csv("paired_task_latency.csv", by_task)
write_csv("component_by_step.csv", by_step)
print(f"Verified rollouts={totals[0]}, E2E={totals[1]}, action={totals[2]}")
