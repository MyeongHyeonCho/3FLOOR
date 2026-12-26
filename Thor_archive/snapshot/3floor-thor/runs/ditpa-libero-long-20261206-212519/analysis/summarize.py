"""Audit and plot fixed-clock Dense and DiTPA-style LIBERO-Long E2E timing."""
import argparse
import csv
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
import re
from statistics import median


PAIRS = {
    "pi-libero": (10, 18, 4),
    "gr00t-libero": (4, 32, 2),
}
TASKS = (0, 1, 2, 8, 9)
MODES = ("dense", "ditpa")
REPEATS = WARMUPS = 3
SEED = 20261206
HASH = re.compile(r"[0-9a-f]{64}")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inputs(root):
    path = root / "input-manifest.json"
    records = read(path)
    require([row["task"] for row in records] == list(TASKS), "Unexpected LIBERO-Long tasks")
    for row in records:
        task = row["task"]
        episode = f"libero_10_t{task:02d}_i00"
        seed = 5000 + 100 * task
        require((row["id"], row["suite"], row["init"], row["seed"], row["noise_seed"]) ==
                (episode, "libero_10", 0, seed, seed * 1000), f"Invalid task identity for {episode}")
        require(row["snapshot"] == f"{episode}.npz" and
                digest(root / "latency_inputs" / row["snapshot"]) == row["snapshot_sha256"] and
                HASH.fullmatch(row["initial_observation_sha256"]), f"Invalid input file or hash for {episode}")
    return {row["id"]: row for row in records}, digest(path)


def check_pair(root, pair, settings, reference, manifest, clock_limits):
    steps, layers, skip_count = settings
    skip_steps = list(range(1, skip_count + 1))
    path = root / pair / "replay.json"
    rehearsal = read(path)
    meta = rehearsal["settings"]
    expected = dict(pair=pair, batch_size=1, steps=steps, layers=layers, skipped_step_indices=skip_steps,
                    anchor_step=0, reused_branches_per_call=2 * layers * skip_count, repeats=REPEATS,
                    warmups_per_condition=WARMUPS, input_manifest_sha256=manifest, clock_limits=clock_limits)
    require(all(meta[k] == v for k, v in expected.items()), f"Invalid replay settings in {path}")
    plan = [[step, layer, branch] for step in skip_steps for layer in range(layers)
            for branch in ("attn", "mlp")]
    require(rehearsal["reuse_plan"] == plan, f"Invalid DiTPA-style branch schedule in {path}")
    audit = rehearsal["branch_audit"]
    require(set(audit) == set(MODES), f"Missing branch audit in {path}")
    for mode in MODES:
        if pair == "pi-libero":
            selected = skip_steps if mode == "ditpa" else ()
            fresh = [[0, 0] if step in selected else [layers, layers] for step in range(steps)]
            require(audit[mode]["fresh_attention_mlp_calls_by_step"] == fresh, f"π0.5 branch audit failure: {mode}")
        else:
            count = 2 * layers * skip_count if mode == "ditpa" else 0
            require(audit[mode]["checked_branches_per_call"] == count, f"GR00T branch audit failure: {mode}")
    keys = []
    for repeat in range(REPEATS):
        order = list(reference)
        Random(SEED + repeat).shuffle(order)
        for idx, episode in enumerate(order):
            modes = MODES if (repeat * len(reference) + idx) % 2 == 0 else MODES[::-1]
            keys.extend((episode, repeat + 1, mode, position) for position, mode in enumerate(modes))
    samples = rehearsal["samples"]
    seen_keys = [(row["episode_id"], row["repeat"], row["condition"], row["condition_position"])
                 for row in samples]
    require(seen_keys == keys, f"Incomplete or unbalanced replay order in {path}")
    observed, last_end = {}, 0
    dense_checks = 0
    for row in samples:
        episode, mode = row["episode_id"], row["condition"]
        original = reference[episode]
        start, end = row["started_ns"], row["stopped_ns"]
        require(isfinite(row["e2e_ms"]) and last_end <= start < end and
                isclose(row["e2e_ms"], (end - start) / 1e6, rel_tol=1e-10),
                f"Invalid clock interval for {pair}/{episode}/{mode}")
        last_end = end
        require(all(row[k] == original[k] for k in ("task", "init", "noise_seed", "snapshot_sha256",
                                                    "initial_observation_sha256")),
                f"Input identity mismatch for {pair}/{episode}/{mode}")
        action = row["action_sha256"]
        require(HASH.fullmatch(action) and observed.setdefault((episode, mode), action) == action,
                f"Unstable action across repeats for {pair}/{episode}/{mode}")
        prior = original["original_dense_action_sha256"].get(pair) if mode == "dense" else None
        require(row["original_dense_action_verified"] == bool(prior) and (not prior or action == prior),
                f"Original Dense action audit failure for {pair}/{episode}")
        dense_checks += bool(prior)
    changed_tasks = [reference[episode]["task"] for episode in reference
                     if observed[episode, "dense"] != observed[episode, "ditpa"]]
    return samples, dict(settings=meta, branch_audit=audit, measured_calls=len(samples),
                         dense_original_hash_matches=dense_checks, tasks_with_different_actions=changed_tasks)


def check_clocks(out):
    logged = out / "logs"
    start = read(logged / "clock-limits-start.json")
    end = read(logged / "clock-limits-end.json")
    require(start == end and {"gpc_hz", "emc_hz"}.issubset(start) and
            any(name.endswith("_khz") for name in start) and
            all(item["min"] == item["max"] > 0 for item in start.values()),
            "Measurement did not retain fixed GPU, EMC, and CPU clock limits")
    with (logged / "clocks.csv").open(newline="", encoding="utf-8") as stream:
        records = csv.DictReader(stream)
        require(set(records.fieldnames or ()) == {"started_ns", "stopped_ns", *start}, "Invalid clock log columns")
        telemetry = [{k: int(v) for k, v in row.items()} for row in records]
    require(telemetry and all(row["started_ns"] < row["stopped_ns"] for row in telemetry) and
            all(before["stopped_ns"] <= after["started_ns"] for before, after in zip(telemetry, telemetry[1:])),
            "Empty or nonmonotonic clock log")
    values = {name: dict(target=limit["max"], observed=sorted({row[name] for row in telemetry}),
                         non_target_samples=sum(row[name] != limit["max"] for row in telemetry))
              for name, limit in start.items()}
    return start, telemetry, values


def draw(root, path, summary):
    spec = spec_from_file_location("ditpa_coco_style", path)
    style = module_from_spec(spec)
    spec.loader.exec_module(style)
    style.RECORDS.clear()
    for pair, (_, _, skip_count) in PAIRS.items():
        selected = [row for row in summary if row["pair"] == pair]
        fig, (left, right) = style.layout(2, left=.06, right=.977, gap=.08, bottom=.25, top=.89)
        labels = ["Dense", f"DiTPA-style (skip {skip_count})"]
        x = range(len(labels))
        for ax, field in ((left, "e2e_p50_ms"), (right, "speedup_vs_dense")):
            vals = [row[field] for row in selected]
            style.axis(ax)
            ax.set_xticks(x, labels)
            ax.set_xlim(-.55, len(labels) - .45)
            ax.bar(x, vals, width=.74, color=style.BLACK, edgecolor=style.BLACK, linewidth=.40, zorder=3)
            style.ticks(ax, style.nice_ticks(0, max(vals) * 1.02, zero=True))
        left.set_ylabel("Policy latency (ms)")
        right.set_ylabel("P50 speedup (×)")
        style.reference(right, 1)
        style.caption(left, "(a) End-to-end policy call")
        style.caption(right, "(b) Speedup relative to dense")
        style.save(fig, root / "figures" / pair / "03_policy_latency")
    style.write_report(root / "figures" / "coco-validation.json")


def main(out, style):
    reference, manifest = inputs(out)
    limits, telemetry, frequencies = check_clocks(out)
    records, checks, summary, paired = {}, {}, [], []
    for pair, settings in PAIRS.items():
        rows, audit = check_pair(out, pair, settings, reference, manifest, limits)
        records[pair], checks[pair] = rows, audit
        times = {mode: [row["e2e_ms"] for row in rows if row["condition"] == mode] for mode in MODES}
        dense = median(times["dense"])
        steps, layers, skip_count = settings
        for mode in MODES:
            values = times[mode]
            p50 = median(values)
            skipped = skip_count if mode == "ditpa" else 0
            summary.append(dict(pair=pair, condition=mode, task_count=len(reference), repeats=REPEATS,
                                samples=len(values), active_gpu_clocks_verified=True, native_steps=steps,
                                reused_step_count=skipped, fresh_branches_per_call=(steps - skipped) * layers * 2,
                                reused_branches_per_call=skipped * layers * 2, e2e_p50_ms=p50,
                                speedup_vs_dense=dense / p50))
        indexed = {(row["episode_id"], row["repeat"], row["condition"]): row for row in rows}
        for episode, original in reference.items():
            aligned = [{m: indexed[episode, repeat, m]["e2e_ms"] for m in MODES}
                       for repeat in range(1, REPEATS + 1)]
            dense_p50 = median(point["dense"] for point in aligned)
            ditpa_p50 = median(point["ditpa"] for point in aligned)
            paired.append(dict(pair=pair, task=original["task"], episode_id=episode, observations=REPEATS,
                               dense_e2e_p50_ms=dense_p50, ditpa_e2e_p50_ms=ditpa_p50,
                               paired_median_delta_ms=median(p["ditpa"] - p["dense"] for p in aligned),
                               p50_speedup_vs_dense=dense_p50 / ditpa_p50))
    timed = [row for rows in records.values() for row in rows]
    def overlapping(sample):
        return [row for row in telemetry if sample["started_ns"] < row["stopped_ns"]
                and row["started_ns"] < sample["stopped_ns"]]
    covered = sum(bool(overlapping(sample)) for sample in timed)
    require(covered > 0, "Clock log does not overlap measured calls")
    off_target = sum(any(any(row[name] != limits[name]["max"] for name in limits)
                         for row in overlapping(sample)) for sample in timed)
    require(off_target == 0, f"Clock rate differed from limits in {off_target} measured calls")
    draw(out, style, summary)
    write_rows(out / "summary.csv", summary)
    write_rows(out / "paired_task_latency.csv", paired)
    report = dict(verified=True, suite="LIBERO-Long (libero_10)", tasks=list(TASKS), init=0,
                  measured_policy_calls=len(timed), input_manifest_sha256=manifest, models=checks,
                  clock_limits=limits, clock_telemetry_rows=len(telemetry), clock_frequencies=frequencies,
                  calls_overlapping_clock_samples=covered, calls_with_off_target_clocks=off_target)
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(f"{row['pair']} {row['condition']}: {row['samples']} calls, "
              f"E2E P50 {row['e2e_p50_ms']:.3f} ms, {row['speedup_vs_dense']:.3f}×")
    print(f"Verified {len(timed)} timed calls and {covered} calls overlapping clock samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--style", type=Path, required=True)
    args = parser.parse_args()
    main(args.out, args.style)
