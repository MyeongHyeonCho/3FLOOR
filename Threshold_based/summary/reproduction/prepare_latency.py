"""Extract P50 latency datasets from the pinned Git sources and verified Thor rerun."""
import argparse
import csv
from hashlib import sha256
import io
import json
from math import isclose, isfinite
from pathlib import Path
import subprocess


REVISION = "5856edde89032a9edafedc272d8c5619074f6775"
RTX = "Threshold_based/5090/additional_th084_th078"
THOR_LIBERO = "Threshold_based/5090/thor_latency_libero"
THOR_ROBOCASA = "Threshold_based/5090/thor_latency_robocasa24"
PAIRS = {
    "pi-libero": (12, 10),
    "gr00t-libero": (12, 4),
    "gr00t-robocasa": (10, 4),
    "xiaomi-robocasa": (12, 5),
}


def read_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def split(data, pair):
    return [row for row in read_rows(data) if row["pair"] == pair]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def p50_row(row, e2e, action, n_e2e, n_action, cells, *, vlm=""):
    return dict(condition=row["condition"], samples_e2e=int(n_e2e), samples_action=int(n_action),
                reuse_cells=int(cells), e2e_p50_ms=float(e2e), action_p50_ms=float(action),
                vlm_p50_ms=vlm)


def check_and_write(out, timing, step_rows, conditions, steps, *, pair, dataset):
    modes = [row["condition"] for row in timing]
    expected = ["dense", *sorted(set(modes)-{"dense"}, reverse=True)]
    if modes != expected or len(modes) != conditions or timing[0]["reuse_cells"] != 0:
        raise ValueError(f"{pair}/{dataset}: incorrect threshold coverage or order")
    for row in timing:
        for metric in ("e2e", "action"):
            value = row[f"{metric}_p50_ms"]
            if not (isfinite(value) and value > 0 and row[f"samples_{metric}"] > 0):
                raise ValueError(f"{pair}/{dataset}: invalid latency row {row}")
            row[f"{metric}_p50_speedup_vs_dense"] = timing[0][f"{metric}_p50_ms"] / value
    expected_steps = {(mode, step) for mode in modes for step in range(steps)}
    keys = {(row["condition"], row["step"]) for row in step_rows}
    if (keys != expected_steps or len(step_rows) != len(expected_steps)
            or any(not (isfinite(row["step_p50_ms"]) and row["step_p50_ms"] > 0) for row in step_rows)):
        raise ValueError(f"{pair}/{dataset}: invalid Action step rows")
    step_lookup = {(row["condition"], row["step"]): row for row in step_rows}
    for row in timing:
        for step in range(steps):
            if step_lookup[row["condition"], step]["samples"] != row["samples_action"]:
                raise ValueError(f"{pair}/{dataset}: mismatched Action step sample count")
    write_csv(out / f"latency_{dataset}.csv", timing)
    write_csv(out / f"action_steps_{dataset}.csv", [step_lookup[mode, step] for mode in modes for step in range(steps)])


def fixed_inputs(run, samples, sources):
    checked = json.loads((run / "verification-latency.json").read_text(encoding="utf-8"))
    if checked["counts"] != {"plain": samples, "profiled": samples}:
        raise ValueError(f"Incomplete fixed-clock replay: {run}")
    for name in ("summary.csv", "component_by_step.csv", "verification-latency.json", "clock-verification.json"):
        sources[f"{run.name}/{name}"] = dict(sha256=sha256((run / name).read_bytes()).hexdigest())
    return (run / "summary.csv").read_bytes(), (run / "component_by_step.csv").read_bytes()


def prepare(repo, revision, fixed, libero_fixed, destination):
    sources = {}

    def read_git(path):
        data = subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"])
        sources[path] = dict(commit=revision, sha256=sha256(data).hexdigest())
        return data

    rtx_e2e = read_git(f"{RTX}/summary.csv")
    rtx_action = read_git(f"{RTX}/component/summary.csv")
    rtx_steps = read_git(f"{RTX}/component/by_step.csv")
    libero_timing, libero_steps = fixed_inputs(libero_fixed, 936, sources)
    robocasa_timing, robocasa_steps = fixed_inputs(fixed, 1584, sources)

    for pair, (conditions, steps) in PAIRS.items():
        out = destination / pair / "data"
        out.mkdir(parents=True, exist_ok=True)
        if pair.endswith("-libero"):
            action = {r["condition"]: r for r in split(rtx_action, pair)}
            policy = split(rtx_e2e, pair)
            if len(action) != conditions or any(not isclose(float(r["median_ms"]),
                float(action[r["condition"]]["prior_p50_full_policy_ms"])) for r in policy):
                raise ValueError(f"{pair}: RTX 5090 E2E and Action cohorts differ")
            normalized = [p50_row(r, r["median_ms"], action[r["condition"]]["p50_component_ms"],
                                  r["timed_calls"], action[r["condition"]]["n"], r["reuse_cells"]) for r in policy]
            n_steps = [dict(condition=r["condition"], step=int(r["step"]), samples=int(r["n"]),
                            step_p50_ms=float(r["p50_step_ms"])) for r in split(rtx_steps, pair)]
            check_and_write(out, normalized, n_steps, conditions, steps, pair=pair, dataset="rtx5090")
            thor_rows, thor_steps, expected_n = split(libero_timing, pair), split(libero_steps, pair), 39
            old_summary_path = f"{THOR_LIBERO}/models/{pair}/summary/summary.csv"
            old_reuse_key = "reused_cells"
        else:
            thor_rows, thor_steps, expected_n = split(robocasa_timing, pair), split(robocasa_steps, pair), 72
            old_summary_path = f"{THOR_ROBOCASA}/models/{pair}/summary/summary.csv"
            old_reuse_key = "reuse_cells"
        published = split(read_git(old_summary_path), pair)
        if ({r["condition"]: int(r[old_reuse_key]) for r in published}
                != {r["condition"]: int(r["reused_cells"]) for r in thor_rows}):
            raise ValueError(f"{pair}: fixed replay does not match the published reuse map counts")
        if any(int(r["n_samples"]) != expected_n for r in thor_rows):
            raise ValueError(f"{pair}: wrong fixed-clock sample count")
        normalized = [p50_row(r, r["e2e_p50_ms"], r["dit_p50_ms"], r["n_samples"], r["n_samples"],
                              r["reused_cells"], vlm=float(r["vlm_p50_ms"])) for r in thor_rows]
        n_steps = [dict(condition=r["condition"], step=int(r["step"]), samples=int(r["n_samples"]),
                        step_p50_ms=float(r["p50_ms"])) for r in thor_steps]
        check_and_write(out, normalized, n_steps, conditions, steps, pair=pair, dataset="thor")
        print(f"{pair}: {conditions} timing conditions per hardware, {steps} native steps")

    (destination / "latency-sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--fixed-run", required=True, type=Path)
    parser.add_argument("--libero-fixed-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    prepare(args.repo, args.revision, args.fixed_run, args.libero_fixed_run, args.out)
