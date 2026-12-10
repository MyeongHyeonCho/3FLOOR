"""exp5 report for one pair: summary.csv / paired_success.csv / by_task.csv (+ conformance.json).

  python report.py --pair pi-libero --eval work/pi05/eval --out results/pi-libero --conds dense ditpa_d40 ditpa_d20
                   [--conf work/pi05/conf] [--partial]

Pairing: every condition is paired with the dense episode of the same id that ran in the same worker process (episode-
major units), i.e. the same GPU; pairs whose GPU uuid or initial-state hash differ are counted and reported.
McNemar: exact two-sided binomial test on the discordant pairs (gained vs lost). Latency columns are left empty.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def ep_key(rec):
    j = rec.get("job") or rec
    suite = j.get("suite", "kitchen24")
    sub = j.get("init", j.get("seed"))
    return suite, j["task"], sub


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load(dirpath: Path, cond):
    out = {}
    for f in sorted((dirpath / "out" / cond).glob("*.json")):
        r = json.loads(f.read_text())
        out[ep_key(r)] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--conf", type=Path, nargs="*", default=[])
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    n_units = len(list((a.eval / "units").glob("*.json")))
    data = {c: load(a.eval, c) for c in a.conds}
    dense = data["dense"]
    keys = sorted(set.intersection(*(set(d) for d in data.values())))
    if len(keys) != n_units and not a.partial:
        raise SystemExit(f"{len(keys)}/{n_units} episodes complete for all conditions (use --partial)")
    a.out.mkdir(parents=True, exist_ok=True)
    summary, by_task, paired = [], [], []
    for c in a.conds:
        rows = [data[c][k] for k in keys]
        base = [dense[k] for k in keys]
        gained = sum((not b["success"]) and r["success"] for b, r in zip(base, rows))
        lost = sum(b["success"] and not r["success"] for b, r in zip(base, rows))
        gpu_mis = sum(b["gpu_uuid"] != r["gpu_uuid"] for b, r in zip(base, rows))
        st_mis = sum(b["initial_state"] != r["initial_state"] for b, r in zip(base, rows))
        obs_mis = sum(b["initial_observation"] != r["initial_observation"] for b, r in zip(base, rows))
        gpus = Counter(r["gpu"] for r in rows)
        suites = defaultdict(lambda: [0, 0])
        for k, r in zip(keys, rows):
            suites[k[0]][0] += r["success"]
            suites[k[0]][1] += 1
        reuse = sorted({r.get("reused_cells_per_call", 0) if not isinstance(r.get("reused_cells_per_call"), list)
                        else tuple(r["reused_cells_per_call"]) for r in rows})
        summary.append(dict(
            condition=c, episodes=len(rows), success=sum(r["success"] for r in rows),
            success_pct=100 * sum(r["success"] for r in rows) / len(rows), gained=gained, lost=lost,
            mcnemar_exact_p=mcnemar_exact(gained, lost) if c != "dense" else "",
            **{f"{s}_success": f"{v[0]}/{v[1]}" for s, v in sorted(suites.items())},
            initial_state_hash_mismatches=st_mis, initial_observation_hash_mismatches=obs_mis,
            gpu_mismatched_pairs=gpu_mis, timed_calls="", median_ms="", p90_ms="", speedup_vs_dense="",
            reuse_cells=str(reuse[0] if len(reuse) == 1 else reuse).replace("(", "").replace(",)", "").replace(")", ""),
            gpu=" / ".join(f"{g} x{n}" for g, n in gpus.most_common())))
        tasks = defaultdict(list)
        for k, r in zip(keys, rows):
            tasks[(k[0], k[1])].append(r)
        for (s, t), rs in sorted(tasks.items(), key=lambda x: (x[0][0], str(x[0][1]))):
            by_task.append(dict(condition=c, suite=s, task=t, episodes=len(rs), success=sum(r["success"] for r in rs),
                                timed_calls="", median_ms="", p90_ms=""))
    for k in keys:
        row = dict(suite=k[0], task=k[1], init_or_seed=k[2], gpu=dense[k]["gpu"])
        for c in a.conds:
            row[c] = int(data[c][k]["success"])
        row["initial_state_equal"] = int(all(data[c][k]["initial_state"] == dense[k]["initial_state"] for c in a.conds))
        paired.append(row)
    model = {"pi-libero": "π0.5", "gr00t-libero": "GR00T N1.6", "gr00t-robocasa": "GR00T N1.6",
             "xiaomi-robocasa": "Xiaomi-Robotics-1"}.get(a.pair, a.pair)
    psum = [dict(model=model, condition=r["condition"], n=r["episodes"], gained=r["gained"], lost=r["lost"],
                 delta_percentage_points=100 * (r["gained"] - r["lost"]) / r["episodes"],
                 mcnemar_exact_two_sided=mcnemar_exact(r["gained"], r["lost"])) for r in summary]
    for name, recs in (("summary.csv", summary), ("by_task.csv", by_task), ("paired_success.csv", psum),
                       ("paired_episodes.csv", paired)):
        with (a.out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, list(recs[0]))
            w.writeheader()
            w.writerows(recs)
    out = {"pair": a.pair, "episodes": len(keys), "units": n_units, "summary": summary}
    if a.conf:
        conf = []
        for c, cdir in [(c, d) for d in a.conf for c in a.conds]:
            ser = load(cdir, c)
            for k, r in ser.items():
                p = data[c].get(k)
                if p is None:
                    continue
                conf.append(dict(condition=c, episode=list(k), serial_dir=cdir.name, serial_gpu=r["gpu"], parallel_gpu=p["gpu"],
                                 same_gpu=r["gpu_uuid"] == p["gpu_uuid"],
                                 initial_observation_equal=r["initial_observation"] == p["initial_observation"],
                                 success_equal=r["success"] == p["success"],
                                 action_trace_equal=r["action_trace_sha256"] == p["action_trace_sha256"]))
        out["conformance"] = conf
        (a.out / "conformance.json").write_text(json.dumps(conf, indent=1))
    (a.out / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
