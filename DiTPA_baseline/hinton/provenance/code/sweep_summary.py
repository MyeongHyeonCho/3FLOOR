"""exp5 sweep summary: success vs reusable-step count n for every pair, and the dense-rerun noise floor.

  python3 sweep_summary.py

Inputs: maps/<pair>/ditpa_fit_<pair>.json (all n), results/<pair>/summary.csv (C: dense + the first two maps),
results/<pair>/sweep/summary.csv (sweep: fresh dense + the other maps, same episodes, episode-major units).
Every condition is paired with the dense of its own run (same process / GPU). The sweep dense is also compared with the
C dense of the same episode where both ran on the same GPU (dense vs dense: run-to-run noise without any reuse).
Outputs: results/<pair>/sweep/curve.csv, results/<pair>/sweep/dense_rerun.json, results/sweep_curve.csv.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from report import ep_key, mcnemar_exact

HERE = Path(__file__).resolve().parent
PAIRS = {"pi-libero": ("π0.5", "LIBERO", HERE / "work/pi05", 10), "gr00t-libero": ("GR00T N1.6", "LIBERO", HERE / "work/gr00t-libero", 4),
         "gr00t-robocasa": ("GR00T N1.6", "RoboCasa Kitchen 24", HERE / "work/gr00t-robocasa", 4),
         "xiaomi-robocasa": ("Xiaomi-Robotics-1", "RoboCasa Kitchen 24", HERE / "work/xiaomi-robocasa", 5)}


def rows(p: Path):
    return {r["condition"]: r for r in csv.DictReader(p.open())} if p.exists() else {}


def load(d: Path):
    out = {}
    for f in sorted(d.glob("*.json")):
        r = json.loads(f.read_text())
        out[ep_key(r)] = r
    return out


def main():
    allrows, lines = [], []
    for pair, (model, bench, work, steps) in PAIRS.items():
        fit = json.loads((HERE / "maps" / pair / f"ditpa_fit_{pair}.json").read_text())
        c_rows = rows(HERE / "results" / pair / "summary.csv")
        s_rows = rows(HERE / "results" / pair / "sweep" / "summary.csv")
        if not s_rows:
            lines.append(f"{pair}: sweep not finished")
            continue
        curve = []
        for src, rr in (("C", c_rows), ("sweep", s_rows)):
            d = rr["dense"]
            curve.append(dict(pair=pair, model=model, benchmark=bench, n=0, condition="dense", source=src, chosen_steps="",
                              saturated="", reused_cells=0, saved_nominal="", success=int(d["success"]),
                              episodes=int(d["episodes"]), paired_dense_success="", gained="", lost="", mcnemar_exact_p="",
                              initial_state_hash_mismatches="", gpu=d["gpu"]))
        for cond, m in sorted(fit["maps"].items(), key=lambda kv: kv[1]["reused_cells"]):
            src, rr = ("C", c_rows) if cond in c_rows else ("sweep", s_rows)
            r = rr.get(cond)
            if r is None:
                continue
            curve.append(dict(pair=pair, model=model, benchmark=bench, n=len(m["chosen_steps"]), condition=cond, source=src,
                              chosen_steps=" ".join(map(str, m["chosen_steps"])), saturated=int(bool(m.get("saturated"))),
                              reused_cells=m["reused_cells"],
                              saved_nominal=m.get("saved_fraction_nominal", ""), success=int(r["success"]),
                              episodes=int(r["episodes"]), paired_dense_success=int(rr["dense"]["success"]),
                              gained=int(r["gained"]), lost=int(r["lost"]), mcnemar_exact_p=float(r["mcnemar_exact_p"]),
                              initial_state_hash_mismatches=int(r["initial_state_hash_mismatches"]), gpu=r["gpu"]))
        out = HERE / "results" / pair / "sweep"
        with (out / "curve.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, list(curve[0]))
            wr.writeheader()
            wr.writerows(curve)
        allrows += curve
        # dense vs dense (C run vs sweep run)
        old, new = load(work / "eval/out/dense"), load(work / "sweep/out/dense")
        keys = sorted(set(old) & set(new))
        same = [k for k in keys if old[k]["gpu_uuid"] == new[k]["gpu_uuid"]]
        def cmp(ks):
            g = sum((not old[k]["success"]) and new[k]["success"] for k in ks)
            l = sum(old[k]["success"] and not new[k]["success"] for k in ks)
            return dict(episodes=len(ks), success_C=sum(old[k]["success"] for k in ks),
                        success_sweep=sum(new[k]["success"] for k in ks), gained=g, lost=l, mcnemar_exact_p=mcnemar_exact(g, l),
                        success_equal=sum(old[k]["success"] == new[k]["success"] for k in ks),
                        initial_state_equal=sum(old[k]["initial_state"] == new[k]["initial_state"] for k in ks),
                        initial_observation_equal=sum(old[k]["initial_observation"] == new[k]["initial_observation"] for k in ks),
                        action_trace_equal=sum(old[k]["action_trace_sha256"] == new[k]["action_trace_sha256"] for k in ks))
        dr = {"pair": pair, "note": "dense of the C run vs dense of the sweep run, same episode; same_gpu = both runs on one GPU",
              "same_gpu": cmp(same), "all": cmp(keys),
              "same_gpu_by_gpu": {g: cmp([k for k in same if new[k]["gpu"] == g]) for g in sorted({new[k]["gpu"] for k in same})}}
        (out / "dense_rerun.json").write_text(json.dumps(dr, indent=1, ensure_ascii=False))
        sg = dr["same_gpu"]
        lines.append(f"{pair}: " + ", ".join(f"n{r['n']}{'s' if r['saturated'] else ''} {r['success']}/{r['episodes']}"
                                             for r in curve if r["condition"] != "dense")
                     + f"; dense C {c_rows['dense']['success']} / sweep {s_rows['dense']['success']}"
                     + f"; dense rerun same GPU {sg['episodes']} ep: +{sg['gained']}/-{sg['lost']}, trace equal {sg['action_trace_equal']}")
    if allrows:
        with (HERE / "results" / "sweep_curve.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, list(allrows[0]))
            wr.writeheader()
            wr.writerows(allrows)
    print("\n".join(lines))
    print(" || ".join(lines))


if __name__ == "__main__":
    main()
