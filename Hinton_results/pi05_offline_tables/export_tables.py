"""Export existing pi0.5 offline results to CSV for paper figures (no new runs, CPU only).

Reads results/dse/report.json (stage 6), results/sweep/offline_report.json (stage 5), results/stage9/report.json
(stage 9) and thor_release/maps/*.json; writes results/tables_raw/*.csv.

    python3 export_tables.py [out_dir]
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
MAPS = HERE.parent / "thor_release" / "maps"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "tables_raw"
OUT.mkdir(parents=True, exist_ok=True)


def g(x):
    return "" if x is None else (f"{x:.6g}" if isinstance(x, float) else x)


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([g(r.get(h)) for h in header])
    print(f"{name}: {len(rows)} rows")


# 1. stage 6 DSE: step only / reuse only (N = 10) / mixed frontier, test 140 calls
dse = json.loads((RES / "dse" / "report.json").read_text())
row = {r["name"]: r for r in dse["rows"]}
long = []


def add(method, name, target):
    r = row[name]
    long.append({"method": method, "target": target, "config": name, "N_steps": r["N"], "saving_total": r["saved_total"],
                 "reuse_within_N": r["reuse_within_N"], "reused_cells": r["cells"], "train_median": r["train_median"],
                 "test_median": r["test_median"], "test_mean": r["test_mean"], "test_p90": r["test_p90"]})


for n in range(9, 0, -1):
    add("step_only", f"N{n}_pure", round(1 - n / 10, 3))
for f in dse["frontier"]:
    if f["reuse_only_N10"]:
        add("reuse_only", f["reuse_only_N10"], f["target"])
    add("mixed", f["best"], f["target"])
H = ["method", "target", "config", "N_steps", "saving_total", "reuse_within_N", "reused_cells", "train_median",
     "test_median", "test_mean", "test_p90"]
write("dse_long.csv", H, long)

wide = []
for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    pick = {m: next((r for r in long if r["method"] == m and abs(r["target"] - t) < 1e-9), None)
            for m in ("step_only", "reuse_only", "mixed")}
    d = {"saving_target": t}
    for m, r in pick.items():
        d[f"{m}_config"] = r["config"] if r else None
        d[f"{m}_saving"] = r["saving_total"] if r else None
        d[f"{m}_median"] = r["test_median"] if r else None
        d[f"{m}_p90"] = r["test_p90"] if r else None
    wide.append(d)
write("dse_median_10_90.csv", ["saving_target"] + [f"{m}_{k}" for m in ("step_only", "reuse_only", "mixed")
                                                  for k in ("config", "saving", "median", "p90")], wide)

# 2. stage 5 sweep: S vs reuse families (one evaluation, GPU1)
sw = json.loads((RES / "sweep" / "offline_report.json").read_text())
write("sweep_offline.csv", ["family", "name", "saved_nominal", "matched_S", "n", "median", "mean", "p90", "top5pct_share",
                            "win_frac_vs_S", "median_log10_ratio_vs_S"],
      [dict(r) for r in sw["rows"]])

# 3. stage 9 test table (P/M/MD/MD40/G/L/S on GPU1, MBU on GPU0)
s9 = json.loads((RES / "stage9" / "report.json").read_text())
fam = lambda n: n.split("_")[0] if "_" in n else "S"
rows9 = []
for lv, lst in s9["table"].items():
    for r in lst:
        rows9.append({"saving_level": int(lv), "family": fam(r["name"]), **r})
write("stage9_test.csv", ["saving_level", "family", "name", "gpu", "test_median", "test_mean", "test_p90", "pool40_median",
                          "pool40_mean", "win_vs_P", "median_diff_vs_P", "tail_flag"], rows9)

# 4. reuse maps (all 32 Thor maps): one row per reused (step, layer, module) cell + a per-map summary
cells, summ = [], []
for f in sorted(MAPS.glob("*.json")):
    m = json.loads(f.read_text())
    n = 0
    for k, layers in m["map"].items():
        for l, mods in layers.items():
            for mod in mods:
                cells.append({"config": m["name"], "family": m["family"], "step": int(k), "layer": int(l), "module": mod})
                n += 1
    summ.append({"config": m["name"], "family": m["family"], "num_steps": m["num_steps"], "saved_nominal": m["saved_nominal"],
                 "reused_cells": n, "steps_with_reuse": " ".join(sorted(m["map"], key=int)),
                 "whole_steps_reused": " ".join(k for k in sorted(m["map"], key=int)
                                                if sum(len(v) for v in m["map"][k].values()) == 36)})
cells.sort(key=lambda c: (c["config"], c["step"], c["layer"], c["module"]))
write("maps_cells.csv", ["config", "family", "step", "layer", "module"], cells)
write("maps_summary.csv", ["config", "family", "num_steps", "saved_nominal", "reused_cells", "steps_with_reuse",
                           "whole_steps_reused"], summ)
