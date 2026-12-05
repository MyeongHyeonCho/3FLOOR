"""Validate complete, paired 3FLOOR-format GR00T LIBERO rollout records."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {(s,t,i) for s,tasks,n in (("libero_spatial",range(10),10),("libero_10",(0,8,9),20))
            for t in tasks for i in range(n)}

def load(name):
    records = {}
    if name == "U_r4":
        steps, cells = 10, 4 * 32 * 2
    elif (name.startswith("S") and name[1:].isdigit()) or name in ("base10", "native4"):
        steps = int(name[1:]) if name.startswith("S") else (4 if name == "native4" else 10)
        cells = 0
    else:
        map_file = ROOT / "results/calibration/maps" / (name + ".json")
        if not map_file.exists():
            return {}
        config = json.loads(map_file.read_text())
        steps, cells = config["steps"], len(config["plan"])
    for path in sorted((ROOT / "results/libero" / name).glob("*/episodes.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = suite, task, init = row["suite"], row["task"], row["init"]
            seed = (1000 if suite == "libero_spatial" else 5000) + 100 * task + init
            horizon = 280 if suite == "libero_spatial" else 520
            if key not in EXPECTED or key in records or row["config"] != name or row["seed"] != seed:
                raise ValueError(f"Invalid/duplicate episode key in {path}: {key}")
            if row["max_steps"] != horizon or not 1 <= row["env_steps"] <= horizon:
                raise ValueError(f"Invalid rollout length: {key}")
            if row["steps"] != steps or row["reused_cells_total"] != row["n_calls"] * cells:
                raise ValueError(f"Invalid applied denoising/reuse configuration: {key}")
            if type(row["success"]) is not bool or row["n_calls"] != math.ceil(row["env_steps"] / 10):
                raise ValueError(f"Invalid outcome/action cadence: {key}")
            if len(row["policy_ms"]) != row["n_calls"] or not all(t>0 and math.isfinite(t) for t in row["policy_ms"]):
                raise ValueError(f"Invalid timing records: {key}")
            records[key] = row
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    baseline = load("base10")
    for name in args.configs:
        rows = load(name)
        if not args.partial and set(rows) != EXPECTED:
            raise SystemExit(f"{name}: missing {len(EXPECTED - set(rows))}/160 episodes")
        pairs = set(baseline) & set(rows)
        result = {s: [sum(r["success"] for k,r in rows.items() if k[0]==s),
                      sum(k[0]==s for k in rows)] for s in ("libero_spatial","libero_10")}
        result.update(paired=len(pairs), gained=sum(rows[k]["success"] and not baseline[k]["success"] for k in pairs),
                      lost=sum(baseline[k]["success"] and not rows[k]["success"] for k in pairs))
        print(name,json.dumps(result))

if __name__ == "__main__":
    main()
