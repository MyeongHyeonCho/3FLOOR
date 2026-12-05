"""Markdown table from results_thor/*.json (measure_latency.py outputs).  python table.py results_thor"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results_thor")
rows = [json.loads(p.read_text()) | {"_name": p.stem.split("__")[0].removesuffix("+X")} for p in sorted(d.glob("*.json"))]
AB = {"const_time": "T", "drop_empty_cams": "C", "trim_lang": "L"}
ox = lambda r: "".join(sorted(AB.get(o, "?") for o in r.get("exact_opts") or [])) or "-"  # noqa: E731
base = {(r["compile"], ox(r)): r["expert_ms"]["median"] for r in rows if r["_name"] == "S10"}
base_tot = {(r["compile"], ox(r)): r["total_ms"]["median"] for r in rows if r["_name"] == "S10"}
print(f"device: {rows[0]['device'] if rows else '-'}, host {rows[0]['host'] if rows else '-'}, torch {rows[0]['torch'] if rows else '-'}, "
      f"inputs {rows[0]['inputs'] if rows else '-'}, batch 1, median of {rows[0]['iters'] if rows else '-'} calls after warm-up\n")
print("exact opts: T = const_time (adaRMS/time precomputed), C = drop_empty_cams, L = trim_lang (pi05_reuse_map.py); "
      "prefix = VLM tokens after trimming\n")
print("| config | mode | exact opts | prefix tokens | steps | reused cells | nominal expert FLOPs saved | VLM ms | expert ms | total ms "
      "| expert time saved vs S10 (same mode, same opts) | total time saved vs S10 (same mode, same opts) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: (r["compile"], ox(r), r["_name"])):
    sv = r.get("saved_nominal")
    if sv is None and r["_name"].startswith("S"):
        sv = 1 - r["num_steps"] / 10
    b = base.get((r["compile"], ox(r)))
    ts = f"{(1 - r['expert_ms']['median'] / b) * 100:.1f}%" if b else "-"
    bt = base_tot.get((r["compile"], ox(r)))
    tt = f"{(1 - r['total_ms']['median'] / bt) * 100:.1f}%" if bt else "-"
    pt = "/".join(map(str, r.get("prefix_tokens") or [])) or "-"
    print(f"| {r['_name']} | {r['compile']} | {ox(r)} | {pt} | {r['num_steps']} | {r['reused_cells']} | {'-' if sv is None else f'{sv * 100:.1f}%'} | "
          f"{r['vlm_ms']['median']:.1f} | {r['expert_ms']['median']:.1f} | {r['total_ms']['median']:.1f} | {ts} | {tt} |")
