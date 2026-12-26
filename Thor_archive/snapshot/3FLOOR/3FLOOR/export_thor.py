"""Thor release folder (user request 2026-12-05 ~19:45: git-ready package of what to run on Thor).

    python export_thor.py [out_dir=../thor_release]

Copies the Thor latency scripts from thor/ and writes every final config of exp2 as a Thor map
(maps/<name>.json, validated with pi05_reuse_map.validate), plus maps/thor_list.txt (priority order), maps/thor_list_core.txt
and maps/INDEX.md. Re-run after stage 9 finishes to add the greedy G_* and M-BU maps (picked up automatically when present).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE / "thor"))
from pi05_reuse_map import validate  # noqa: E402

OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (HERE.parent / "thor_release")
LV = (10, 20, 30, 40, 50)
G10 = {"always_compute_steps": [0, 9], "max_consecutive_reuse": 2}


def tomap(name, family, plan, saved, source, n=10, guards=G10, note=None):
    mp: dict = {}
    for k, l, m in plan:
        mp.setdefault(str(int(k)), {}).setdefault(str(int(l)), [])
        if m not in mp[str(k)][str(l)]:
            mp[str(k)][str(l)].append(m)
    for k in mp:
        for l in mp[k]:
            mp[k][l] = [m for m in ("attn", "mlp") if m in mp[k][l]]
    d = {"name": name, "family": family, "num_steps": n, "map": mp, "guards": guards, "saved_nominal": saved, "source": source}
    if note:
        d["note"] = note
    validate(d)
    return d


def collect():
    rows = []
    q4 = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    la = {c["name"]: c for c in json.loads((RES / "ladder/configs_A.json").read_text())}
    sv = lambda c: c.get("saved_nominal", c.get("saved"))  # noqa: E731
    for lv in LV:
        c = la[f"P_{lv}"]
        rows.append(tomap(c["name"], "P", c["plan"], sv(c), "results/ladder/configs_A.json (whole-step reuse, exact enumeration)"))
    for lv in LV:
        c = q4[f"M_{lv}"]
        rows.append(tomap(c["name"], "M", c["plan"], sv(c), "results/q4_configs.json (cell map, Q3 train-20 mean sensitivity / MAC, DP)"))
    md = json.loads((RES / "stage9/configs_md.json").read_text())
    for c in md:
        rows.append(tomap(c["name"], "MD", c["plan"], sv(c), "results/stage9/configs_md.json (cell map, median objective over 140 pool calls)"))
    for f in ("N7_s600", "N7_s700"):
        c = json.loads((HERE / f"configs_dse_sr/{f}.json").read_text())
        rows.append(tomap(c["name"], "DSE", c["plan"], sv(c), f"configs_dse_sr/{f}.json (7-step schedule + reuse map, stage-6 DSE)",
                          n=int(c["steps"]), guards={"always_compute_steps": [0], "max_consecutive_reuse": int(c["run_limit"])},
                          note="FLOPs saving is relative to the dense 10-step expert; the last step (6) may be reused, as in the offline DSE"))
    gs = RES / "stage9/greedy_state.json"
    if gs.exists():
        st = json.loads(gs.read_text())
        for lv, plan in sorted(st.get("maps", {}).items(), key=lambda x: int(x[0])):
            log = [r for r in st["log"] if r["cells"] == len(plan)]
            s = log[-1]["saved"] if log else None
            rows.append(tomap(f"G_{lv}", "G", plan, s, "results/stage9/greedy_state.json (exact greedy on 40 pool calls)"))
    bu = RES / "stage9/configs_bu.json"
    if bu.exists():
        for c in json.loads(bu.read_text()):
            rows.append(tomap(c["name"], "MBU", c["plan"], sv(c), "results/stage9/configs_bu.json (M with Bubbling-Union constraint)"))
    for lv in LV:
        c = la[f"L_{lv}"]
        rows.append(tomap(c["name"], "L", c["plan"], sv(c), "results/ladder/configs_A.json ((step, layer) unit)"))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("pi05_reuse_map.py", "measure_latency.py", "table.py", "sample_obs.pt"):
        shutil.copy2(HERE / "thor" / f, OUT / f)
    maps = OUT / "maps"
    if maps.exists():
        shutil.rmtree(maps)
    maps.mkdir()
    rows = collect()
    for d in rows:
        (maps / f"{d['name']}.json").write_text(json.dumps(d))
    order = ["P", "M", "DSE", "MD", "G", "MBU", "L"]
    names = [d["name"] for fam in order for d in rows if d["family"] == fam]
    (maps / "thor_list.txt").write_text("\n".join(names) + "\n")
    core = [n for n in names if n in {"P_20", "P_40", "M_20", "M_40", "N7_s600", "N7_s700", "MD_20", "MD_40", "G_20", "G_40", "MBU_20", "MBU_40"}]
    (maps / "thor_list_core.txt").write_text("\n".join(core) + "\n")
    L = ["| name | family | steps | reused cells | nominal expert FLOPs saved (vs dense 10-step) | source |", "|---|---|---|---|---|---|"]
    for n in names:
        d = next(r for r in rows if r["name"] == n)
        cells = sum(len(v) for st in d["map"].values() for v in st.values())
        s = "-" if d["saved_nominal"] is None else f"{d['saved_nominal'] * 100:.1f}%"
        L.append(f"| {n} | {d['family']} | {d['num_steps']} | {cells} | {s} | `{d['source']}` |")
    (maps / "INDEX.md").write_text("\n".join(L) + "\n")
    print(f"{OUT}: {len(rows)} maps; families " + ", ".join(f"{f} {sum(d['family'] == f for d in rows)}" for f in order))


if __name__ == "__main__":
    main()
