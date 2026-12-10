"""Pick the DiTPA-tau maps for the closed-loop run of one pair (plan Sec. 4): D_0.98, D_0.96, D_0.94 (rule A) and the
DiTPA-tau main condition (fit_tau.json). A map whose reused steps equal an existing exp5 map (maps/<pair>/ditpa_d*.json,
steps 1..n) is not run again ("기존 n=… 과 동일"); an empty C(tau) equals dense; maps with the same steps run once.
Copies the maps to run into maps/<pair>/tau_eval/ (recreated), writes results/<pair>/tau/eval_plan.json and prints the
condition names on the last line.
  python3 tau_eval_maps.py pi-libero
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    pair = sys.argv[1]
    md, out = HERE / "maps" / pair, HERE / "results" / pair / "tau"
    fit = json.loads((out / "fit_tau.json").read_text())
    existing = {}
    for f in sorted(md.glob("ditpa_d*.json")):
        m = json.loads(f.read_text())
        existing[tuple(sorted({c[0] for c in m["plan"]}))] = f.stem
    want = [(f"D_{t}", f"ditpa_dtau{round(float(t) * 1000):04d}_A") for t in ("0.98", "0.96", "0.94")]
    if fit.get("main_condition"):
        want.append(("main", fit["main_condition"]["map"]))
    run, notes, seen = [], [], {}
    for label, name in want:
        f = md / "tau" / f"{name}.json"
        if not f.exists():
            notes.append({"label": label, "map": name, "status": "C(tau) empty -> same as dense, not run"})
            continue
        steps = tuple(json.loads(f.read_text())["selected"])
        if steps in existing:
            notes.append({"label": label, "map": name, "steps": list(steps),
                          "status": f"same steps as existing exp5 {existing[steps]} (n={len(steps)}), not run"})
        elif steps in seen:
            notes.append({"label": label, "map": name, "steps": list(steps), "status": f"same steps as {seen[steps]}, run once"})
        else:
            seen[steps] = name
            run.append(name)
            notes.append({"label": label, "map": name, "steps": list(steps), "status": "run"})
    ev = md / "tau_eval"
    if ev.exists():
        shutil.rmtree(ev)
    ev.mkdir(parents=True)
    for name in run:
        shutil.copy2(md / "tau" / f"{name}.json", ev / f"{name}.json")
    (out / "eval_plan.json").write_text(json.dumps({"pair": pair, "conditions": ["dense"] + run, "maps": notes},
                                                   indent=1, ensure_ascii=False))
    for n in notes:
        print(n)
    print(" ".join(run))


if __name__ == "__main__":
    main()
