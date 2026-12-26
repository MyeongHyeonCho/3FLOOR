"""Stage-3 failure cases that matter: episodes the 10-step baseline solved but a config failed (discordant).
Re-runs up to N such episodes per config with frames kept (same seed and per-call noise, eager, same code path as
rollout_eval.py), checks the replay reproduces the logged outcome, and saves GIF + action summary to
results/stage3/<config>/discordant/. Also replays the baseline on the same episode for a side-by-side GIF.

    python fail_cases.py [--n 2] [--configs S6 S4 M_40 U_r4 M_60]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import gpu_gate
import rollout_eval as RE
import x2core as X

ROOT = X.HERE / "results/stage3"


def load(name):
    f = ROOT / name / "episodes.jsonl"
    if not f.exists():
        return {}
    return {(r["suite"], r["task"], r["init"]): r for r in map(json.loads, f.read_text().splitlines()) if r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--configs", nargs="*", default=None)
    a = ap.parse_args()
    base = load("base10")
    names = a.configs or [p.name for p in sorted(ROOT.iterdir()) if p.is_dir() and p.name not in ("base10", "dryrun")]
    todo = []
    for n in names:
        eps = load(n)
        disc = sorted(k for k in eps if k in base and base[k]["success"] and not eps[k]["success"])
        todo += [(n, k) for k in disc[: a.n]]
    if not todo:
        print("no discordant failures")
        return
    st = gpu_gate.wait_idle("stage3 discordant failure replays")
    X.set_determinism()
    policy, pre, post, env_pre, env_post = X.build_policy()
    out = {"gpu_state_at_start": st, "cases": []}
    for n, (suite, task, init) in todo:
        cfg = json.loads((ROOT / n / "config.json").read_text())
        d = ROOT / n / "discordant"
        d.mkdir(exist_ok=True)
        case = {"config": n, "episode": f"{suite}_t{task}_i{init}"}
        for tag, c, dd in (("config_result", cfg, d), ("base10", {"name": "base10", "steps": 10}, d / "base10_same_episode")):
            dd.mkdir(exist_ok=True)
            RE.apply(policy, c)
            rec, frames, actions = RE.episode(policy, pre, post, env_pre, env_post, suite, task, init, keep_frames=True)
            X.set_plan(active=False)
            summ = RE.save_failure(dd, rec, frames, actions)
            logged = (load(n) if tag == "config_result" else base)[(suite, task, init)]
            case[tag] = {"success": rec["success"], "env_steps": rec["env_steps"], "n_calls": rec["n_calls"],
                         "reproduces_logged_outcome": rec["success"] == logged["success"] and rec["env_steps"] == logged["env_steps"],
                         **{k: v for k, v in summ.items() if k != "episode"}}
        out["cases"].append(case)
        gpu_gate.status(f"discordant replay {n} {case['episode']}: config success={case['config_result']['success']} "
                        f"base success={case['base10']['success']} (reproduced: {case['config_result']['reproduces_logged_outcome']}/"
                        f"{case['base10']['reproduces_logged_outcome']})")
        torch.cuda.empty_cache()
    (ROOT / "discordant_cases.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
