"""exp5 check B (pi0.5-LIBERO): execution path of the DiTPA maps.

  python check_b_pi05.py --calib work/pi05/calib --maps maps/pi-libero --out results/pi05/check_b.json

1. Bit-exactness on stored calibration calls (first 3 calls of 4 calibration episodes, inputs from <calib>/calls):
   a. dense chunk through the rollout path (predict_action_chunk, hooks inactive) == dense chunk of A (sha256);
   b. for every chosen step k: the JSON map restricted to step k, run through the rollout path
      (predict_action_chunk with the map's cells) == A-3's single-step-skip chunk for k (sha256);
   c. the full JSON map through the rollout path == the same map through the offline driver (torch.equal), and
      the per-call reused-cell count == len(plan).
2. Ops executed per denoising step under the D_40 map (forward hooks on every expert / action-head module).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp2_module_reuse"))
import x2core as X  # noqa: E402


def sha(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().float().cpu().numpy()).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", nargs="*", default=None,
                    help="default: 2 Spatial + 2 LIBERO-10 calibration episodes that ran on this GPU (outputs differ "
                         "between the RTX PRO 6000 and the RTX PRO 5000, so A and B must be compared on one GPU)")
    a = ap.parse_args()
    X.set_determinism()
    sys.path.insert(0, str(HERE))
    import claims
    adm = claims.gpu_admission(12)
    policy, *_ = X.build_policy()
    claims.admission_done(adm)
    if a.episodes is None:
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        mine = sorted(f.stem for f in (a.calib / "out").glob("*.json")
                      if json.loads(f.read_text())["gpu_uuid"] == uuid and (a.calib / "calls" / f"{f.stem}.pt").exists())
        a.episodes = [e for e in mine if e.startswith("libero_spatial")][:2] + [e for e in mine if e.startswith("libero_10")][:2]
        print("same-GPU calibration episodes:", a.episodes, flush=True)
    maps = {f.stem: json.loads(f.read_text()) for f in sorted(a.maps.glob("ditpa_d*.json"))}
    res = {"gpu": torch.cuda.get_device_name(0), "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
           "episodes": a.episodes, "maps": {}, "calls": []}
    for name, m in maps.items():
        res["maps"][name] = {"chosen_steps": m["ditpa"]["chosen_steps"], "reused_cells": len(m["plan"]),
                             "map_sha256": hashlib.sha256((a.maps / f"{name}.json").read_bytes()).hexdigest()}
    ok = True
    with torch.inference_mode():
        for ep in a.episodes:
            rec = json.loads((a.calib / "out" / f"{ep}.json").read_text())
            stored = torch.load(a.calib / "calls" / f"{ep}.pt", weights_only=False)
            detail = {c["call"]: c for c in rec["calls_detail"]}
            for c in stored["calls"]:
                batch = X.unpack_batch(c["inputs"])
                noise = c["noise"].cuda()
                A = detail[c["call"]]
                row = {"episode": ep, "call": c["call"]}
                X.set_plan(active=False)
                policy.reset()
                dense = policy.predict_action_chunk(batch, noise=noise.clone())
                row["dense_rollout_eq_A"] = sha(dense) == A["dense_sha"]
                for name, m in maps.items():
                    plan = [tuple(p) for p in m["plan"]]
                    for k in m["ditpa"]["chosen_steps"]:
                        X.set_plan(plan=[p for p in plan if p[0] == k])
                        policy.reset()
                        ck = policy.predict_action_chunk(batch, noise=noise.clone())
                        row[f"{name}_step{k}_rollout_eq_A3"] = sha(ck) == A["skip_sha"][k - 1]
                    X.set_plan(plan=plan)
                    policy.reset()
                    full = policy.predict_action_chunk(batch, noise=noise.clone())
                    n_reused = int(sum(int(v) for v in X.CTX.reuse_count.values()))
                    ps = X.prefix_state(policy, batch)
                    X.set_plan(plan=plan)
                    drv = X.chunk_from_x(X.denoise(policy, ps, noise.clone(), 0, 10))
                    row[f"{name}_rollout_eq_driver"] = bool(torch.equal(full.float(), drv))
                    row[f"{name}_reused_cells"] = n_reused
                    row[f"{name}_reused_ok"] = n_reused == len(plan)
                    row[f"{name}_mse_vs_dense"] = float(X.mse(full, dense)[0])
                X.set_plan(active=False)
                ok &= all(v for k, v in row.items() if k.endswith(("_eq_A", "_eq_A3", "_eq_driver", "_ok")))
                res["calls"].append(row)
                print(row, flush=True)
        # ops per step under the main map
        main_name = "ditpa_d40" if "ditpa_d40" in maps else sorted(maps)[0]
        plan = [tuple(p) for p in maps[main_name]["plan"]]
        seen = defaultdict(set)
        handles = []
        model = policy.model
        named = [(n, mod) for n, mod in model.named_modules()
                 if n.startswith(("paligemma_with_expert.gemma_expert", "action_in_proj", "action_out_proj",
                                  "time_mlp_in", "time_mlp_out")) and len(list(mod.children())) == 0]
        for n, mod in named:
            def hook(m, i, o, n=n):
                if X.CTX.step >= 0:
                    seen[X.CTX.step].add(n)
            handles.append(mod.register_forward_hook(hook))
        stored = torch.load(a.calib / "calls" / f"{a.episodes[0]}.pt", weights_only=False)["calls"][0]
        batch = X.unpack_batch(stored["inputs"])
        X.set_plan(plan=plan)
        policy.reset()
        policy.predict_action_chunk(batch, noise=stored["noise"].cuda())
        X.set_plan(active=False)
        for h in handles:
            h.remove()

        def kind(n):
            import re
            return re.sub(r"\.layers\.\d+\.", ".layers.*.", n)
        chosen = maps[main_name]["ditpa"]["chosen_steps"]
        comp = sorted({kind(n) for k in range(10) if k not in chosen for n in seen[k]})
        skip = sorted({kind(n) for k in chosen for n in seen[k]})
        res["ops"] = {"map": main_name, "chosen_steps": chosen,
                      "modules_in_computed_steps": comp, "modules_in_skipped_steps": skip,
                      "not_run_in_skipped_steps": sorted(set(comp) - set(skip)),
                      "leaf_calls_per_step": {k: len(seen[k]) for k in range(10)}}
    res["all_bit_exact"] = bool(ok)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("ALL_BIT_EXACT", ok)


if __name__ == "__main__":
    main()
