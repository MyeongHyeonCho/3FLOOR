"""exp5 state-aware profile for the GR00T pairs (gr00t-libero, gr00t-robocasa): the DiTPA calibration episodes again
(same jobs / seeds as th_ditpa.py calib units, dense rollouts), and for every policy call every whole-step reuse subset
S of steps 1..n-1 (7 for n = 4), measured in the state S itself produces (user request 12-06, see subset_pi05.py):
  mse[S]     MSE of the action values returned by the policy (concatenated) vs the dense call, + sha256
  cos_if_reused[S][k]  for every step k >= 1 that S computes: mean / min over the 2L (layer, attn|mlp) cells of the
             FP32 cosine between the cache (output of the last computed step) and the output step k computes. For
             a reused step k of a subset T, the in-state cosine is cos_if_reused[T & {<k}][k] (same x_t and cache;
             T & {<k} = {} -> the dense call's cos_adj).
mse[{k}] is DiTPA's single-step-skip MSE; it is compared, offline, with the earlier calib unit of the same id (mse_skip / skip_sha, same GPU only).
The first call of every episode also runs {1, 2} through the teammate's ReuseController and checks that the actions are
bit-equal to this path (shadow_equal).

Imports th_ditpa.py (unchanged; the Xiaomi sweep workers still use it). Started by pool.py via run_th_subsets_worker.sh.
  python th_subsets.py --pair gr00t-libero --work work/gr00t-libero/subsets --make-units
"""
from __future__ import annotations

import argparse
import itertools
import os
import socket
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import claims  # noqa: E402
import th_ditpa as TD  # noqa: E402

TR = TD.TR


def pair_table(hist, n, L, torch):
    """hist[(l, b)] = [output at step 0..n-1] -> (pairs, L, 2) FP32 cosine for every step pair (j, k), j < k, in
    itertools.combinations(range(n), 2) order (the Threshold profile's (ref_step, step) pairs; for the DiTPA-tau maps)."""
    pairs = list(itertools.combinations(range(n), 2))
    out = np.zeros((len(pairs), L, 2))
    for (l, b), outs in hist.items():
        flat = torch.stack([o.detach() for o in outs]).flatten(1).float()
        unit = flat / torch.linalg.vector_norm(flat, dim=1).clamp_min(1e-12)[:, None]
        g = (unit @ unit.T).clamp(-1, 1).cpu().numpy()
        out[:, l, TD.BR.index(b)] = [g[j, k] for j, k in pairs]
    return out


class GrootSubsets(TD.Groot):
    def __init__(self, *a):
        super().__init__(*a)
        self.sub = None          # None = pass-through (dense / teammate controller); else the set of reused steps
        self.sstep = -1
        self.scache, self.scos, self.sreused = {}, {}, 0
        self.ctrl.dit.register_forward_pre_hook(self._adv)
        for l, b, m in self.modules:
            m.forward = self._wrap(m.forward, (l, b))
        torch = self.torch
        self.subsets = [frozenset(c) for r in range(1, self.n) for c in itertools.combinations(range(1, self.n), r)]

        def cos(u, v):
            u, v = u.detach().flatten().float(), v.detach().flatten().float()
            return (u @ v) / (torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v)).clamp_min(1e-12)
        self.cosf = cos

    def _adv(self, mod, args):
        if self.sub is not None:
            self.sstep += 1

    def _wrap(self, orig, key):
        def run(*args, **kw):
            if self.sub is None:
                return orig(*args, **kw)
            if self.sstep in self.sub:
                self.sreused += 1
                return self.scache[key]
            fresh = orig(*args, **kw)
            if key in self.scache:
                self.scos.setdefault(self.sstep, []).append(self.cosf(self.scache[key], fresh))
            self.scache[key] = fresh
            return fresh
        return run

    def _subset_call(self, obs, seed, s):
        self.ctrl.begin(seed)
        self.sub, self.sstep, self.scache, self.scos, self.sreused = s, -1, {}, {}, 0
        try:
            r = self._call(obs)
        finally:
            sub, self.sub = self.sub, None
        comp = [k for k in range(1, self.n) if k not in sub]
        if self.sstep != self.n - 1 or self.sreused != 2 * self.L * len(sub) \
                or any(len(self.scos.get(k, ())) != 2 * self.L for k in comp):
            raise ValueError(f"subset {sorted(sub)}: steps {self.sstep + 1}, reused {self.sreused}, "
                             f"cells {[len(v) for v in self.scos.values()]}")
        c = {k: self.torch.stack(v) for k, v in self.scos.items()}
        return r, {int(k): [float(v.mean()), float(v.min())] for k, v in c.items()}

    def wrapped_get_action(self, calls, plan, calib):
        torch = self.torch
        if plan:
            raise ValueError("th_subsets runs dense episodes only")

        def get_action(obs):
            seed = self.ctrl.head.paired_noise_seed
            self.hist = {(l, b): [] for l, b, _ in self.modules}
            try:
                res = self._call(obs)
            finally:
                hist, self.hist = self.hist, None
            calls.add_actions(res[0])
            dense = TD.flat_actions(res[0])
            ct = TD.cos_table(hist, self.n, self.L, torch)
            cp = pair_table(hist, self.n, self.L, torch)
            del hist
            row = {"call": calls.n - 1, "cos_adj": np.round(ct.mean((1, 2)), 7).tolist(),
                   "cos_adj_min": np.round(ct.min((1, 2)), 7).tolist(),
                   "cos_pairs": np.round(cp, 7).tolist(), "subsets": []}
            for s in self.subsets:
                r, cs = self._subset_call(obs, seed, s)
                a = TD.flat_actions(r[0])
                row["subsets"].append({"S": sorted(s), "mse": float(np.mean((a - dense) ** 2)),
                                       "sha": TD.sha_bytes(TD.action_bytes(r[0])),
                                       "cos_if_reused": {str(k): round(v[0], 7) for k, v in cs.items()},
                                       "cos_if_reused_min": {str(k): round(v[1], 7) for k, v in cs.items()}})
            if calls.n == 1:   # shadow path == teammate controller (real reuse), and dense repeat
                self.ctrl.configure(self.n, [(k, l, b) for k in (1, 2) for l, b, _ in self.modules])
                self.ctrl.begin(seed)
                ref = self._call(obs)
                ok = self.ctrl.reused == 2 * 2 * self.L
                self.ctrl.configure(self.n, [])
                shadow = next(x for x in row["subsets"] if x["S"] == [1, 2])
                row["shadow_equal"] = bool(ok and TD.sha_bytes(TD.action_bytes(ref[0])) == shadow["sha"])
                self.ctrl.begin(seed)
                row["repeat_equal"] = bool(np.array_equal(TD.flat_actions(self._call(obs)[0]), dense))
                if not row["shadow_equal"]:
                    raise ValueError("shadow subset path differs from the ReuseController")
            self.ctrl.begin(seed)
            self.ctrl.reused = 0
            calls.rows.append(row)
            return res
        return get_action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True, choices=("gr00t-libero", "gr00t-robocasa"))
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--make-units", action="store_true")
    a = ap.parse_args()
    if a.make_units:
        specs = {j["id"]: {"kind": "calib-subsets", "job": j} for j in TR.jobs(a.pair, True)}
        claims.write_units(a.work.resolve(), specs)
        print(len(specs), "units in", a.work)
        return
    import torch
    cap = os.environ.get("EXP5_MEM_CAP_GIB")
    if cap:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, float(cap) * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    work = a.work.resolve()
    meta = {"gpu": torch.cuda.get_device_name(0), "gpu_index": os.environ.get("EXP5_GPU"),
            "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid), "hostname": socket.gethostname(),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda, "pid": os.getpid(),
            "mode": "eager, subset reuse via module wrappers", "mem_cap_gib": cap}
    with ExitStack() as stack, torch.inference_mode():
        env = dict(os.environ)
        adm = claims.gpu_admission(float(os.environ.get("EXP5_NEED_GIB", cap or 10)))
        agent = GrootSubsets(a.pair, stack, env, torch)
        claims.admission_done(adm)
        while True:
            got = claims.claim_next(work)
            if got is None:
                break
            uid, spec = got
            print(f"[{time.strftime('%H:%M:%S')}] {uid}", flush=True)
            row, calls = agent.episode(spec["job"], "dense-subsets", [], True)
            if len(calls.rows) != row["calls"]:
                raise ValueError("subset rows do not match the episode's calls")
            row.pop("latency_ms", None)
            row.update(meta, job=spec["job"], id=uid, kind="calib-subsets", condition="dense-subsets", steps_native=agent.n,
                       action_trace_sha256=calls.trace.hexdigest(), first_action_sha256=calls.first,
                       calls_detail=calls.rows, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
            TR.save(work / "out" / f"{uid}.json", row)
            claims.finish(work, uid)


if __name__ == "__main__":
    main()
