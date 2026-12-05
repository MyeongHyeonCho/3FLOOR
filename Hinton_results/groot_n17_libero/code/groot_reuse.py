"""exp3 (user request 2026-12-05 ~19:40): the exp2 study on GR00T N1.7 (LIBERO-10) - training-free reuse of DiT
branch outputs (attention / FF of the previous flow step) vs step reduction, offline action error only.

Run with the N1.7 venv from the Isaac-GR00T dir:
    $GROOT_SERVER_PY groot_reuse.py smoke      # equivalence of the re-implemented denoise loop, MAC table, sizes
    $GROOT_SERVER_PY groot_reuse.py sens       # single-cell (+ whole-step) sensitivity on the 20 train calls
    $GROOT_SERVER_PY groot_reuse.py eval       # maps -> ONE evaluation on the test calls
    $GROOT_SERVER_PY groot_reuse.py report

Rules fixed before any number was seen (mirroring exp2):
  data   obs/ = GR00T N1.7 closed-loop LIBERO-10 rollouts (10 tasks x seeds 1000 / 2000, every 4th call saved).
         test = every saved call of the seed-1000 episodes; train = 2 calls per task from the seed-2000 episodes
         (rng seed 0) -> episode-disjoint. Noise: fixed per call (torch generator seeded with the call's index).
  error  MSE of the normalized action chunk (embodiment horizon x action dims) against the default 4-step, no-reuse
         output with the same noise.
  cells  (step k, DiT block l = 0..31, module attn | ff); a reused cell takes the branch output of step k-1.
         Guards as exp2 M_10..M_60: step 0 and the last step are computed (reusable steps 1, 2), run limit c = 2.
  S      S3 / S2 / S1 = 3 / 2 / 1 steps (25 / 50 / 75 % saving).
  P      whole step reuse (all cells of a step), steps chosen by measured whole-step sensitivity (exact enumeration).
  M      score = mean single-cell sensitivity (train 20) / MAC, per-(layer, module) exact DP, lambda bisected to the
         target saving. Levels 10, 20, 30, 40 % and the savings of P_1 (one step) and P_2 (two steps).
  saving = reused MAC / (4 x per-step action-head MAC); MACs from torch FlopCounterMode on one denoising step.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

E = Path(__file__).resolve().parent
OBS, RES = E / "obs", E / "results"
CKPT = os.path.expandvars("${ENV_ROOT}/groot/Isaac-GR00T/checkpoints/GR00T-N1.7-LIBERO/libero_10")
os.environ.setdefault("EXP2_GPU", "0")
sys.path.insert(0, os.path.expandvars("${PROJECT_ROOT}/exp2_module_reuse"))
import gpu_gate as G  # noqa: E402  (stdlib only; GATE_POLICY.json: memory-only gate on both GPUs)

N_STEPS = 4
MODS = ("attn", "ff")
B = 10


def status(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] [gpu{G.GPU}] {msg}"
    with open(E / "STATUS", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def gate(tag):
    waited = False
    while True:
        ok, st = G.is_idle()
        if ok:
            if waited:
                status(f"{tag}: GPU{G.GPU} ok again -> resume")
            return st
        if not waited:
            status(f"{tag}: WAIT - GPU{G.GPU} free {st['free_incl_self_mb']} MB (incl. own) < gate; re-check every 5 min")
        waited = True
        time.sleep(G.RECHECK_S)


# ----------------------------------------------------------------------------------------------------- reuse context
class Ctx:
    active = False
    step = 0
    plan = frozenset()
    override: dict = {}
    cache: dict = {}
    store = None


CTX = Ctx()


def _branch(k, l, m, compute):
    key = (l, m)
    if (k, l, m) in CTX.override:
        out = CTX.override[(k, l, m)]
    elif (k, l, m) in CTX.plan and key in CTX.cache:
        out = CTX.cache[key]
    else:
        out = compute()
        if CTX.plan:
            CTX.cache[key] = out
    if CTX.store is not None:
        CTX.store[(k, l, m)] = out
    return out


def set_plan(plan=(), override=None, store=None, active=True):
    CTX.active, CTX.plan = active, frozenset(tuple(c) for c in plan)
    CTX.override, CTX.store, CTX.cache = override or {}, store, {}


def install(head):
    from gr00t.model.modules import dit as D
    if not hasattr(D.BasicTransformerBlock, "_x2_orig"):
        orig = D.BasicTransformerBlock.forward
        D.BasicTransformerBlock._x2_orig = orig

        def fwd(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, temb=None):
            if not (CTX.active and hasattr(self, "_x2_idx")):
                return orig(self, hidden_states, attention_mask=attention_mask, encoder_hidden_states=encoder_hidden_states,
                            encoder_attention_mask=encoder_attention_mask, temb=temb)
            k, l = CTX.step, self._x2_idx
            norm = self.norm1(hidden_states, temb) if self.norm_type == "ada_norm" else self.norm1(hidden_states)
            if self.pos_embed is not None:
                norm = self.pos_embed(norm)

            def attn():
                with D._sdpa_context():
                    return self.attn1(norm, encoder_hidden_states=encoder_hidden_states,
                                      attention_mask=(encoder_attention_mask if encoder_hidden_states is not None else attention_mask))

            a = _branch(k, l, "attn", attn)
            if self.final_dropout:
                a = self.final_dropout(a)
            hidden_states = a + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)
            n3 = self.norm3(hidden_states)
            f = _branch(k, l, "ff", lambda: self.ff(n3))
            hidden_states = f + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)
            return hidden_states

        D.BasicTransformerBlock.forward = fwd
    for i, blk in enumerate(head.model.transformer_blocks):
        blk._x2_idx = i
    return len(head.model.transformer_blocks)


# ----------------------------------------------------------------------------------------------------- model / data
def load_policy():
    cap = float(os.environ.get("EXP2_MEM_CAP_GIB", "0") or 0)
    if cap > 0:
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    torch.manual_seed(0)
    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.resolve("LIBERO_PANDA"), model_path=CKPT, device="cuda")
    head = policy.model.action_head
    nl = install(head)
    return policy, head, nl


def calls():
    man = [json.loads(s) for s in (OBS / "manifest.jsonl").read_text().splitlines() if s.strip()]
    out = []
    for m in man:
        for f in sorted(OBS.glob(f"ep{m['ep']:03d}_c*.pkl")):
            out.append({"key": f.stem, "file": f.name, "ep": m["ep"], "task_id": m["task_id"], "seed": m["seed"],
                        "call": int(f.stem.split("_c")[1]), "success": m["success"]})
    return out


def split():
    f = RES / "split.json"
    if f.exists():
        return json.loads(f.read_text())
    cs = calls()
    test = [c for c in cs if c["seed"] == 1000]
    rng = random.Random(0)
    train = []
    for t in range(10):
        pool = [c for c in cs if c["seed"] == 2000 and c["task_id"] == t]
        train += rng.sample(pool, min(2, len(pool)))
    s = {"train": train, "test": test, "n_calls": len(cs)}
    RES.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(s, indent=1))
    return s


def batches(entries, b=B):
    return [entries[i:i + b] for i in range(0, len(entries), b)]


def prep(policy, entries):
    """observation pickles -> backbone output, action input, encoded features, fixed noise (per call index)."""
    import gr00t.policy.gr00t_policy as GP
    processed = []
    for e in entries:
        obs = pickle.loads((OBS / e["file"]).read_bytes())
        for o in policy._unbatch_observation(obs):
            vsd = policy._to_vla_step_data(o)
            processed.append(policy.processor([{"type": GP.MessageType.EPISODE_STEP.value, "content": vsd}]))
    coll = GP._rec_to_dtype(policy.collate_fn(processed), dtype=torch.bfloat16)
    model, head = policy.model, policy.model.action_head
    with torch.inference_mode():
        bi, ai = model.prepare_input(coll["inputs"])
        bo = model.backbone(bi)
        # _encode_features -> process_backbone_output REPLACES bo["backbone_features"] in place (vlln + vl_self_attention);
        # give it a shallow copy so d["bo"] stays the raw backbone output (head.get_action(bo) would otherwise apply it twice)
        from transformers.feature_extraction_utils import BatchFeature
        feats = head._encode_features(BatchFeature(data=dict(bo.items())), ai)
    vl = feats.backbone_features
    noise = []
    for e in entries:
        g = torch.Generator().manual_seed(int(e["ep"]) * 10000 + int(e["call"]))
        noise.append(torch.randn((1, head.config.action_horizon, head.action_dim), generator=g))
    noise = torch.cat(noise).to(device=vl.device, dtype=vl.dtype)
    return {"bo": bo, "ai": ai, "feats": feats, "noise": noise}


def denoise(head, d, n_steps=N_STEPS, start=0, x=None, keep=False):
    """Same ops as action_head.get_action_with_features (no RTC), step index exposed to the reuse context."""
    bo, ai, feats = d["bo"], d["ai"], d["feats"]
    vl, sf, emb = feats.backbone_features, feats.state_features, ai.embodiment_id
    bsz, dev = vl.shape[0], vl.device
    actions = d["noise"].clone() if x is None else x
    dt = 1.0 / n_steps
    xs = {}
    with torch.inference_mode():
        for t in range(start, n_steps):
            if keep:
                xs[t] = actions
            CTX.step = t
            t_disc = int(t / float(n_steps) * head.num_timestep_buckets)
            ts = torch.full(size=(bsz,), fill_value=t_disc, device=dev)
            af = head.action_encoder(actions, ts, emb)
            if head.config.add_pos_embed:
                pos = torch.arange(af.shape[1], dtype=torch.long, device=dev)
                af = af + head.position_embedding(pos).unsqueeze(0)
            sa = torch.cat((sf, af), dim=1)
            if head.config.use_alternate_vl_dit:
                out = head.model(hidden_states=sa, encoder_hidden_states=vl, timestep=ts, image_mask=bo.image_mask,
                                 backbone_attention_mask=bo.backbone_attention_mask)
            else:
                out = head.model(hidden_states=sa, encoder_hidden_states=vl, timestep=ts)
            pred = head.action_decoder(out, emb)
            actions = actions + dt * pred[:, -head.action_horizon:]
    return (actions, xs) if keep else actions


HD = {}


def chunk(policy, a):
    """normalized action chunk restricted to the embodiment's horizon x action dims."""
    if not HD:
        mc = policy.modality_configs["action"]
        HD["h"] = len(mc.delta_indices)
        HD["d"] = int(json.loads((RES / "dims.json").read_text())["action_dims"]) if (RES / "dims.json").exists() else 7
    return a[:, :HD["h"], :HD["d"]].float()


def mse(a, b):
    return ((a - b) ** 2).flatten(1).mean(1)


# ----------------------------------------------------------------------------------------------------- MAC
def macs(policy, head, d):
    from torch.utils.flop_counter import FlopCounterMode
    set_plan(active=True)
    x = d["noise"][:1].clone()
    d1 = {"bo": d["bo"], "ai": d["ai"], "feats": d["feats"], "noise": x}
    # one sample: slice batch tensors
    d1 = slice_d(d, 0)
    with FlopCounterMode(display=False) as fc:
        denoise(head, d1, start=N_STEPS - 1)
    fl = fc.get_flop_counts()
    tot = lambda name: sum(v for k, ops in fl.items() if k.endswith(name) or k == name for v in ops.values())
    per_cell = {}
    for l in range(len(head.model.transformer_blocks)):
        per_cell[(l, "attn")] = sum(sum(ops.values()) for k, ops in fl.items() if k.endswith(f"transformer_blocks.{l}.attn1")) / 2
        per_cell[(l, "ff")] = sum(sum(ops.values()) for k, ops in fl.items() if k.endswith(f"transformer_blocks.{l}.ff")) / 2
    step = sum(fl["Global"].values()) / 2 if "Global" in fl else None
    set_plan(active=False)
    return per_cell, step, {k: sum(v.values()) / 2 for k, v in fl.items() if k.count(".") <= 3}


def slice_d(d, i):
    from transformers.feature_extraction_utils import BatchFeature

    def sl(bf):
        return BatchFeature(data={k: (v[i:i + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == d["noise"].shape[0] else v)
                                  for k, v in bf.items()})
    return {"bo": sl(d["bo"]), "ai": sl(d["ai"]), "feats": sl(d["feats"]), "noise": d["noise"][i:i + 1]}


# ----------------------------------------------------------------------------------------------------- commands
def smoke():
    gate("exp3 smoke (load)")
    policy, head, nl = load_policy()
    sp = split()
    ents = sp["test"][:4]
    d = prep(policy, ents)
    # 1) re-implemented loop == the model's own get_action (same noise via the global RNG)
    torch.manual_seed(123)
    with torch.inference_mode():
        from transformers.feature_extraction_utils import BatchFeature
        ref = head.get_action(BatchFeature(data=dict(d["bo"].items())), d["ai"])["action_pred"]
    torch.manual_seed(123)
    noise = torch.randn(size=(len(ents), head.config.action_horizon, head.action_dim), dtype=d["feats"].backbone_features.dtype,
                        device=d["feats"].backbone_features.device)
    set_plan(active=False)
    mine_off = denoise(head, dict(d, noise=noise))
    set_plan(active=True)
    mine_on = denoise(head, dict(d, noise=noise))
    # 2) incremental restart from step k == full run (cell (2, 5, ff))
    store = {}
    set_plan(plan=[(1, 3, "attn")], store=store)
    xf, xs = denoise(head, d, keep=True)
    set_plan(plan=[(1, 3, "attn"), (2, 5, "ff")])
    full = denoise(head, d)
    set_plan(plan=[(1, 3, "attn"), (2, 5, "ff")])
    CTX.cache = {(l, m): store[(1, l, m)] for l in range(nl) for m in MODS}
    inc = denoise(head, d, start=2, x=xs[2])
    set_plan(active=False)
    # action dims from the decoder
    states = {k: np.zeros((1, 1, 1)) for k in []}
    act = policy.processor.decode_action(ref[:1].float().cpu().numpy(), policy.embodiment_tag,
                                         {k: np.stack([pickle.loads((OBS / ents[0]["file"]).read_bytes())["state"][k][0]]) for k in
                                          policy.modality_configs["state"].modality_keys})
    dims = {k: int(np.asarray(v).shape[-1]) for k, v in act.items()}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "dims.json").write_text(json.dumps({"action_keys": dims, "action_dims": sum(dims.values()),
                                               "horizon": len(policy.modality_configs["action"].delta_indices)}))
    pc, step, top = macs(policy, head, d)
    out = {"loop_vs_model_max_abs": float((mine_off - ref).abs().max()), "hooked_vs_model_max_abs": float((mine_on - ref).abs().max()),
           "incremental_vs_full_max_abs": float((inc - full).abs().max()), "n_blocks": nl, "action_keys": dims,
           "horizon": len(policy.modality_configs["action"].delta_indices), "mac_per_step": step,
           "mac_cells_sum": sum(pc.values()), "mac_attn": [pc[(l, "attn")] for l in range(nl)], "mac_ff": [pc[(l, "ff")] for l in range(nl)],
           "mac_top": top, "n_calls": sp["n_calls"], "n_train": len(sp["train"]), "n_test": len(sp["test"]),
           "vl_tokens": int(d["feats"].backbone_features.shape[1]), "gpu": G.GPU}
    (RES / "smoke.json").write_text(json.dumps(out, indent=1, default=str))
    status(f"exp3 smoke: loop vs model {out['loop_vs_model_max_abs']:.2e}, hooked {out['hooked_vs_model_max_abs']:.2e}, "
           f"incremental vs full {out['incremental_vs_full_max_abs']:.2e}; MAC/step {step / 1e9 if step else -1:.2f} G, cells "
           f"{out['mac_cells_sum'] / 1e9:.2f} G; action {dims}, horizon {out['horizon']}; calls {sp['n_calls']} (train {len(sp['train'])}, test {len(sp['test'])})")


def sens():
    f = RES / "sens.npz"
    if f.exists():
        return
    gate("exp3 sens (load)")
    policy, head, nl = load_policy()
    sp = split()
    cells = [(k, l, m) for k in range(1, N_STEPS) for l in range(nl) for m in MODS]
    S = np.full((len(sp["train"]), N_STEPS, nl, 2), np.nan, np.float32)
    SP = np.full((len(sp["train"]), N_STEPS), np.nan, np.float32)
    off = 0
    t0 = time.time()
    for ents in batches(sp["train"]):
        gate("exp3 sens batch")
        d = prep(policy, ents)
        store = {}
        set_plan(store=store)
        xf, xs = denoise(head, d, keep=True)
        base = chunk(policy, xf)
        for (k, l, m) in cells:
            set_plan(override={(k, l, m): store[(k - 1, l, m)]})
            out = denoise(head, d, start=k, x=xs[k].clone())
            S[off:off + len(ents), k, l, MODS.index(m)] = mse(chunk(policy, out), base).cpu().numpy()
        for k in range(1, N_STEPS):
            set_plan(override={(k, l, m): store[(k - 1, l, m)] for l in range(nl) for m in MODS})
            out = denoise(head, d, start=k, x=xs[k].clone())
            SP[off:off + len(ents), k] = mse(chunk(policy, out), base).cpu().numpy()
        set_plan(active=False)
        off += len(ents)
        del store, xs
        torch.cuda.empty_cache()
    np.savez_compressed(f, sens=S, sens_P=SP, keys=np.array([e["key"] for e in sp["train"]]), gpu=np.int64(G.GPU))
    status(f"exp3 sens: {len(sp['train'])} train calls x {len(cells)} cells + whole steps ({time.time() - t0:.0f}s)")


def _dp_row(costs, reusable):
    """best subset of reusable steps (run limit 2 is automatic with 2 reusable steps)."""
    best = (0.0, ())
    for r in range(1, len(reusable) + 1):
        for sub in itertools.combinations(reusable, r):
            c = sum(costs[k] for k in sub)
            if c < best[0]:
                best = (c, sub)
    return best[1]


def build_maps():
    sm = json.loads((RES / "smoke.json").read_text())
    z = np.load(RES / "sens.npz")
    s = np.nanmean(z["sens"], 0)                         # [k, l, m]
    sP = np.nanmean(z["sens_P"], 0)
    nl = sm["n_blocks"]
    mac = {(l, "attn"): sm["mac_attn"][l] for l in range(nl)} | {(l, "ff"): sm["mac_ff"][l] for l in range(nl)}
    total = N_STEPS * sm["mac_per_step"]
    saved = lambda plan: sum(mac[(l, m)] for _, l, m in plan) / total
    reusable = list(range(1, N_STEPS - 1))               # steps 0 and 3 computed
    vals = [s[k, l, MODS.index(m)] for k in reusable for l in range(nl) for m in MODS]
    scale = float(np.median(vals)) + 1e-30
    ref = max(mac.values())

    def mk(lam):
        plan = []
        for l in range(nl):
            for m in MODS:
                costs = {k: s[k, l, MODS.index(m)] / scale - lam * mac[(l, m)] / ref for k in reusable}
                plan += [(k, l, m) for k in _dp_row(costs, reusable)]
        return plan

    def bisect(target):
        cap = saved(mk(1e15))
        if cap < target - 1e-9:
            return None
        lo, hi = 0.0, 1.0
        while saved(mk(hi)) < target - 1e-9:
            hi *= 4
        for _ in range(60):
            mid = (lo + hi) / 2
            if saved(mk(mid)) >= target - 1e-9:
                hi = mid
            else:
                lo = mid
        return mk(hi)

    cfgs = [{"name": f"S{n}", "family": "S", "steps": n, "saved": 1 - n / N_STEPS} for n in (3, 2, 1)]
    k1 = min(reusable, key=lambda k: sP[k])
    P = {"P_1": [(k1, l, m) for l in range(nl) for m in MODS], "P_2": [(k, l, m) for k in reusable for l in range(nl) for m in MODS]}
    for n, p in P.items():
        cfgs.append({"name": n, "family": "P", "plan": p, "saved": saved(p), "steps_reused": sorted({k for k, _, _ in p})})
    targets = [("M_10", 0.10), ("M_20", 0.20), ("M_P1", saved(P["P_1"])), ("M_30", 0.30), ("M_40", 0.40), ("M_P2", saved(P["P_2"]))]
    for n, t in targets:
        p = bisect(t)
        if p:
            cfgs.append({"name": n, "family": "M", "plan": p, "saved": saved(p), "target": t})
    (RES / "configs.json").write_text(json.dumps(cfgs))
    return cfgs


def evaluate():
    f = RES / "eval.json"
    if f.exists():
        return
    cfgs = build_maps()
    gate("exp3 eval (load)")
    policy, head, nl = load_policy()
    sp = split()
    res = {"keys": [], "task": [], "mse": {c["name"]: [] for c in cfgs}, "gpu": G.GPU}
    t0 = time.time()
    for ents in batches(sp["test"]):
        gate("exp3 eval batch")
        d = prep(policy, ents)
        set_plan(active=True)
        base = chunk(policy, denoise(head, d))
        for c in cfgs:
            if c["family"] == "S":
                set_plan(active=True)
                out = denoise(head, d, n_steps=c["steps"])
            else:
                set_plan(plan=[tuple(x) for x in c["plan"]])
                out = denoise(head, d)
            res["mse"][c["name"]] += mse(chunk(policy, out), base).cpu().tolist()
        set_plan(active=False)
        res["keys"] += [e["key"] for e in ents]
        res["task"] += [e["task_id"] for e in ents]
        torch.cuda.empty_cache()
    (RES / "eval.json").write_text(json.dumps(res))
    status(f"exp3 eval: {len(res['keys'])} test calls x {len(cfgs)} configs ({time.time() - t0:.0f}s)")


def report():
    cfgs = {c["name"]: c for c in json.loads((RES / "configs.json").read_text())}
    ev = json.loads((RES / "eval.json").read_text())
    sm = json.loads((RES / "smoke.json").read_text())
    z = np.load(RES / "sens.npz")
    M = {n: np.array(v) for n, v in ev["mse"].items()}
    rng = np.random.default_rng(0)
    n = len(ev["keys"])
    idx = rng.integers(0, n, (10000, n))

    def ci(a, b):
        dd = np.median(a[idx], 1) - np.median(b[idx], 1)
        return float(np.median(a) - np.median(b)), [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]

    L = ["## exp3: GR00T N1.7 (LIBERO-10) 재사용 vs step 축소 (offline, 학습 없음)", "",
         f"조건: test {n} call(seed 1000 episode 10개, call 4개마다 1개 저장), GPU{ev['gpu']}(다른 사용자 작업과 공유, memory-only gate), eager, bf16, "
         f"call별 고정 noise, 기준 = 기본 4-step 출력. 오차 = 정규화 action chunk({sm['horizon']} step × {sum(sm['action_keys'].values())}차원) MSE. "
         f"DiT {sm['n_blocks']}층, step당 action head {sm['mac_per_step'] / 1e9:.2f} GMAC(그중 DiT 칸 {sm['mac_cells_sum'] / 1e9:.2f} G). "
         f"민감도는 seed 2000 episode의 train {len(z['keys'])} call.", "",
         "| config | 절감 | 중앙값 | 평균 | p90 | 같은 절감대 S보다 오차 작은 call | 중앙값 차 (− S) [95% CI] |", "|---|---|---|---|---|---|---|"]
    def near_S(sv):
        return "S3" if sv < 0.375 else "S2"
    rows = []
    for name, c in cfgs.items():
        v = M[name]
        r = {"name": name, "saved": c["saved"], "median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90))}
        if c["family"] != "S":
            sref = near_S(c["saved"])
            r["vs"] = sref
            r["win"] = float((v < M[sref]).mean())
            r["d"], r["ci"] = ci(v, M[sref])
        rows.append(r)
    for r in sorted(rows, key=lambda r: r["saved"]):
        w = f"{r['win'] * 100:.0f}% (vs {r['vs']})" if "win" in r else ""
        c_ = f"{r['d']:+.1e} [{r['ci'][0]:+.1e}, {r['ci'][1]:+.1e}]" if "d" in r else ""
        L.append(f"| {r['name']} | {r['saved'] * 100:.1f}% | {r['median']:.2e} | {r['mean']:.2e} | {r['p90']:.2e} | {w} | {c_} |")
    sP = np.nanmean(z["sens_P"], 0)
    L += ["", f"step 통째 재사용 민감도(train 평균): " + ", ".join(f"step {k} {sP[k]:.2e}" for k in range(1, N_STEPS)) + ".",
          f"P_1은 step {cfgs['P_1']['steps_reused']}를 재사용합니다."]
    (RES / "report.md").write_text("\n".join(L) + "\n")
    (RES / "report.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "sens", "eval", "report", "maps"])
    a = ap.parse_args()
    {"smoke": smoke, "sens": sens, "eval": evaluate, "report": report, "maps": build_maps}[a.cmd]()
