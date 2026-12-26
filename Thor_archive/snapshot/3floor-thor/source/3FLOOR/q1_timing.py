"""Q1 module time breakdown (eager + compile) and per-policy expert latency.
Latency rule, strict (default): runs only when GPU1 has NO other process (gpu_gate.latency_ok); otherwise it records
"not measured" with the GPU state and exits 0.
--relaxed (user decision 2026-12-04 14:50): other processes may be resident on GPU1 if they show SM 0 %. Every timed
block is guarded by a ~2 Hz pmon monitor; a block during which another process had SM > 0 % is discarded, the job
waits until they are idle again (5-min re-check) and re-measures (up to 3 times, else kept and flagged "contended").

    python q1_timing.py [--n-obs 10] [--wait-min 0] [--relaxed]

eager  : torch.profiler over the 10-step denoise loop (batch 1). Expert layers run a timing copy of the layer forward
         with record_function ranges q1_norm / q1_qkv / q1_core / q1_oproj / q1_mlp / q1_resid; device (kernel) time and
         CPU time per range; plus CUDA-event wall time of the whole loop.
compile: (a) per-module microbenchmarks at the real shapes (batch 1, 50 action tokens, 968 prefix keys), eager vs
         torch.compile(mode="max-autotune-no-cudagraphs"); (b) the whole 10-step denoise loop compiled
         (mode="max-autotune") vs eager, CUDA-event wall time.
policies: eager wall time of the denoise loop for S / U / A / M configs of q4_configs.json (static maps really skip).
Results: results/q1_timing.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

import analyze as A
import gpu_gate
import x2core as X
from transformers.models.gemma import modeling_gemma as mg

RANGES = ("q1_norm", "q1_qkv", "q1_core", "q1_oproj", "q1_mlp", "q1_resid")
MON = None      # gpu_gate.OtherSMMonitor when --relaxed
RELAXED = False
BLOCKS = []     # per timed block: other-process SM max, retries


def wait_latency(tag="Q1 timing"):
    while True:
        ok, st = gpu_gate.latency_ok(relaxed=RELAXED)
        if ok:
            return st
        gpu_gate.status(f"{tag}: WAIT - GPU1 other process active (SM {st.get('other_sm_max', '?')}%) or present (strict rule); re-check in 5 min")
        time.sleep(300)


def guard(name, fn, retries=8):
    """Run one timed block; under --relaxed re-measure if another process used the SMs during it."""
    for attempt in range(retries + 1):
        torch.cuda.synchronize()
        t0 = time.time()
        out = fn()
        torch.cuda.synchronize()
        t1 = time.time()
        if MON is None:
            BLOCKS.append({"block": name, "attempt": attempt, "sec": round(t1 - t0, 2)})
            return out
        m, n = MON.window(t0, t1)
        rec = {"block": name, "attempt": attempt, "sec": round(t1 - t0, 2), "other_sm_max": m, "pmon_samples": n}
        BLOCKS.append(rec)
        if m is None:  # monitor gave no sample in time: keep, listed as unverified
            gpu_gate.status(f"Q1 timing: block {name} unverified (no pmon sample)")
            return out
        if m == 0:
            return out
        if attempt < retries:
            gpu_gate.status(f"Q1 timing: block {name} discarded (other-process SM max {m}%) -> retry {attempt + 1}/{retries}")
            ok, _ = gpu_gate.latency_ok(relaxed=True, samples=2, gap_s=1.0)  # short burst of the resident process?
            if not ok:
                wait_latency()
    rec["contended"] = True
    gpu_gate.status(f"Q1 timing: block {name} kept but flagged contended (other-process SM max {m}%)")
    return out


def timed_layer_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                        output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None,
                        adarms_cond=None, **kwargs):
    if not getattr(self, "_x2_expert", False):
        return X._ORIG["layer"](self, hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                                past_key_value=past_key_value, output_attentions=output_attentions, use_cache=use_cache,
                                cache_position=cache_position, position_embeddings=position_embeddings,
                                adarms_cond=adarms_cond, **kwargs)
    at = self.self_attn
    residual = hidden_states
    with record_function("q1_norm"):
        u, gate = self.input_layernorm(hidden_states, adarms_cond)
    input_shape = u.shape[:-1]
    hidden_shape = (*input_shape, -1, at.head_dim)
    with record_function("q1_qkv"):
        q = at.q_proj(u).view(hidden_shape).transpose(1, 2)
        k = at.k_proj(u).view(hidden_shape).transpose(1, 2)
        v = at.v_proj(u).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = mg.apply_rotary_pos_emb(q, k, cos, sin)
    with record_function("q1_core"):
        k = torch.cat([past_key_value[at.layer_idx][0], k], dim=2)
        v = torch.cat([past_key_value[at.layer_idx][1], v], dim=2)
        o, _ = mg.eager_attention_forward(at, q, k, v, attention_mask, dropout=0.0, scaling=at.scaling)
        o = o.reshape(*input_shape, -1).contiguous()
    with record_function("q1_oproj"):
        a = at.o_proj(o)
    with record_function("q1_resid"):
        hidden_states = mg._gated_residual(residual, a, gate)
    residual = hidden_states
    with record_function("q1_norm"):
        u2, gate = self.post_attention_layernorm(hidden_states, adarms_cond)
    with record_function("q1_mlp"):
        h = self.mlp(u2)
    with record_function("q1_resid"):
        hidden_states = mg._gated_residual(residual, h, gate)
    return (hidden_states,)


def cuda_time(fn, reps=20, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts)), float(np.percentile(ts, 90))


def eager_breakdown(policy, items):
    X.set_plan(active=False)
    orig = mg.GemmaDecoderLayer.forward
    mg.GemmaDecoderLayer.forward = timed_layer_forward
    try:
        agg = {r: {"device_ms": 0.0, "cpu_ms": 0.0} for r in RANGES}
        n = 0
        for i, (batch, noise) in enumerate(items):
            ps = X.prefix_state(policy, batch)
            X.denoise(policy, ps, noise.clone())  # warm
            torch.cuda.synchronize()

            def prof_one(ps=ps, noise=noise):
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    X.denoise(policy, ps, noise.clone())
                    torch.cuda.synchronize()
                return prof
            prof = guard(f"eager_prof_obs{i}", prof_one)
            for ev in prof.key_averages():
                if ev.key in agg:
                    agg[ev.key]["device_ms"] += getattr(ev, "device_time_total", getattr(ev, "cuda_time_total", 0)) / 1e3
                    agg[ev.key]["cpu_ms"] += ev.cpu_time_total / 1e3
            n += 1
        for r in agg:
            agg[r] = {k: v / n for k, v in agg[r].items()}
    finally:
        mg.GemmaDecoderLayer.forward = orig
    # wall time of the loop (no profiler), original layer forward through the x2core patch (inactive)
    walls = []
    for i, (batch, noise) in enumerate(items):
        ps = X.prefix_state(policy, batch)
        walls.append(guard(f"eager_wall_obs{i}", lambda: cuda_time(lambda: X.denoise(policy, ps, noise.clone()), reps=10)[0]))
    tot_dev = sum(v["device_ms"] for v in agg.values())
    return {"per_range_ms_per_chunk": agg, "device_ms_in_layers": tot_dev,
            "device_share": {r: agg[r]["device_ms"] / tot_dev for r in agg},
            "expert_wall_ms_median": float(np.median(walls)), "n_obs": n}


def compile_breakdown(policy, batch, noise):
    out = {}
    layer = policy.model.paligemma_with_expert.gemma_expert.model.layers[0]
    at = layer.self_attn
    dev, bf = "cuda", torch.bfloat16
    u = torch.randn(1, 50, 1024, device=dev, dtype=bf)
    cond = torch.randn(1, 1024, device=dev, dtype=torch.float32)
    q = torch.randn(1, 8, 50, 256, device=dev, dtype=bf)
    kv = torch.randn(1, 1, 1018, 256, device=dev, dtype=bf)
    mask = torch.zeros(1, 1, 50, 1018, device=dev, dtype=bf)
    o = torch.randn(1, 50, 2048, device=dev, dtype=bf)
    fns = {
        "norm": lambda: layer.input_layernorm(u, cond),
        "qkv": lambda: (at.q_proj(u), at.k_proj(u), at.v_proj(u)),
        "core": lambda: mg.eager_attention_forward(at, q, kv, kv, mask, dropout=0.0, scaling=at.scaling),
        "o_proj": lambda: at.o_proj(o),
        "mlp": lambda: layer.mlp(u),
    }
    with torch.inference_mode():
        for name, fn in fns.items():
            e = guard(f"micro_{name}_eager", lambda: cuda_time(fn, reps=200, warm=10)[0])
            try:
                cf = torch.compile(fn, mode="max-autotune-no-cudagraphs")
                for _ in range(3):
                    cf()
                c = guard(f"micro_{name}_compile", lambda: cuda_time(cf, reps=200, warm=10)[0])
            except Exception as ex:  # noqa: BLE001
                c = None
                out.setdefault("errors", {})[name] = str(ex)[:300]
            out[name] = {"eager_ms": e, "compile_ms": c}
        tot_e = sum(v["eager_ms"] for k, v in out.items() if k != "errors")
        tot_c = sum(v["compile_ms"] or 0 for k, v in out.items() if k != "errors")
        out["per_layer_sum"] = {"eager_ms": tot_e, "compile_ms": tot_c}
        out["share_eager"] = {k: v["eager_ms"] / tot_e for k, v in out.items() if isinstance(v, dict) and "eager_ms" in v and k != "per_layer_sum"}
        if tot_c:
            out["share_compile"] = {k: (v["compile_ms"] or 0) / tot_c for k, v in out.items() if isinstance(v, dict) and "compile_ms" in v and k not in ("per_layer_sum",)}
        # whole expert loop, eager vs compiled, through the functional wrapper (thor/pi05_reuse_map.py; same code as Thor)
        X.set_plan(active=False)
        import sys
        sys.path.insert(0, str(X.HERE / "thor"))
        import pi05_reuse_map as R
        imgs, im, tok, msk = X._inputs(policy, batch)
        cfgs = {c["name"]: c for c in json.loads((A.RES / "q4_configs.json").read_text())}
        loops = {}
        for name in ("S10", "S8", "S6", "S4", "U_r4", "M_40", "M_60"):
            if name.startswith("S"):
                rmap = {"num_steps": int(name[1:]), "map": {}}
            elif name in cfgs:
                mp = {}
                for k, l, m in cfgs[name]["plan"]:
                    mp.setdefault(str(k), {}).setdefault(str(l), []).append(m)
                rmap = {"num_steps": 10, "map": mp}
            else:
                continue
            for mode in (None, "max-autotune"):
                key = mode or "eager"
                try:
                    torch._dynamo.reset()
                    R.apply_reuse_map(policy, rmap, compile_mode=mode)
                    mdl = policy.model
                    ppm, pkv = mdl._reuse_prefix_fn(imgs, im, tok, msk)
                    t0 = time.time()
                    for _ in range(3):
                        mdl._reuse_expert_fn(ppm, pkv, noise.clone())
                    torch.cuda.synchronize()
                    warm_s = time.time() - t0
                    loops.setdefault(name, {})[key] = {"expert_ms": guard(f"loop_{name}_{key}", lambda: cuda_time(lambda: mdl._reuse_expert_fn(ppm, pkv, noise.clone()), reps=20)[0]),
                                                       "warmup_s": warm_s}
                except Exception as ex:  # noqa: BLE001
                    loops.setdefault(name, {})[key] = {"error": str(ex)[:300]}
                R.remove_reuse_map(policy)
        out["expert_loop_wrapper"] = loops
    return out


def policy_latency(policy, items):
    cfgs = {c["name"]: c for c in json.loads((A.RES / "q4_configs.json").read_text())}
    names = [n for n in ("S9", "S8", "S6", "S4", "U_r2", "U_r4", "U_r6", "A_r5", "A_r6", "M_20", "M_40", "M_60") if n in cfgs]
    res = {}
    for name in ["base"] + names:
        ts = []
        for j, (batch, noise) in enumerate(items):
            ps = X.prefix_state(policy, batch)
            if name == "base":
                X.set_plan(active=False)
                f = lambda: X.denoise(policy, ps, noise.clone())  # noqa: E731
            elif cfgs[name]["family"] == "S":
                X.set_plan(active=False)
                f = lambda: X.denoise(policy, ps, noise.clone(), num_steps=cfgs[name]["steps"])  # noqa: E731
            else:
                plan = cfgs[name]["plan"]
                def f(plan=plan):
                    X.set_plan(plan=plan)
                    return X.denoise(policy, ps, noise.clone())
            ts.append(guard(f"policy_{name}_obs{j}", lambda: cuda_time(f, reps=10)[0]))
        res[name] = {"expert_ms_median": float(np.median(ts)), "saved_nominal": cfgs[name]["saved_nominal"] if name in cfgs else 0.0}
    b = res["base"]["expert_ms_median"]
    for v in res.values():
        v["time_saved"] = 1 - v["expert_ms_median"] / b
    X.set_plan(active=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-obs", type=int, default=10)
    ap.add_argument("--wait-min", type=int, default=0, help="wait up to N minutes for a GPU1 without other processes")
    ap.add_argument("--mem-cap-gib", type=float, default=0, help="cap this process's PyTorch allocator (protect resident jobs)")
    ap.add_argument("--relaxed", action="store_true", help="allow other processes resident on GPU1 if they show SM 0%% (guarded per block)")
    a = ap.parse_args()
    global MON, RELAXED
    RELAXED = a.relaxed
    outf = A.RES / "q1_timing.json"
    deadline = time.time() + 60 * a.wait_min
    while True:
        ok, st = gpu_gate.latency_ok(relaxed=RELAXED)
        if ok or time.time() > deadline:
            break
        gpu_gate.status("Q1 timing: WAIT - " + (f"other process on GPU1 active (SM {st.get('other_sm_max')}%, relaxed rule)" if RELAXED
                                                else "other processes on GPU1 (strict latency rule)") + "; re-check in 5 min")
        time.sleep(300)
    if not ok:
        outf.write_text(json.dumps({"measured": False, "reason": "other process on GPU1 active (relaxed rule)" if RELAXED else "other processes on GPU1",
                                    "gpu_state": st}, indent=1))
        gpu_gate.status(f"Q1 timing: NOT measured (other procs on GPU1: {[p['user'] for p in st['other_procs']]})")
        return
    gpu_gate.wait_idle("Q1 timing")
    if RELAXED:
        MON = gpu_gate.OtherSMMonitor()
        gpu_gate.status(f"Q1 timing: START (relaxed rule; resident other procs: {[(p['user'], p['mem_mb']) for p in st['other_procs']]})")
    X.set_determinism()
    if a.mem_cap_gib:
        torch.cuda.set_per_process_memory_fraction(a.mem_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    policy, *_ = X.build_policy()
    split = json.loads((A.RES / "split.json").read_text())
    ents = split["test"][: a.n_obs]
    items = []
    for e in ents:
        inp, noise, _ = X.load_call(e)
        items.append((X.unpack_batch(inp), noise.cuda()))
    res = {"measured": True, "conditions": {"gpu": torch.cuda.get_device_name(0), "batch": 1, "n_obs": len(items),
                                            "gpu_state_before": st,
                                            "latency_rule": ("relaxed: other processes resident on GPU1 (memory only) allowed; every timed block "
                                                             "guarded by ~2 Hz pmon, re-measured if another process had SM > 0 %") if RELAXED
                                            else "strict: no other process on GPU1",
                                            "mem_cap_gib": a.mem_cap_gib or None,
                                            "pmon_monitor": "nvidia-smi pmon -c 1 every 0.5 s in a background thread" if RELAXED else None,
                                            "resident_other_procs": [{"user": p["user"], "mem_mb": p["mem_mb"]} for p in st["other_procs"]]}}
    with torch.inference_mode():
        res["eager"] = eager_breakdown(policy, items)
        gpu_gate.status("Q1 timing: eager breakdown done")
        if (A.RES / "q4_configs.json").exists():
            res["policies_eager"] = policy_latency(policy, items)
            gpu_gate.status("Q1 timing: policy latency done")
    res["compile"] = compile_breakdown(policy, *items[0])
    ok2, st2 = gpu_gate.latency_ok(relaxed=RELAXED)
    res["conditions"]["gpu_state_after"] = st2
    res["conditions"]["no_other_procs_after" if not RELAXED else "others_idle_after"] = ok2
    res["conditions"]["max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    res["conditions"]["blocks"] = BLOCKS
    res["conditions"]["blocks_discarded"] = sum(1 for b in BLOCKS if b.get("other_sm_max") not in (0, None) and not b.get("contended"))
    res["conditions"]["blocks_contended_kept"] = [b["block"] for b in BLOCKS if b.get("contended")]
    res["conditions"]["blocks_unverified"] = [b["block"] for b in BLOCKS if RELAXED and b.get("other_sm_max") is None]
    outf.write_text(json.dumps(res, indent=1))
    if MON:
        MON.close()
    gpu_gate.status(f"Q1 timing: DONE ({'relaxed' if RELAXED else 'strict'} rule; others idle/absent after: {ok2}; "
                    f"discarded blocks {res['conditions']['blocks_discarded']}, contended kept {res['conditions']['blocks_contended_kept']})")


if __name__ == "__main__":
    main()
