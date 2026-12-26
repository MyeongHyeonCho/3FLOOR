"""Tiny dry run (allowed while waiting for an idle GPU): bit-exactness of the hooked path and of the offline driver,
reproduction of the saved rollout chunk, batch-size effect, one reuse smoke test. Writes results/dryrun_check.json."""

import json

import torch

import x2core as X

X.set_determinism()
policy, *_ = X.build_policy()
idx = [c for c in json.load(open(X.HERE / "obs/index.json"))["calls"]] if (X.HERE / "obs/index.json").exists() else None
d = torch.load(X.HERE / "obs/libero_spatial_t0_i0.pt", weights_only=False)
res = {"meta": {k: v for k, v in d["meta"].items() if k != "gpu_state_before"}}
c0 = d["calls"][0]
batch = X.unpack_batch(c0["inputs"])
noise = c0["noise"].cuda()
with torch.inference_mode():
    res["exact"] = X.check_exact(policy, batch, noise)
    # offline batch-1 reproduces the chunk saved during the rollout?
    X.set_plan(active=True)
    ps = X.prefix_state(policy, batch)
    x = X.denoise(policy, ps, noise.clone())
    res["rollout_chunk_reproduced"] = bool(torch.equal(X.chunk_from_x(x).cpu(), c0["action_ref"]))
    res["rollout_chunk_maxabs"] = float((X.chunk_from_x(x).cpu() - c0["action_ref"]).abs().max())
    # batch of 4 calls vs one by one
    calls = d["calls"][:4]
    bb = X.collate([X.unpack_batch(c["inputs"]) for c in calls])
    nb = torch.cat([c["noise"] for c in calls]).cuda()
    xb = X.denoise(policy, X.prefix_state(policy, bb), nb.clone())
    single = torch.cat([X.denoise(policy, X.prefix_state(policy, X.unpack_batch(c["inputs"])), c["noise"].cuda()) for c in calls])
    res["batch4_vs_single_mse"] = [float(v) for v in X.mse(X.chunk_from_x(xb), X.chunk_from_x(single))]
    res["batch4_vs_single_equal"] = bool(torch.equal(xb, single))
    # reuse smoke: attn of all layers at step 1 -> reused count and output change
    plan = [(1, l, "attn") for l in range(18)]
    X.set_plan(plan=plan)
    xr = X.denoise(policy, ps, noise.clone())
    res["smoke_plan_attn_step1_reused"] = sum(X.CTX.reuse_count.values())
    res["smoke_plan_mse_vs_base"] = float(X.mse(X.chunk_from_x(xr), X.chunk_from_x(x))[0])
    res["smoke_plan_saved_fraction"] = X.saved_fraction(plan)
    X.set_plan(active=False)
res["max_mem_alloc_GB"] = torch.cuda.max_memory_allocated() / 1e9
res["flops"] = X.FLOPS
(X.HERE / "results").mkdir(exist_ok=True)
(X.HERE / "results/dryrun_check.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
