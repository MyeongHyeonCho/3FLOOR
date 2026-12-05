"""Measure single-cell action-chunk MSE on 20 held-out calibration calls, fit guarded maps."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from action_reuse import ActionReuse
from run_server import ROOT, load_model


def expand_first(tensor, n):
    return tensor.expand(n, *tensor.shape[1:])


def duplicate_context(static, batch):
    return {
        'action_mask': expand_first(static['action_mask'], batch),
        'state_embed': expand_first(static['state_embed'], batch),
        'position_embeds': tuple(expand_first(t, batch) for t in static['position_embeds']),
        'past_key_values': [(expand_first(k, batch), expand_first(v, batch))
                            for k, v in static['past_key_values']],
        'attn_mask': expand_first(static['attn_mask'], batch),
    }


def euler(model, static, noise, steps, first_step=0, snapshots=None):
    x = noise
    for k in range(first_step, steps):
        if snapshots is not None:
            snapshots[k] = x
        t = x.new_ones((x.shape[0], 1, 1)) * k / steps
        x = x + model.dit_forward(noisy_action=x, t=t, **static) * (1.0 / steps)
    return x


def dense_cost(module):
    return sum(m.in_features*m.out_features for m in module.modules() if isinstance(m, nn.Linear))


def macs(model, context):
    layer = model.dit.layers[0]
    q, kv = context['attn_mask'].shape[-2:]
    width = layer.attn.o_proj.in_features
    branches = np.array([dense_cost(layer.attn)*q + 2*width*q*kv, dense_cost(layer.mlp)*q])
    horizon = context['action_mask'].shape[1]
    extra = horizon * (dense_cost(model.action_projector) + dense_cost(model.action_output_layer))
    extra += dense_cost(model.t_embedder) + dense_cost(model.t_projector)
    return branches, len(model.dit.layers) * branches.sum() + extra


@torch.inference_mode()
def sensitivity(model, engine, file, steps, batch):
    device = model.device
    data = torch.load(file, map_location='cpu', weights_only=True)
    data = {k: (v.to(device, dtype=model.dtype if v.is_floating_point() else v.dtype)
                if isinstance(v, torch.Tensor) else v) for k, v in data.items()}
    captured = {}
    orig = model.dit_forward
    def capture(**args):
        if not captured:
            captured.update(args)
        return orig(**args)
    model.dit_forward = capture
    try:
        truth = model(**data, num_steps=steps).actions
    finally:
        model.dit_forward = orig
    noise = captured.pop('noisy_action')
    captured.pop('t')
    assert torch.equal(euler(model, captured, noise, steps), truth), 'Could not replay official denoising path.'
    single_normalized = truth[0, :, :7].float()
    static = duplicate_context(captured, batch)
    slots = {}
    with engine.activate('capture', {}):
        clean = euler(model, static, expand_first(noise, batch), steps, snapshots=slots)
        prev = dict(engine.last)
    baseline_error = (clean[0, :, :7].float()-single_normalized).square().mean().item()
    sens = np.full((steps, len(engine.branches)), np.nan)
    for k in range(1, steps-1):
        for start in range(0, len(engine.branches), batch):
            choices = list(range(start, min(start+batch, len(engine.branches))))
            overrides = {(k, br):[(row, prev[k-1, br][row:row+1])] for row, br in enumerate(choices)}
            with engine.activate('intervene', overrides):
                engine.step = k-1
                pred = euler(model, static, slots[k], steps, first_step=k)
            delta = pred[:len(choices), :, :7].float() - clean[:len(choices), :, :7].float()
            sens[k, choices] = delta.square().mean((1, 2)).cpu().numpy()
    branches, total = macs(model, captured)
    return sens, branches, total, baseline_error


def make_map(steps, mean_sensitivity, costs, total, target):
    # Enumeration is exact here because N=5 has only three interior steps.
    # This is equivalent to 3FLOOR's per-(layer,module) run-length DP.
    interior = range(1, steps-1)
    allowed = [t for n in range(len(interior)+1) for t in itertools.combinations(interior, n)
               if all(not ({k, k+1, k+2} <= set(t)) for k in interior)]
    scores = mean_sensitivity / (np.nanmedian(mean_sensitivity)+1e-30)
    branch_cost = np.resize(costs, scores.shape[1])
    weights = branch_cost / costs[1]
    def build(lam):
        selected = []
        for b in range(scores.shape[1]):
            selected.extend((k,b) for k in min(allowed, key=lambda t:
                            sum(scores[k,b]-lam*weights[b] for k in t)))
        return sorted(selected)
    def fraction(cells):
        return sum(branch_cost[b] for _,b in cells)/(steps*total)
    max_feasible = max(len(t) for t in allowed)*sum(branch_cost)/(steps*total)
    budget = min(target, max_feasible)
    hi = 1.
    while fraction(build(hi)) < budget-1e-9:
        hi *= 4
    lo = 0.
    for _ in range(60):
        mid = (lo+hi)/2
        if fraction(build(mid)) >= budget-1e-9:
            hi = mid
        else:
            lo = mid
    cells = build(hi)
    return dict(steps=steps, cells=cells, requested_saving=target, saved_expert_mac=fraction(cells),
                max_guarded_saving=max_feasible, mean_branch_mac=costs.tolist(), mean_step_mac=float(total),
                branch_id='2*layer + (0: attention with output projection, 1: MLP)', max_consecutive=2)


def calibrate(model, n=5, batch=12):
    path = ROOT/'runs/calibration_inputs'
    files = sorted(path.glob('*.pt'))
    if len(files)<20:
        raise ValueError(f'Require 20 closed-loop calibration inputs; found {len(files)}.')
    # Round-robin over calibration task, then call. The split excludes evaluation seed 0.
    groups = defaultdict(list)
    for f in files:
        groups[f.stem.rsplit('_',2)[0]].append(f)
    files = [f for row in itertools.zip_longest(*groups.values()) for f in row if f is not None][:20]
    output = ROOT/'maps'
    output.mkdir(exist_ok=True)
    units = output/'units'
    units.mkdir(exist_ok=True)
    engine = ActionReuse(model)
    records=[]
    for f in files:
        unit = units / f'{n}_{batch}_{f.stem}.npz'
        if not unit.is_file():
            sens,cost,total,error = sensitivity(model, engine, f, n, batch)
            np.savez_compressed(unit, sensitivity=sens, cost=cost, total=total, batch_vs_single_mse=error)
        print('calibration', f.name, flush=True)
        records.append(np.load(unit))
    sens = np.stack([r['sensitivity'] for r in records])
    mean_sens = np.full(sens.shape[1:], np.nan)
    mean_sens[1:-1] = sens[:,1:-1].mean(0)
    costs = np.mean([r['cost'] for r in records],axis=0)
    total = np.mean([r['total'] for r in records])
    for target in [0.2,0.4]:
        result=make_map(n,mean_sens,costs,total,target)
        result['calibration_calls']=[f.name for f in files]
        result['max_batch_vs_single_mse']=max(float(r['batch_vs_single_mse']) for r in records)
        result['batch_size']=batch
        (output/f'M{int(target*100)}_N{n}.json').write_text(json.dumps(result,indent=2)+'\n')
        print('map saved', target, result['saved_expert_mac'], flush=True)
    if n == 5:
        calibrate(model, n=10, batch=batch)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=5)
    p.add_argument('--batch',type=int,default=12)
    a=p.parse_args()
    with torch.inference_mode():
        calibrate(load_model(),a.steps,a.batch)
