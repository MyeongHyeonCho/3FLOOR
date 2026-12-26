#!/usr/bin/env python3
"""Validate measured data, accounting identities and disclosure metadata on CPU."""
import argparse
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]

def check_tree(node):
    inc=float(node['inclusive_ms']); exc=float(node['exclusive_ms'])
    if not math.isfinite(inc) or inc<0 or exc<-.05:
        raise ValueError(f"Invalid interval: {node['name']}")
    children=node.get('children',[])
    if not math.isclose(inc, exc+sum(c['inclusive_ms'] for c in children),abs_tol=.05):
        raise ValueError(f"Non-additive hierarchy: {node['name']}")
    for child in children: check_tree(child)
    return 1+sum(count_tree(c) for c in children)

def count_tree(node):
    return 1+sum(count_tree(c) for c in node.get('children',[]))

def validate(path):
    d=json.loads(path.read_text())
    if d['status']!='measured': raise ValueError(f"{path.name}: status={d['status']}, measurement incomplete")
    samples=d['end_to_end']['wall_ms']
    if len(samples)<30 or not all(math.isfinite(x) and x>0 for x in samples):
        raise ValueError("Invalid/insufficient baseline samples")
    if len(samples)!=len(d['end_to_end']['device_ms']): raise ValueError('Sample counts disagree')
    if not math.isclose(statistics.mean(samples),d['statistics']['mean_ms'],abs_tol=1e-8):
        raise ValueError('Published mean differs from raw observations')
    counts={k:check_tree(d[k]) for k in ('hierarchy','coarse_hierarchy')}
    if len(d.get('steps',[])) != d['metadata']['denoise_steps']:
        raise ValueError('Observed denoising step count differs from requested native NFE')
    for eq in d['output_equivalence'].values():
        if not all(x['allclose'] for x in eq): raise ValueError('Instrumented output mismatch')
    nfe={x['value'] for x in d['sweeps'] if x['parameter']=='denoise_steps'}
    if nfe!={1,2,4,8,10}: raise ValueError('NFE sweep incomplete')
    if not d.get('operators') or not d.get('torch_profile',{}).get('kernel_count',0):
        raise ValueError('CUDA operator/kernel trace missing')
    if not all(x.get('finite') for x in d['output_sanity']): raise ValueError('Invalid output')
    return {'model':d['model']['id'],'baseline_samples':len(samples),'hierarchy_nodes':counts,
            'denoise_steps':len(d['steps']),'sweep_cases':len(d['sweeps']),'valid':True}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('files',nargs='*',type=Path)
    args=parser.parse_args()
    files=args.files or [ROOT/'results/pi05.json',ROOT/'results/groot_n17.json']
    reports=[]
    for file in files:
        reports.append(validate(file))
    print(json.dumps(reports,indent=2))
    (ROOT/'reports/data_validation.json').write_text(json.dumps(reports,indent=2))
