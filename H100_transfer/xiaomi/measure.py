"""Warm paired batch-one XR1 action-expert and full-policy wall-clock timing."""
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from action_reuse import ActionReuse
from calibrate import euler
from run_server import ROOT, load_model
from contextlib import nullcontext


@torch.inference_mode()
def main():
    modes=['S5','M40_N5','S3','S10','M40_N10','S6']
    defs={m:json.loads((ROOT/'maps'/f'{m}.json').read_text()) for m in modes if m.startswith('M')}
    holdout=sorted((ROOT/'runs/calibration_inputs').glob('*_5.pt'))[:5]
    model=load_model()
    engine=ActionReuse(model)
    contexts=[]
    for file in holdout:
        data=torch.load(file,map_location='cpu',weights_only=True)
        data={k:(v.to(model.device,dtype=model.dtype if v.is_floating_point() else v.dtype)
                 if isinstance(v,torch.Tensor) else v) for k,v in data.items()}
        captured={}
        orig=model.dit_forward
        def capture(**kw):
            if not captured: captured.update(kw)
            return orig(**kw)
        model.dit_forward=capture
        try:
            model(**data)
        finally:
            model.dit_forward=orig
        noise=captured.pop('noisy_action')
        captured.pop('t')
        contexts.append((file.name,data,noise,captured))
    rng=random.Random(413)
    counts={kind:{m:[] for m in modes} for kind in ['full_policy','expert_only']}
    other_processes=set()
    for rep in range(9):
        order=list(modes)
        rng.shuffle(order)
        for md in order:
            if md in defs:
                n=defs[md]['steps']
                plan=set(map(tuple,defs[md]['cells']))
            else:
                n=int(md[1:])
                plan=None
            for name,data,noise,ctx in contexts:
                for kind in counts:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    with engine.activate('reuse',plan) if plan is not None else nullcontext():
                        if kind=='full_policy': model(**data,num_steps=n).actions
                        else: euler(model,ctx,noise,n)
                    torch.cuda.synchronize()
                    if rep>0:
                        counts[kind][md].append((time.perf_counter()-start)*1000.)
        proc=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                            check=True,capture_output=True,text=True)
        import os
        other_processes.update(p.strip() for p in proc.stdout.splitlines() if p.strip()!=str(os.getpid()))
    result={'runs_per_mode':8*len(holdout),'warmup_runs_per_mode':len(holdout),
            'cases':[f.name for f in holdout],'other_compute_pids_observed':sorted(other_processes),
            'device':torch.cuda.get_device_name(),'results':{}}
    for kind, modes_data in counts.items():
        result['results'][kind]={m:{'median_ms':float(np.median(ts)),
                                    'p90_ms':float(np.percentile(ts,90)),'ms':ts} for m,ts in modes_data.items()}
    output=ROOT/'results/latency.json'
    temp=output.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(output)
    import sys
    subprocess.run([sys.executable,'write_report.py'],cwd=ROOT,check=True)


if __name__=='__main__':
    main()
