"""Serial GPU timing on three real, held-out RoboCasa observations (batch one)."""
import json
import math
import statistics
from measure_latency import assert_isolated
import time
import numpy as np
import torch
from run import ROOT, MODELDIR, OUT, EmbodimentTag, Gr00tPolicy, ReuseController, nested, config, core

def numbers(a):
    return {'mean':statistics.mean(a),'median':statistics.median(a),'p90':float(np.percentile(a,90))}

@torch.inference_mode()
def main():
    assert_isolated()
    obs_files=sorted((ROOT/'observations/heldout').glob('*.npz'))[::8]
    if len(obs_files)!=3: raise ValueError('Three fixed observations required')
    device=torch.device('cuda:0')
    policy=Gr00tPolicy(EmbodimentTag.ROBOCASA_PANDA_OMRON,str(MODELDIR),device=device)
    controller=ReuseController(policy.model.action_head)
    obs=[]
    for p in obs_files:
        with np.load(p,allow_pickle=False) as f: obs.append(nested(f,policy))
    events={k:torch.cuda.Event(enable_timing=True) for k in ('begin','end','prefix_start','prefix_end','expert_start','expert_end')}
    prefix=policy.model.backbone
    def prefix_start(*unused):events['prefix_start'].record()
    def prefix_end(*unused):events['prefix_end'].record()
    before=prefix.register_forward_pre_hook(prefix_start)
    after=prefix.register_forward_hook(prefix_end)
    head=policy.model.action_head
    forward=head.get_action
    def timed(*args,**kw):
        events['expert_start'].record()
        result=forward(*args,**kw)
        events['expert_end'].record()
        return result
    head.get_action=timed
    out={'device':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,'batch_size':1,'warmup':5,'measured':50,'files':[p.name for p in obs_files],'definitions':{'prefix':'GPU events across Eagle backbone.forward','expert':'GPU events across action_head.get_action, including feature encoding and denoising','policy_wall':'wall-clock policy.get_action incl CPU pre/post and CUDA synchronize','policy_stream':'CUDA elapsed between policy entry and synchronize; can include device idle time while waiting for CPU'},'conditions':{}}
    try:
        for name in ['base10','S6','M_40','native4','S2','N4_native_M_40']:
            assert_isolated()
            cfg=config(name)
            controller.configure(cfg['steps'],cfg['plan'])
            vals={k:[] for k in out['definitions']}
            for i in range(55):
                controller.begin(99000+i)
                torch.cuda.synchronize()
                t=time.perf_counter()
                events['begin'].record()
                pred,_=policy.get_action(obs[i%3])
                events['end'].record()
                torch.cuda.synchronize()
                wall=1000*(time.perf_counter()-t)
                if controller.reused!=len(cfg['plan']): raise ValueError('Map application mismatch')
                if i>=5:
                    vals['policy_wall'].append(wall)
                    vals['policy_stream'].append(events['begin'].elapsed_time(events['end']))
                    vals['prefix'].append(events['prefix_start'].elapsed_time(events['prefix_end']))
                    vals['expert'].append(events['expert_start'].elapsed_time(events['expert_end']))
            assert_isolated()
            out['conditions'][name]={'ms':{k:numbers(v) for k,v in vals.items()},'samples_ms':vals}
            core.save(OUT/'latency.json',out)
    finally:
        head.get_action=forward
        before.remove()
        after.remove()
if __name__=='__main__':main()
