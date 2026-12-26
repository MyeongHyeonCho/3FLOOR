"""Run paired GR00T N1.6 Kitchen-24 calibration and rollouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Lock
import fcntl
import hashlib
import json
import os
from pathlib import Path
from multiprocessing import Pipe
import subprocess
from types import SimpleNamespace
import time

import numpy as np
import torch
import calibrate as core
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy, MessageType, _rec_to_dtype
from reuse import ReuseController

ROOT = Path(__file__).resolve().parent
TASKS = json.loads((ROOT.parent/'robocasa24.json').read_text())['task_horizons_Xiaomi']
OUT = ROOT/'results'
core.OUT = OUT/'calibration'
MODELDIR = ROOT/'checkpoints/GR00T-N1.6-3B'

def nested(obs,policy):
    result = {}
    for modality, config in policy.modality_configs.items():
        if modality not in ('language','video','state'): continue
        if modality == 'language':
            result[modality] = {key:[[str(obs[key])]] for key in config.modality_keys}
        else:
            result[modality] = {}
            for key in config.modality_keys:
                a=np.asarray(obs[f'{modality}.{key}'])
                if modality=='state': a=a.astype(np.float32)
                result[modality][key]=a[None,None]
    return result

class CasaBatch(core.Batch):
    def __init__(self, policy, controller, paths):
        examples=[]
        self.seeds=[]
        self.controller=controller
        for path in paths:
            with np.load(path,allow_pickle=False) as source:
                obs=nested(source,policy)
                self.seeds.append(int(source['noise_seed']))
            single,=policy._unbatch_observation(obs)
            item=policy._to_vla_step_data(single)
            examples.append(policy.processor([{'type':MessageType.EPISODE_STEP.value,'content':item}]))
        inputs=_rec_to_dtype(policy.collate_fn(examples),dtype=torch.bfloat16)
        backbone_in,action_in=policy.model.prepare_input(**inputs)
        backbone_out=policy.model.backbone(backbone_in)
        encoded=controller.head._encode_features(backbone_out,action_in)
        self.features=dict(backbone_features=encoded.backbone_features,state_features=encoded.state_features,embodiment_id=action_in.embodiment_id,backbone_output=backbone_out)
        self.horizon=len(policy.modality_configs['action'].delta_indices)
        params=policy.processor.state_action_processor.norm_params[policy.embodiment_tag.value]['action']
        self.width=sum(int(params[key]['dim'].item()) for key in policy.modality_configs['action'].modality_keys)
        if (self.horizon,self.width)!=(16,12): raise ValueError((self.horizon,self.width))

def fit(policy,ctrl,args):
    paths=sorted((ROOT/'observations/calibration').glob('*.npz'))
    if len(paths)!=20: raise RuntimeError(f'Expected 20 calibration tasks, found {len(paths)}')
    for steps in args.steps:
        opts=SimpleNamespace(suite='kitchen24',steps=steps)
        parts=[]
        for offset in range(0,len(paths),args.batch):
            samples=paths[offset:offset+args.batch]
            stored=core.sensitivity_paths(opts.suite,steps,offset)
            p=core.read(stored) if stored.is_file() else {}
            ids=[s.name for s in samples]
            if not p.get('complete'):
                batch=CasaBatch(policy,ctrl,samples)
                core.sensitivity_batch(batch,ids,opts,offset)
                del batch
                p=core.read(stored)
            if p['paths']!=ids:raise ValueError('Saved calibration batch identity differs')
            parts.append(p)
        scores=np.zeros((steps,len(ctrl.blocks),2))
        for k in range(1,steps):
            for l in range(len(ctrl.blocks)):
                for b,name in enumerate(core.BRANCHES):
                    vals=[v for p in parts for v in p['rows'][f'{k},{l},{name}']]
                    if len(vals)!=len(paths): raise ValueError('Incomplete sensitivity grid')
                    scores[k,l,b]=np.mean(vals)
        weights=[len(p['paths']) for p in parts]
        macs=np.average([p['branch_macs'] for p in parts],axis=0,weights=weights)
        total=np.average([p['total_step_macs'] for p in parts],weights=weights)
        core.write_maps(scores,macs,total,len(paths),core.OUT/'maps',native_steps=4)
        print('MAPS READY',steps,flush=True)

def config(name):
    if name in ('base10','S6','native4','S2'):
        return {'steps':{'base10':10,'S6':6,'native4':4,'S2':2}[name],'plan':[]}
    return core.read(core.OUT/'maps'/f'{name}.json')

def replay(policy,ctrl,configs):
    paths=sorted((ROOT/'observations/heldout').glob('*.npz'))
    if len(paths)!=24:raise RuntimeError('24 held-out tasks required')
    rows=[]
    for path in paths:
        batch=CasaBatch(policy,ctrl,[path])
        ctrl.configure(10,[])
        base=batch.run()
        ctrl.configure(4,[])
        native=batch.run()
        for name in configs:
            p=config(name)
            ctrl.configure(p['steps'],p['plan'])
            result=batch.run()
            row={'task':path.stem,'condition':name,'mse_vs_10':core.row_mse(result,base)[0],'mse_vs_native4':core.row_mse(result,native)[0],'reuse_count':ctrl.reused}
            if ctrl.reused!=len(p['plan']):raise ValueError(row)
            rows.append(row)
    core.save(OUT/'heldout.json',rows)

@torch.inference_mode()
def run_episode(pipe,policy,ctrl,name,cfg,task,seed,model_lock):
    pipe.send({'reset':[task,seed]})
    calls=0
    initial_rgb=None
    instruction=None
    durations=[]
    started=time.monotonic()
    while True:
        msg=pipe.recv()
        if isinstance(msg,dict): raise RuntimeError(msg['error'])
        obs,step,success,done,digest=msg
        if done:break
        obs={k:v if isinstance(v,str) else np.frombuffer(v[2],dtype=v[0]).reshape(v[1]).copy() for k,v in obs.items()}
        if calls==0:
            initial_rgb=hashlib.sha256(b"".join(obs[k].tobytes() for k in sorted(obs) if k.startswith("video."))).hexdigest()
            instruction=obs["annotation.human.action.task_description"]
        paired_seed=100000*seed+1000*list(TASKS).index(task)+calls
        with model_lock:
            ctrl.begin(paired_seed)
            start=time.perf_counter()
            pred,_=policy.get_action(nested(obs,policy))
            durations.append(1000*(time.perf_counter()-start))
            if ctrl.reused!=len(cfg['plan']): raise ValueError('Mismatch in observed reuse count')
        if any(not np.isfinite(v).all() or v.shape[1]<8 for v in pred.values()):raise ValueError('Invalid policy actions')
        chunk=[{f'action.{k}':v[0,i].tolist() for k,v in pred.items()} for i in range(8)]
        calls+=1
        pipe.send({'chunk':chunk})
    return dict(task=task,seed=seed,condition=name,steps=cfg['steps'],initial_state_sha256=digest,initial_rgb_sha256=initial_rgb,instruction=instruction,success=bool(success),env_steps=step,calls=calls,reused_cells_per_call=len(cfg['plan']),env_horizon=TASKS[task],query_wall_ms=durations,wall_s=time.monotonic()-started)

def close_sim(pipe,process):
    try:pipe.send(None)
    except (EOFError,OSError):pass
    pipe.close()
    process.wait()

def rollout(policy,ctrl,args):
    output=OUT/'episodes.jsonl'
    model_lock, file_lock=Lock(),Lock()
    with ExitStack() as stack:
        stream=stack.enter_context(output.open('a+'))
        fcntl.flock(stream,fcntl.LOCK_EX)
        stream.seek(0)
        records=[json.loads(line) for line in stream]
        seen={(r['task'],r['seed'],r['condition']) for r in records}
        hashes={(r['task'],r['seed']):r['initial_state_sha256'] for r in records}
        pipes=[]
        for _ in range(args.workers):
            pipe,child=Pipe()
            proc=subprocess.Popen(['bash','-c','source "$1"; rc_sim "$2" --fd "$3"','sim',str(ROOT/'sim_env.sh'),str(ROOT/'sim_worker.py'),str(child.fileno())],pass_fds=[child.fileno()])
            child.close()
            stack.callback(close_sim,pipe,proc)
            pipes.append(pipe)
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=len(pipes)))
        def work(pipe,tasks,seed,name,cfg):
            for task in tasks:
                record=run_episode(pipe,policy,ctrl,name,cfg,task,seed,model_lock)
                with file_lock:
                    old=hashes.setdefault((task,seed),record['initial_state_sha256'])
                    if old!=record['initial_state_sha256']:raise ValueError('Initial states differ across paired arms')
                    stream.write(json.dumps(record)+'\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                    print(name,task,seed,record['success'],record['env_steps'],flush=True)
        for seed in args.seeds:
            for name in args.conditions:
                cfg=config(name)
                ctrl.configure(cfg['steps'],cfg['plan'])
                pending=[t for t in TASKS if (t,seed,name) not in seen]
                futures=[pool.submit(work,pipe,pending[i::len(pipes)],seed,name,cfg) for i,pipe in enumerate(pipes)]
                for f in futures:f.result()

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['calibrate','rollout','replay','smoke'])
    parser.add_argument('--steps',type=int,nargs='+',default=[10,4])
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--workers',choices=(1,2),type=int,default=2)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--conditions',nargs='+',default=['base10','S6','M_40','native4'])
    args=parser.parse_args()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    policy=Gr00tPolicy(EmbodimentTag.ROBOCASA_PANDA_OMRON,str(MODELDIR),device=args.device)
    ctrl=ReuseController(policy.model.action_head)
    if args.command=='calibrate':fit(policy,ctrl,args)
    elif args.command=='replay':replay(policy,ctrl,args.conditions)
    elif args.command=='rollout':rollout(policy,ctrl,args)
    else:
        path=sorted((ROOT/'observations/calibration').glob('*.npz'))[0]
        with np.load(path,allow_pickle=False) as src:
            policy.check_observation(nested(src,policy))
        b=CasaBatch(policy,ctrl,[path])
        result=b.run()
        print('real observation',path.name,result.shape,float(result.abs().mean()),flush=True)
if __name__=='__main__':
    main()
