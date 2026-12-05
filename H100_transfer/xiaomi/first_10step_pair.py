from pathlib import Path
import json
import os
import sys
import time
import multiprocessing.connection as ipc
from transformers import AutoProcessor
from run_sim import ROOT, xr, LocalClient, episode

task='TurnOnSinkFaucet'
proc=AutoProcessor.from_pretrained(str(ROOT/'ckpt'),trust_remote_code=True,use_fast=False)
policy=xr.EvalClient.__new__(xr.EvalClient)
policy.processor=proc
policy.client=LocalClient(proc,ipc.Client(str(ROOT/'run_socket/model'),family='AF_UNIX'))
for mode in ('S10','M40_N10','S6'):
    policy.client.variant=mode
    path=ROOT/'runs/eval'/mode/(task+'_0.json')
    if path.exists(): continue
    start=time.monotonic()
    d=episode(task,0,mode,policy,ROOT/'runs')
    d['wall_seconds']=time.monotonic()-start
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d)+'\n')
    os.replace(tmp,path)
    print(mode,task,d['success'],d['steps'],flush=True)
policy.client.endpoint.close()
