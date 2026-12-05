"""Two complete XR-1 policy requests per real RoboCasa task and condition."""
import ast
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor

from action_reuse import ActionReuse
from run_server import ROOT, load_model

MODES = ('S10', 'S6', 'M40_N10', 'S5', 'S3', 'M40_N5')
OBS = ROOT.parent/'groot16-robocasa/observations/heldout'
TARGET = ROOT/'results/latency_brief.json'
CAMERAS = ('video.res256_image_side_0', 'video.res256_image_side_1', 'video.res256_image_wrist_0')


def upstream_client():
    # Only the upstream CPU input builder/crop are needed; the separate simulator environment
    # provides MuJoCo and robosuite. Extract exact definitions from the pinned source.
    source = ROOT/'upstream/eval_robocasa/main.py'
    tree = ast.parse(source.read_text())
    constants = {'ROBOT_TYPE','ACTION_DIM','STATE_DIM'}
    functions = {'EvalClient','center_crop_pil','rgbs_to_pil_images'}
    nodes = []
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in functions:
            nodes.append(node)
        elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets):
            nodes.append(node)
    assert len(nodes) == len(constants) + len(functions)
    scope = dict(torch=torch,Image=Image,np=np)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
    return scope


def other_compute():
    data = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return [int(p) for p in data.split() if p.isdecimal() and int(p)!=os.getpid()]


def save(data):
    temp = TARGET.with_suffix('.tmp')
    with temp.open('w') as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write('\n')
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp,TARGET)


class LocalInference:
    def __init__(self, model, processor):
        self.model, self.processor = model, processor
        self.engine = ActionReuse(model)
        self.steps = 0
        self.plan = None
        self.counter = 0
        self.expert_start = torch.cuda.Event(enable_timing=True)
        self.expert_end = torch.cuda.Event(enable_timing=True)
        self.network_start = torch.cuda.Event(enable_timing=True)
        self.network_end = torch.cuda.Event(enable_timing=True)
        self.original = model.dit_forward

        def mark_first(*args, **kwargs):
            if self.counter == 0:
                self.expert_start.record()
            self.counter += 1
            return self.original(*args, **kwargs)
        model.dit_forward = mark_first

    def __call__(self, **data):
        self.counter = 0
        inputs = {k:(v.to(device=self.model.device,dtype=self.model.dtype if v.is_floating_point() else v.dtype)
                     if isinstance(v,torch.Tensor) else v) for k,v in data.items()}
        self.network_start.record()
        with self.engine.activate('reuse',self.plan) if self.plan is not None else nullcontext():
            actions = self.model(**inputs,num_steps=self.steps).actions
        self.expert_end.record()
        self.network_end.record()
        assert self.counter == self.steps
        return self.processor.decode_action(actions.cpu(),robot_type=data['task_id'])


@torch.inference_mode()
def main():
    if other_compute():
        raise RuntimeError('Another GPU compute process was running at entry')
    definitions = {m:json.loads((ROOT/'maps'/f'{m}.json').read_text()) for m in MODES if m.startswith('M')}
    task_ids = list(json.loads((ROOT.parent/'robocasa24.json').read_text())['task_horizons_Xiaomi'])
    files = {p.stem:p for p in OBS.glob('*.npz')}
    assert set(files)==set(task_ids) and len(files)==24
    snapshots = {}
    for task in task_ids:
        with np.load(files[task],allow_pickle=False) as data:
            images=np.stack([data[k] for k in CAMERAS])
            assert images.shape==(3,256,256,3) and images.dtype==np.uint8
            joints, fingers=data['state.joint_position'],data['state.gripper_qpos']
            assert joints.shape==(7,) and fingers.shape==(2,)
            snapshots[task]=(images,np.concatenate((joints,fingers[:1])),
                             str(data['annotation.human.action.task_description']))
    proc = AutoProcessor.from_pretrained(str(ROOT/'ckpt'),trust_remote_code=True,use_fast=False)
    model=load_model()
    xr=upstream_client()
    upstream=xr['EvalClient'].__new__(xr['EvalClient'])
    upstream.processor=proc
    infer=LocalInference(model,proc)
    upstream.client=infer
    data={'model':'Xiaomi-Robotics-1-RoboCasa','checkpoint_revision':'82b7c2210c1a39fca4a87e681cffbbed134ccde0',
          'device':torch.cuda.get_device_name(),'batch_size':1,'task_ids':task_ids,'seed':101,'policy_noise_seed':42,
          'warmups_per_mode':1,'repeats_per_task_per_mode':2,'expected_policy_calls':len(MODES)*len(task_ids)*2,
          'additional_rollouts':0,'inputs':'Existing seed-101 reset frames. PandaOmron side_0/side_1/wrist_0 are left/right/eye-in-hand, upright, previously resized 512→256. State is seven joint positions plus first gripper joint. XR-1 applies its native 95% central crop, prompt and processor.',
          'sample_order':'two passes of all 24 tasks; same saved observation per task and fixed noise in both passes',
          'policy_ms':'synchronized wall time: stored RGB/proprio/language → PIL + native crop, processor, GPU transfer, model incl VLM and expert, action CPU transfer and decode. Excludes file read, simulator and socket.',
          'expert_ms':'CUDA event interval in that same policy invocation, from first dit_forward to return of the full model after the final Euler update. Excludes VLM and pre-denoising setup.',
          'network_ms':'CUDA event interval from GPU model entry to returned normalized actions in same call, including VLM.',
          'conditions':{}}
    def run(task):
        images,state,instruction=snapshots[task]
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        transformed=xr['center_crop_pil'](xr['rgbs_to_pil_images'](images),0.95)
        actions=upstream(state,transformed,instruction)
        torch.cuda.synchronize()
        elapsed=(time.perf_counter_ns()-start)*1e-6
        assert actions.shape==(10,7) and np.isfinite(actions).all()
        return {'policy_ms':elapsed,'expert_ms':infer.expert_start.elapsed_time(infer.expert_end),
                'network_ms':infer.network_start.elapsed_time(infer.network_end),
                'action_sha256':hashlib.sha256(actions.tobytes()).hexdigest()}
    for mode in MODES:
        cfg=definitions.get(mode)
        infer.steps=cfg['steps'] if cfg else int(mode[1:])
        infer.plan=set(map(tuple,cfg['cells'])) if cfg else None
        assert not other_compute()
        run(task_ids[0])
        samples=[]
        for rep in [1,2]:
            assert not other_compute()
            for task in task_ids:
                result=run(task)
                samples.append(dict(task=task,repeat=rep,**result))
        assert not other_compute()
        assert len(samples)==48 and len({(s['task'],s['repeat']) for s in samples})==48
        repeat_matches=sum(samples[i]['action_sha256']==samples[i+24]['action_sha256'] for i in range(24))
        data['conditions'][mode]={'steps':infer.steps,'saved_map_cells':len(infer.plan or []),
                                  'warmups':1,'samples':samples,'identical_repeat_actions':repeat_matches,
                                  'median_ms':{key:statistics.median(s[key] for s in samples)
                                               for key in ('policy_ms','expert_ms','network_ms')}}
        save(data)
        print(mode,'48/48',data['conditions'][mode]['median_ms'],flush=True)
    assert sum(len(c['samples']) for c in data['conditions'].values())==288


if __name__=='__main__':
    main()
