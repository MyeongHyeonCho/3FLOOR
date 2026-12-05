import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from run_sim import ROOT, xr
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('task');a=p.parse_args()
random.seed(0);np.random.seed(0);torch.manual_seed(0)
env=xr.create_env(a.task,seed=0)
try:
    env.reset()
    ctrl=env.robots[0].composite_controller
    arm=ctrl.part_controllers[ctrl.arms[0]]
    base=np.eye(4);base[:3,:3],base[:3,3]=arm.origin_ori,arm.origin_pos
    rgb,state,_=xr.render_obs(env,xr.camera_names,base)
    p=ROOT/'reset_audit';p.mkdir(exist_ok=True)
    (p/(a.run+'.xml')).write_text(env.sim.model.get_xml())
    (p/(a.run+'.json')).write_text(json.dumps(env.get_ep_meta(),default=str))
    rgb_2,_,_=xr.render_obs(env,xr.camera_names,base)
    print('initial',hashlib.sha256(rgb.tobytes()+state.tobytes()).hexdigest(),'second render changed',np.sum(rgb_2!=rgb))
    np.savez_compressed(p/(a.run+'.npz'),rgb=rgb,state=state,qpos=env.sim.get_state().flatten())
finally: env.close()
