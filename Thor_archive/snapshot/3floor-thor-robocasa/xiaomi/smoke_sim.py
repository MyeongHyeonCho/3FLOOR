from run_sim import xr, ROOT
import numpy as np
from transformers import AutoProcessor
p = AutoProcessor.from_pretrained(str(ROOT/'ckpt'), trust_remote_code=True, use_fast=False)
e = xr.create_env('OpenDrawer', seed=0)
try:
    e.reset()
    a = e.robots[0].composite_controller
    arm = a.part_controllers[a.arms[0]]
    base = np.eye(4)
    base[:3,:3], base[:3,3] = arm.origin_ori, arm.origin_pos
    rgb, state, _ = xr.render_obs(e, xr.camera_names, base)
    print('EGL smoke', rgb.shape, state.shape, e.get_ep_meta()['lang'])
finally:
    e.close()
