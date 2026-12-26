"""Expose the pinned GR00T PandaOmron simulator via a private inherited pipe."""
import argparse
import hashlib
import json
from multiprocessing.connection import Connection
import random
from pathlib import Path
import traceback

import gymnasium
import numpy as np
import robocasa.utils.gym_utils.gymnasium_groot

ROOT = Path(__file__).resolve().parent
TASKS = json.loads((ROOT.parent / 'robocasa24.json').read_text())['task_horizons_Xiaomi']
LANG = 'annotation.human.action.task_description'

def filtered(obs):
    return {k:v for k,v in obs.items() if k.startswith(('state.', 'video.res256')) or k == LANG}

def reset(task, seed):
    random.seed(seed)
    np.random.seed(seed)
    env = gymnasium.make(f'robocasa_panda_omron/{task}_PandaOmron_Env', seed=seed, disable_env_checker=True)
    obs, _ = env.reset(seed=seed)
    digest = hashlib.sha256(env.unwrapped.env.sim.get_state().flatten().tobytes()).hexdigest()
    return env, filtered(obs), digest

def encode(obs):
    return {k: v if isinstance(v,str) else (v.dtype.str,v.shape,np.ascontiguousarray(v).tobytes()) for k,v in obs.items()}

def collect():
    # One state per independently seeded task; do not reuse evaluation seed 0.
    for pool,seed,subset in [('calibration',100,list(TASKS)[:20]),('heldout',101,list(TASKS))]:
        dest = ROOT/'observations'/pool
        dest.mkdir(exist_ok=True,parents=True)
        for i,task in enumerate(subset):
            file = dest/(task+'.npz')
            if file.exists(): continue
            env,obs,digest = reset(task,seed)
            try:
                np.savez_compressed(file,**obs,noise_seed=100000*seed+1000*i,initial_state_digest=digest)
            finally:
                env.close()
            print(pool,task,flush=True)

def serve(fd):
    env = None
    with Connection(fd) as conn:
        try:
            while True:
                msg=conn.recv()
                if msg is None: break
                if 'reset' in msg:
                    if env: env.close()
                    task,seed=msg['reset']
                    env,obs,initial=reset(task,seed)
                    steps,success,done=0,False,False
                else:
                    for action in msg['chunk']:
                        obs,_,term,trunc,info=env.step({k:np.asarray(v,dtype=np.float32) for k,v in action.items()})
                        steps+=1
                        success=bool(info['success'])
                        done=success or term or trunc or steps>=TASKS[task]
                        if done:break
                conn.send((encode(filtered(obs)),steps,success,done,initial))
        except EOFError:
            pass
        except Exception:
            conn.send({'error':traceback.format_exc()})
            raise
        finally:
            if env: env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fd',type=int)
    args=p.parse_args()
    collect() if args.fd is None else serve(args.fd)
