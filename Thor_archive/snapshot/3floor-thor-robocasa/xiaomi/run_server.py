"""Serve a local simulator over a user-private UNIX socket."""
import argparse
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import time
from threading import Lock, Thread

import numpy as np
import torch
from transformers import AutoModel
from action_reuse import ActionReuse

ROOT = Path(__file__).resolve().parent


def load_model():
    model = AutoModel.from_pretrained(str(ROOT/'ckpt'), trust_remote_code=True,
                                      attn_implementation='flash_attention_2', dtype=torch.bfloat16)
    return model.eval().to(device='cuda', dtype=torch.bfloat16)


def to_device(arrays, model):
    inputs = {}
    for k, v in arrays.items():
        if isinstance(v, np.ndarray):
            val = torch.from_numpy(v)
            v = val.to(device=model.device, dtype=model.dtype if val.is_floating_point() else val.dtype)
        inputs[k] = v
    return inputs


@torch.inference_mode()
def serve():
    os.umask(0o077)
    socket_dir = ROOT / 'run_socket'
    socket_dir.mkdir(exist_ok=True, mode=0o700)
    path = socket_dir/'model'
    model = load_model()
    engine = ActionReuse(model)
    maps = {}
    gpu_lock = Lock()
    @torch.inference_mode()
    def handle(client):
        with client:
            while True:
                try:
                    variant, arrays = client.recv()
                except EOFError:
                    break
                if variant == 'calibrate_N5':
                    from calibrate import calibrate
                    try:
                        with gpu_lock, torch.inference_mode():
                            calibrate(model, n=5, batch=12)
                            torch.cuda.empty_cache()
                        client.send(('done', 0))
                    except Exception as e:
                        import traceback
                        traceback.print_exc()
                        client.send((f'{type(e).__name__}: {e}', 0))
                    continue
                inputs = to_device(arrays, model)
                if variant.startswith('S') and variant[1:].isdigit():
                    steps = int(variant[1:])
                    plan = None
                else:
                    if variant not in maps:
                        definition = json.loads((ROOT/'maps'/f'{variant}.json').read_text())
                        maps[variant] = (definition['steps'], {tuple(c) for c in definition['cells']})
                    steps, plan = maps[variant]
                with gpu_lock:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    if plan is None:
                        out = model(**inputs, num_steps=steps).actions
                    else:
                        with engine.activate('reuse', plan):
                            out = model(**inputs, num_steps=steps).actions
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - start) * 1000
                array = out.float().cpu().numpy()
                client.send(((array.shape, array.tobytes()), dt))
    with Listener(str(path), family="AF_UNIX", backlog=16) as server:
        print("ready", flush=True)
        while True:
            Thread(target=handle, args=(server.accept(),), daemon=True).start()

if __name__ == "__main__":
    serve()
