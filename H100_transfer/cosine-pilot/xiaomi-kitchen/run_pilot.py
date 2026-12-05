"""Record every dense five-step XR-1 policy call of one live RoboCasa rollout."""
import json
from multiprocessing import connection
from pathlib import Path
import os
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
XR = ROOT / "xiaomi"
sys.path[:0] = [str(ROOT), str(XR)]
TASK = "PnPCounterToCab"
SEED = 0
DENOISING = 5


def serve(socket):
    import torch
    from run_server import load_model, to_device

    torch.set_float32_matmul_precision("highest")
    model = load_model()
    from cosine_pilot import BranchCosineRecorder
    modules = [(i, branch, getattr(layer, branch))
               for i, layer in enumerate(model.dit.layers) for branch in ("attn", "mlp")]
    temp = OUT / "samples.partial.csv"
    with (torch.inference_mode(), connection.Listener(socket, family="AF_UNIX") as listener,
          BranchCosineRecorder(modules, DENOISING, temp) as recorder):
        def forward(inputs):
            return model(**inputs, num_steps=DENOISING).actions
        observed = recorder.wrap(forward)
        print("Listening", flush=True)
        with listener.accept() as client:
            while True:
                try:
                    mode, arrays = client.recv()
                except EOFError:
                    break
                assert mode == "S5" and arrays["seed"] == 42
                inputs = to_device(arrays, model)
                start = time.monotonic()
                result = observed(inputs).float().cpu().numpy()
                duration = (time.monotonic() - start) * 1000
                client.send(((result.shape, result.tobytes()), duration))
        print("Completed policy calls", recorder.calls, flush=True)
    episode = json.loads((OUT / "episode.json").read_text())
    if episode["calls"] != recorder.calls or not recorder.calls:
        raise RuntimeError("Simulation call count differs from capture")
    temp.replace(OUT / "samples.csv")
    original = json.loads((XR / "runs/eval/S5" / f"{TASK}_{SEED}.json").read_text())
    meta = {
        "model": "Xiaomi-Robotics-1", "checkpoint": "XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa",
        "checkpoint_revision": "82b7c2210c1a39fca4a87e681cffbbed134ccde0",
        "benchmark": "RoboCasa Kitchen v0.2", "task": TASK, "seed": SEED,
        "source": "fresh closed-loop rollout", "steps": DENOISING, "denoising_steps": DENOISING,
        "noise_seed_per_policy_call": 42, "layers": len(model.dit.layers), "branches": ["attn", "mlp"],
        "calls": episode["calls"], "env_steps": episode["steps"], "success": episode["success"],
        "elapsed_seconds": episode["wall_seconds"], "elapsed_scope": "closed-loop episode including probe overhead",
        "expected_rows": int(recorder.calls * len(modules) * DENOISING * (DENOISING - 1) // 2),
        "instruction": episode["instruction"],
        "initial_state_sha256": episode["initial_state_sha256"],
        "initial_rgb_state_sha256": episode["initial_rgb_state_sha256"],
        "original_dense_run_state_hash_match": original["initial_state_sha256"] == episode["initial_state_sha256"],
        "original_dense_run_rgb_state_hash_match": original["initial_rgb_state_sha256"] == episode["initial_rgb_state_sha256"],
        "branch_tensors": "DiT attention o_proj or MLP down_proj, before timestep gate and residual",
        "hardware": torch.cuda.get_device_name(), "dtype": str(model.dtype),
        "cosine_compute_dtype": "float32; elementwise dot products and norms over all query tokens and hidden dimensions",
        "csv_indexing": "zero-based within the episode, layers and denoising steps; each ref_step < step",
    }
    staged = OUT / "metadata.partial.json"
    staged.write_text(json.dumps(meta, indent=2) + "\n")
    staged.replace(OUT / "metadata.json")


def simulate(socket):
    from transformers import AutoProcessor
    from run_sim import LocalClient, episode, xr
    proc = AutoProcessor.from_pretrained(str(XR / "ckpt"), trust_remote_code=True, use_fast=False)
    policy = xr.EvalClient.__new__(xr.EvalClient)
    policy.processor = proc
    wait_until = time.monotonic() + 240
    while True:
        try:
            client = connection.Client(socket, family="AF_UNIX")
            break
        except (FileNotFoundError, ConnectionRefusedError):
            if time.monotonic() >= wait_until:
                raise
            time.sleep(.5)
    with client:
        policy.client = LocalClient(proc, client)
        policy.client.variant = "S5"
        start = time.monotonic()
        data = episode(TASK, SEED, "S5", policy, OUT)
        data["wall_seconds"] = time.monotonic() - start
        (OUT / "episode.json").write_text(json.dumps(data, indent=2) + "\n")
        print("Episode", data["success"], data["steps"], data["calls"], flush=True)


if __name__ == "__main__":
    {"serve": serve, "simulate": simulate}[sys.argv[1]](sys.argv[2])
