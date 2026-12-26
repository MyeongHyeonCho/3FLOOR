"""Check the actual rollout simulator's headless camera and step protocol."""

from contextlib import suppress
import hashlib
import json
from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def receive(connection):
    if not connection.poll(60):
        raise TimeoutError("LIBERO simulator did not respond within 60 seconds")
    message = connection.recv()
    if isinstance(message, dict):
        raise RuntimeError(message["error"])
    return message


def validate_observation(raw):
    cameras = {}
    for name in ("image", "wrist"):
        frame = raw[name]
        assert frame.shape == (256, 256, 3), (name, frame.shape)
        assert frame.dtype == np.uint8 and np.ptp(frame) > 0, (name, frame.dtype)
        cameras[name] = hashlib.sha256(frame.tobytes()).hexdigest()
    for name, shape in (("pos", (3,)), ("quat", (4,)), ("gripper", (2,))):
        assert raw[name].shape == shape and np.isfinite(raw[name]).all(), name
    assert isinstance(raw["prompt"], str) and raw["prompt"].strip()
    return cameras


def main():
    worker = Path(os.environ["TH_PROJECT"]) / "groot/n16/simulation.py"
    parent, child = Pipe()
    with subprocess.Popen(
        [sys.executable, "-u", str(worker), str(child.fileno())],
        pass_fds=(child.fileno(),),
    ) as process:
        child.close()
        try:
            for suite, task, seed, horizon in (
                ("libero_spatial", 0, 1000, 280),
                ("libero_10", 9, 5900, 520),
            ):
                parent.send((suite, task, 0, seed, False))
                raw, step, limit, done, success, trace = receive(parent)
                initial_cameras = validate_observation(raw)
                assert (step, limit, done, success, trace) == (0, horizon, False, False, None)
                parent.send([np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)])
                raw, step, limit, done, success, trace = receive(parent)
                stepped_cameras = validate_observation(raw)
                assert (step, limit, done, success, trace) == (1, horizon, False, False, None)
                print(json.dumps(dict(suite=suite, task=task, init=0, seed=seed, horizon=horizon,
                                      step=step, success=success, description=raw["prompt"],
                                      initial_camera_sha256=initial_cameras,
                                      stepped_camera_sha256=stepped_cameras)), flush=True)

            maps = Path(f"/proc/{process.pid}/maps").read_text()
            libraries = sorted({line.split()[-1] for line in maps.splitlines() if "libEGL" in line})
            print(json.dumps(dict(mujoco_gl=os.environ["MUJOCO_GL"],
                                  egl_libraries=libraries)), flush=True)
            assert any("libEGL_nvidia" in library for library in libraries), libraries
        finally:
            with suppress(BrokenPipeError, ConnectionResetError):
                parent.send(None)
            parent.close()
            process.wait(timeout=15)
        assert process.returncode == 0, process.returncode


if __name__ == "__main__":
    main()
