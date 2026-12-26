"""Check model-smoke records after two closed-loop episodes."""
import json
from pathlib import Path
import sys

import numpy as np

out, pair = Path(sys.argv[1]), sys.argv[2]
work = out / "smoke" / pair
identifier = "libero_spatial_t00_i00"
plan = json.loads((out / "map-index.json").read_text())
results = {}
for condition in ("dense", "th0.78"):
    row = json.loads((work / "eval" / condition / f"{identifier}.json").read_text())
    digest = None if condition == "dense" else plan[f"{pair}/maps/{condition}.json"]["sha256"]
    assert row["condition"] == condition and row["job"]["id"] == identifier
    assert row["job"]["init"] == 0 and 0 < row["steps_env"] <= 280
    assert row["map_sha256"] == digest and row["steps_native"] == (10 if pair == "pi-libero" else 4)
    assert type(row["success"]) is bool and row["calls"] > 0
    assert len(row["first_action_sha256"]) == 64
    results[condition] = {key: row[key] for key in
                          ("success", "steps_env", "calls", "first_action_sha256", "initial_observation")}
with np.load(work / "latency_inputs" / f"{identifier}.npz", allow_pickle=False) as raw:
    assert int(raw["noise_seed"]) == 1000000
    for camera in ("image", "wrist"):
        rgb = raw[camera]
        assert rgb.shape == (256, 256, 3) and rgb.dtype == np.uint8 and np.ptp(rgb) > 0
    assert all(np.isfinite(raw[key]).all() for key in ("pos", "quat", "gripper"))
print(json.dumps({"pair": pair, "seed": 1000000, "results": results}, indent=2))
