"""Confirm the Round 2 environment matches the original measurement."""
import json
import os
from pathlib import Path

out = Path(os.environ["TH_OUT"])
prior = json.loads((out / "provenance/baseline-formal-run-settings.json").read_text())
current = json.loads((out / "logs/formal-run-settings.json").read_text())
for key in ("clock_limits_hz", "clock_policy", "cpu_clock_limits_khz", "device", "power_mode"):
    if prior[key] != current[key]:
        raise RuntimeError(f"Baseline settings differ: {key}")
for name, digest in prior["provenance_sha256"].items():
    if name != "code-sha256.txt" and digest != current["provenance_sha256"][name]:
        raise RuntimeError(f"Baseline input/runtime hash differs: {name}")
print("Baseline and Round 2 match in device, power mode, clock bounds, source revisions, checkpoints and environments.")
