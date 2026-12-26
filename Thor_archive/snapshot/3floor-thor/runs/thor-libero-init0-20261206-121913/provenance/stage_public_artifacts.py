import hashlib
import json
import os
from pathlib import Path
import re
import shutil

base = Path(os.environ["TH_REPO"]) / "Threshold_based/5090"
project = Path(os.environ["TH_PROJECT"])
out = Path(os.environ["TH_OUT"])
rep = base / "reproduction"
lower = base / "additional_th084_th078"
driver = lower / "reproduction/th-cosine-5090-084-078"
pair_specs = {"pi-libero": (10, 18), "gr00t-libero": (4, 32)}
groups = (
    (base, ("0.98", "0.96", "0.94")),
    (base / "additional_th092_th090", ("0.92", "0.90")),
    (base / "additional_th088_th086", ("0.88", "0.86")),
    (lower, ("0.84", "0.82", "0.80", "0.78")),
)
counts = {
    "pi-libero": (157, 212, 231, 247, 256, 264, 265, 277, 278, 283, 288),
    "gr00t-libero": (47, 81, 105, 119, 130, 138, 145, 147, 158, 164, 169),
}
thresholds = tuple(th for _, values in groups for th in values)

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected reference source: {old}")
    return text.replace(old, new, 1)

def write(dest, text):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")

for name in ("cosine_pilot.py", "robocasa24.json"):
    shutil.copyfile(rep / name, project / name)
# runner.py imports the shared RoboCasa task list even when only LIBERO is selected.
groot = project / "groot/n16"
groot.mkdir(parents=True, exist_ok=True)
for name in ("execution.py", "reuse.py", "simulation.py", "sim_env.py", "measure_latency.py"):
    shutil.copyfile(rep / "groot/n16" / name, groot / name)

pi_path = Path("cosine-pilot/pi05-libero/run.py")
pi_text, edits = re.subn(r"^TOKENIZER = .*?$", 'TOKENIZER = os.environ["TH_PI_TOKENIZER"]',
                        (rep / pi_path).read_text(), flags=re.M)
if edits != 1:
    raise ValueError("Unexpected tokenizer binding")
write(project / pi_path, pi_text)

text = (driver / "runner.py").read_text()
text = replace_once(text, 'TH_G_EXT = ("0.84", "0.82", "0.80", "0.78")', f"TH_G_EXT = {thresholds!r}")
text = replace_once(text, "product(tasks, (20, 21) if profile else range(10))",
                    "product(tasks, (20, 21) if profile else (0,))")
text = replace_once(text, '    "gr00t-robocasa": (4, 32, TH_G),\n    "xiaomi-robocasa": (5, 36, TH_X),\n', "")
write(out / "runner.py", text)

text = (driver / "time_5090.py").read_text()
text = replace_once(text, "len(jobs) != 130", "len(jobs) != 13")
text = replace_once(text, "all 130 eval episodes", "all 13 Thor eval episodes")
write(out / "time_5090.py", text)

text = (driver / "component/measure_component.py").read_text()
text = replace_once(text, 'NATIVE = PROJECT / "th-cosine-native-results"', "NATIVE = EXTENSION")
modes = ("dense", *(f"th{th}" for th in thresholds))
text = replace_once(text, 'CONDITIONS = dict.fromkeys(("th0.84", "th0.82", "th0.80", "th0.78"), EXTENSION)',
                    f"CONDITIONS = dict.fromkeys({modes!r}, EXTENSION)")
write(out / "component/measure_component.py", text)

published = json.loads((lower / "plan.json").read_text())
expected = {pair: [job for job in published[pair]["eval"] if job["init"] == 0] for pair in pair_specs}
assert all(len(jobs) == 13 for jobs in expected.values())
write(out / "expected_eval.json", json.dumps(expected, indent=2) + "\n")

map_index = {}
for folder, values in groups:
    manifest = json.loads((folder / "artifact_manifest.json").read_text())
    for pair, (steps, layers) in pair_specs.items():
        for th in values:
            rel = Path(pair) / "maps" / f"th{th}.json"
            data = (folder / rel).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            entry = manifest["files"][rel.as_posix()]
            if (digest, len(data)) != (entry["sha256"], entry["bytes"]):
                raise ValueError(f"Map digest or size mismatch: {rel}")
            obj = json.loads(data)
            cells = obj["plan"]
            wanted = counts[pair][thresholds.index(th)]
            if (obj["pair"], obj["steps"], obj["layers"], str(obj["threshold"]), len(cells)) != (
                pair, steps, layers, th, wanted
            ):
                raise ValueError(f"Map identity mismatch: {rel}")
            if len({tuple(cell) for cell in cells}) != wanted or any(
                not (0 < step < steps and 0 <= layer < layers and branch in ("attn", "mlp"))
                for step, layer, branch in cells
            ):
                raise ValueError(f"Invalid map cell: {rel}")
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            map_index[rel.as_posix()] = {
                "source": (folder / rel).relative_to(base.parents[1]).as_posix(),
                "sha256": digest, "reused_cells": wanted,
            }
assert len(map_index) == 22
write(out / "map-index.json", json.dumps(map_index, indent=2) + "\n")
