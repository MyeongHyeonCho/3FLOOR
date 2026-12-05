"""Recheck the one rollout whose initial camera observation hash differed."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent
PAIR = "gr00t-libero"
CONDITION = "th0.80"
EPISODE = "libero_spatial_t00_i05"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def main():
    finding = ROOT / "initial-observation-recheck.json"
    recheck = ROOT / "initial_observation_recheck"
    relative = Path(PAIR) / "eval" / CONDITION / f"{EPISODE}.json"
    target = ROOT / relative
    if finding.is_file():
        evidence = read(finding)
        installed_sha = sha256(target.read_bytes()).hexdigest()
        expected_sha = evidence["replay_record_sha256"] if evidence["accepted_replay"] else evidence["original_record_sha256"]
        if installed_sha != expected_sha:
            replay = (recheck / relative).read_bytes()
            if (not evidence["accepted_replay"] or installed_sha != evidence["original_record_sha256"]
                    or sha256(replay).hexdigest() != expected_sha):
                raise ValueError("Installed rollout record disagrees with the recorded recheck")
            write(target, replay)
        print(finding, flush=True)
        return
    original_bytes = target.read_bytes()
    original = json.loads(original_bytes)
    dense = read(ROOT / PAIR / "eval" / "dense" / relative.name)
    timing = read(ROOT / PAIR / "latency" / f"{CONDITION}.json")
    sample, = [row for row in timing["samples"] if row["episode_id"] == EPISODE]
    if sample["initial_observation_sha256"] != dense["initial_observation"]:
        raise ValueError("The camera reference differs from the official replay input")
    if original["initial_observation"] == dense["initial_observation"]:
        raise ValueError("Expected the original observation mismatch before rechecking")

    reuse_file = Path(PAIR) / "maps" / f"{CONDITION}.json"
    (recheck / reuse_file).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / reuse_file, recheck / reuse_file)
    subprocess.run(["bash", str(ROOT / "run-pair-5090.sh"), "eval", PAIR, "--out", str(recheck),
                    "--condition", CONDITION, "--only", EPISODE], check=True)

    replay_bytes = (recheck / relative).read_bytes()
    replay = json.loads(replay_bytes)
    fields = ("job", "condition", "map_sha256", "initial_state", "instruction", "gpu_uuid", "steps")
    if any(replay[key] != original[key] for key in fields):
        raise ValueError("The camera recheck used a different rollout configuration")
    accepted = (replay["initial_observation"] == dense["initial_observation"] and
                replay["first_action_sha256"] == sample["action_sha256"])
    output = {
        "pair": PAIR, "condition": CONDITION, "episode": EPISODE,
        "selection_rule": "Use the single isolated rerun if its initial observation and first action match the fixed-input reference; ignore the success flag when selecting the record.",
        "reference_observation_sha256": dense["initial_observation"],
        "reference_mapped_action_sha256": sample["action_sha256"],
        "accepted_replay": accepted,
        "original_record_sha256": sha256(original_bytes).hexdigest(),
        "replay_record_sha256": sha256(replay_bytes).hexdigest(),
        "original_record": original, "replay_record": replay,
    }
    write(finding, (json.dumps(output, ensure_ascii=False, indent=2) + "\n").encode())
    if accepted:
        write(target, replay_bytes)
    print(f"Isolated observation recheck accepted={accepted}; original and replay outcomes "
          f"{original['success']}/{replay['success']}", flush=True)


if __name__ == "__main__":
    main()
