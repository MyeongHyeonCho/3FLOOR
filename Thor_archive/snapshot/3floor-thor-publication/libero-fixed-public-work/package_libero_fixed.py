"""Validate and stage the publication files for a completed Thor LIBERO fixed-clock replay."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import tarfile


PAIRS = {"pi-libero": 10, "gr00t-libero": 4}
STAGES = ("plain", "profiled")
MODES = ("dense", *(f"th0.{value}" for value in range(98, 77, -2)))
REPEATS = (1, 2, 3)
TASKS = 13
CALLS_PER_PASS = TASKS * len(MODES) * len(REPEATS)
REPLAY_FIELDS = ("noise_seed", "action_sha256", "initial_observation_sha256")
VALIDATION = ("clock-verification.json", "verification-latency.json")
TELEMETRY = (
    "logs/clock-limits-start.json", "logs/clock-limits-end.json", "logs/clocks.csv",
    "logs/host-start.txt", "logs/tegrastats.log", "logs/code-sha256.txt", "logs/run.log",
    "clock-coverage-by-call.csv",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(valid, message):
    if not valid:
        raise ValueError(message)


def manifest(data):
    return {name.removeprefix("./"): digest for digest, name in
            (line.split("  ", 1) for line in data.decode().splitlines())}


def checked_file(root, name, sums):
    data = (root / name).read_bytes()
    if sums is not None:
        require(sha(data) == sums.get(name), f"SHA-256 mismatch for {name} under {root}")
    return data


def source_identity(source, pair, metadata):
    provenance = source / "provenance"
    result_manifest = (provenance / "result-files.sha256").read_bytes()
    source_manifest = (provenance / "source-files.sha256").read_bytes()
    results = manifest(result_manifest)
    sources = manifest(source_manifest)
    maps = json.loads(checked_file(source, "map-index.json", sources))
    mode_info = {}
    npz = {}
    for key, digest in metadata["snapshot_sha256"].items():
        raw = checked_file(source, f"{pair}/latency_inputs/{key}.npz", results)
        require(sha(raw) == digest, f"Dense snapshot differs for {pair}/{key}")
        npz[key] = sha(raw)
    require(len(npz) == TASKS, f"Expected {TASKS} Dense input snapshots for {pair}")
    for mode in MODES:
        digest = None
        cells = 0
        if mode != "dense":
            name = f"{pair}/maps/{mode}.json"
            original_map = checked_file(source, name, sources)
            obj = json.loads(original_map)
            digest = sha(original_map)
            cells = len(obj["plan"])
            require((digest, cells, obj["pair"], str(obj["threshold"])) ==
                    (maps[name]["sha256"], maps[name]["reused_cells"], pair, mode[2:]),
                    f"Original map inconsistent for {pair}/{mode}")
        require((digest, cells) == (metadata["map_sha256"][mode], metadata["reused_cells"][mode]),
                f"Fixed replay map differs for {pair}/{mode}")
        same_call_inputs = []
        for name in (f"{pair}/latency/{mode}.json", f"component/{pair}/{mode}.json"):
            original = json.loads(checked_file(source, name, results))
            require((original["pair"], original["condition"], original["map_sha256"],
                     original["reused_cells_per_call"], original["steps"], original["batch_size"],
                     original["n"], original["input_manifest_sha256"])
                    == (pair, mode, digest, cells, PAIRS[pair], 1, TASKS, metadata["input_manifest_sha256"]),
                    f"Original replay metadata inconsistent for {name}")
            identity = {row["episode_id"]: tuple(row[field] for field in REPLAY_FIELDS)
                        for row in original["samples"]}
            require(len(original["samples"]) == TASKS and identity.keys() == npz.keys(),
                    f"Wrong original task keys for {name}")
            same_call_inputs.append(identity)
        require(same_call_inputs[0] == same_call_inputs[1], f"Original timing passes disagree for {pair}/{mode}")
        mode_info.update({(key, mode): (*identity, npz[key])
                          for key, identity in same_call_inputs[0].items()})
    return mode_info, {
        "result_manifest_sha256": sha(result_manifest),
        "source_manifest_sha256": sha(source_manifest),
    }


def check_pass(record, metadata, pass_name, repeat, original, pair):
    require((record["run"], record["stage"], record["repeat"]) == (metadata, pass_name, repeat),
            f"Repeat metadata differs for {pair}/{pass_name}/{repeat}")
    order, previous_end = [], 0
    for position, call in enumerate(record["samples"]):
        key = (call["episode_id"], call["condition"])
        ident = tuple(call[field] for field in (*REPLAY_FIELDS, "snapshot_sha256"))
        require(ident == original.get(key), f"Original observation, seed, or action differs: {pair}/{key}")
        require((call["order_position"], call["condition_position"]) == divmod(position, len(MODES)),
                f"Invalid repeat order positions for {pair}/{key}")
        start, stop = call["started_ns"], call["stopped_ns"]
        require(isinstance(start, int) and isinstance(stop, int) and previous_end < start < stop
                and isclose(call["e2e_ms"], (stop - start) / 1e6, rel_tol=1e-12),
                f"Invalid E2E duration or timestamp order for {pair}/{key}")
        previous_end = stop
        if pass_name == "plain":
            require(not {"vlm_ms", "dit_ms", "dit_step_ms"}.intersection(call),
                    f"Uninstrumented pass carries instrumented timing for {pair}/{key}")
        else:
            steps = call["dit_step_ms"]
            require(len(steps) == PAIRS[pair] and all(isfinite(t) and t > 0 for t in [call["vlm_ms"], *steps])
                    and isclose(sum(steps), call["dit_ms"], rel_tol=1e-12)
                    and call["e2e_ms"] + 0.001 >= call["vlm_ms"] + call["dit_ms"],
                    f"Invalid action or VLM event times for {pair}/{key}")
        order.append(key)
    require(len(order) == len(original) and set(order) == set(original) and len(order) == TASKS * len(MODES),
            f"Incomplete or duplicate sample keys for {pair}/{pass_name}/{repeat}")
    return order


def check_model(run, source, sums, pair, verification, summary):
    names = ["metadata.json", *(f"{stage}/repeat-{i:02d}.json" for stage in STAGES for i in REPEATS)]
    inputs = {name: checked_file(run, f"{pair}/{name}", sums) for name in names}
    metadata = json.loads(inputs["metadata.json"])
    require((metadata["pair"], metadata["source_run"], metadata["steps"], metadata["jobs"], metadata["repeats"],
             metadata["warmups_per_mode_per_pass"], metadata["batch_size"], tuple(metadata["map_sha256"]),
             metadata["clock_limits"])
            == (pair, source.name, PAIRS[pair], TASKS, len(REPEATS), 3, 1, MODES, verification["fixed_clock_setpoints"]),
            f"Unexpected fixed-clock replay metadata for {pair}")
    original, original_sums = source_identity(source, pair, metadata)
    accumulated = {mode: {field: [] for field in ("e2e", "profiled_e2e", "vlm", "dit")} for mode in MODES}
    for repeat in REPEATS:
        orders = []
        for stage in STAGES:
            record = json.loads(inputs[f"{stage}/repeat-{repeat:02d}.json"])
            orders.append(check_pass(record, metadata, stage, repeat, original, pair))
            for call in record["samples"]:
                by_mode = accumulated[call["condition"]]
                if stage == "plain":
                    by_mode["e2e"].append(call["e2e_ms"])
                else:
                    by_mode["profiled_e2e"].append(call["e2e_ms"])
                    by_mode["vlm"].append(call["vlm_ms"])
                    by_mode["dit"].append(call["dit_ms"])
        require(orders[0] == orders[1], f"Clean and profiled replay order differs for {pair} repeat {repeat}")
    require(tuple(row["condition"] for row in summary) == MODES,
            f"Unexpected condition sequence in the verified summary for {pair}")
    for row in summary:
        for field, values in accumulated[row["condition"]].items():
            require(len(values) == TASKS * len(REPEATS) and
                    isclose(median(values), float(row[f"{field}_p50_ms"]), rel_tol=1e-12),
                    f"Packaged replay does not reproduce {pair}/{row['condition']}/{field} P50")
    expected = {"condition_count": len(MODES), "tasks": TASKS, "repeats": len(REPEATS),
                "plain": CALLS_PER_PASS, "profiled": CALLS_PER_PASS, "original_hash_matched": 2 * CALLS_PER_PASS}
    require(verification["models"][pair] == expected, f"Unexpected verification counts for {pair}")
    return inputs, metadata["device"], original_sums


def redact(data, devices):
    text = data.decode().replace(str(Path.home()), "$HOME")
    for device in devices:
        uuid = device["gpu_uuid"].removeprefix("GPU-")
        text = text.replace(device["hostname"], "thor-run-host")
        text = text.replace(f"GPU-{uuid}", "thor-run-gpu").replace(uuid, "thor-run-gpu")
    return text.encode()


def tar_write(path, files):
    with path.open("wb") as stream, gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name, data in sorted(files.items()):
                info = tarfile.TarInfo(name=name)
                info.size, info.mode = len(data), 0o644
                tar.addfile(info, io.BytesIO(data))
    with tarfile.open(path, mode="r:gz") as tar:
        require(tar.getnames() == sorted(files), f"Unexpected archive names in {path}")
        for member in tar.getmembers():
            require(sha(tar.extractfile(member).read()) == sha(files[member.name]), f"Archive SHA-256 mismatch in {path}")


def textfile(path, body):
    path.write_text(body, encoding="utf-8")


def digests(files):
    return {name: sha(data) for name, data in sorted(files.items())}


def write_checksums(path):
    lines = [
        f"{sha(p.read_bytes())}  {p.relative_to(path)}"
        for p in sorted(path.iterdir()) if p.is_file() and p.name != "artifact_checksums.sha256"
    ]
    textfile(path / "artifact_checksums.sha256", "\n".join(lines) + "\n")


def publish(raw_out, run, originals, public, archive_name, provenance, loose_files=()):
    raw_out.mkdir(parents=True, exist_ok=True)
    for name in loose_files:
        (raw_out / name).write_bytes(public[name])
    archive = raw_out / archive_name
    tar_write(archive, {name: data for name, data in public.items() if name not in loose_files})
    report = dict(
        fixed_run=run.name,
        original_source_sha256=digests(originals),
        published_member_sha256=digests(public),
        published_archive_sha256=sha(archive.read_bytes()),
        redaction="Host name, GPU UUID, and absolute home paths use publication placeholders.",
        **provenance,
    )
    textfile(raw_out / "provenance.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def package(run, out):
    source = Path((run / "source-run.txt").read_text().strip())
    log = (run / "logs" / "run.log").read_text()
    require("Fixed-clock replays complete" in log and log.splitlines()[-1].endswith("replay process exit 0"),
            f"Fixed-clock replay must finish successfully before packaging {run.name}")
    final_manifest_path = run / "result-files.sha256"
    original_final_manifest = final_manifest_path.read_bytes() if final_manifest_path.exists() else None
    source_sums = manifest(original_final_manifest) if original_final_manifest is not None else None
    context_names = (*VALIDATION, *TELEMETRY, "summary.csv")
    context = {name: checked_file(run, name, source_sums) for name in context_names}
    verification = json.loads(context["verification-latency.json"])
    clocks = json.loads(context["clock-verification.json"])
    require(verification["source_run"] == source.name and
            verification["counts"] == dict.fromkeys(STAGES, 2 * CALLS_PER_PASS),
            "Fixed-clock verification does not cover both complete replay passes")
    require(clocks["replay_complete"] and clocks["end_limits_match_start"] and
            clocks["clock_limits_at_start"] == verification["fixed_clock_setpoints"],
            "Clock validation and replay verification do not report the same fixed limits")
    summary = list(csv.DictReader(io.StringIO(context.pop("summary.csv").decode())))
    models = {
        pair: check_model(run, source, source_sums, pair, verification, [r for r in summary if r["pair"] == pair])
        for pair in PAIRS
    }
    devices = [device for _, device, _ in models.values()]
    for pair, (original, _, source_digests) in models.items():
        dest = out / pair / "data" / "fixed_clock_raw"
        publish(dest, run, original, {name: redact(data, devices) for name, data in original.items()},
                "inference_replay.tar.gz",
                dict(pair=pair, source_run=source.name, original_input_run_manifests=source_digests,
                     validated_call_counts=dict.fromkeys(STAGES, CALLS_PER_PASS)))
        textfile(dest / "README.md", (
            f"# {pair} 고정 클록 추론 원자료\n\n"
            f"`{run.name}`의 모델 메타데이터와 계측 없는 E2E 및 VLM·Action 계측의 반복별 호출 기록을 보관한다. "
            "각 패스는 13개 Dense 관측 × 12조건 × 3회로 468호출이다.\n\n"
            "- [원자료 아카이브](inference_replay.tar.gz)\n"
            "- [원본과 공개 파일 SHA-256](provenance.json)\n"
        ))
        write_checksums(dest)
        print(f"{pair}: {CALLS_PER_PASS} E2E + {CALLS_PER_PASS} instrumented calls")

    dest = out / "libero_fixed_clock_validation"
    shared = {name: redact(data, devices) for name, data in context.items()}
    if original_final_manifest is not None:
        shared["source-result-files.sha256"] = redact(original_final_manifest, devices)
        context["source-result-files.sha256"] = original_final_manifest
    publish(dest, run, context, shared, "telemetry.tar.gz", dict(source_run=source.name),
            tuple(name for name in shared if name in (*VALIDATION, "source-result-files.sha256")))
    textfile(dest / "README.md", (
        "# Jetson Thor · LIBERO 고정 클록 검증\n\n"
        f"원본 실행 ID는 `{run.name}`이다. 각 모델에서 13개 Dense 관측을 Dense 및 11 Th에 대해 3회씩 재생했다. "
        "E2E와 VLM·Action CUDA 이벤트 계측은 각 936호출이다.\n\n"
        "- [호출·입력·시드·액션 검증](verification-latency.json)\n"
        "- [클록 설정과 주기 표본 검증](clock-verification.json)\n"
        "- [클록·열·환경 로그 아카이브](telemetry.tar.gz)\n"
        "- [원본과 공개 파일 SHA-256](provenance.json)\n"
    ))
    write_checksums(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed and validated fixed-clock run")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent, help="Publication staging root")
    args = parser.parse_args()
    package(args.run, args.out)
