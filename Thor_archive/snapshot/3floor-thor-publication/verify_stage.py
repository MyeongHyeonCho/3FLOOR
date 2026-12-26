"""Compare each GitHub deliverable to its verified source before publishing."""
import csv
import gzip
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

from stage import (
    BASELINE, DIAGNOSTIC, INDEX, LIBERO, LIBERO_PUBLIC, MODELS, REPO, ROBOCASA,
    ROBOCASA_PUBLIC, TABLES, csv_rows, read_json, redact, sha256,
)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


totals = Counter()
local_paths = (
    LIBERO_PUBLIC / "models",
    ROBOCASA_PUBLIC,
    INDEX,
)
secrets = re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}|"
                     rb"hf_[A-Za-z0-9]{32,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")


def check_public_text(data, label):
    assert not secrets.search(data), label
    for token in (b"coco-jetson-thor", b"/home/myeonghyeon_cho", b"a7c66ad2-6dbb-0ab8-c1a2-37ba6dba3600"):
        assert token not in data, (label, token)


for pair, (_, _, source, public, n, steps) in MODELS.items():
    out = public / "models" / pair
    summary = csv_rows(source / "summary.csv", pair)
    modes = {r["condition"] for r in summary}
    for name in TABLES:
        assert rows(out / "summary" / name) == csv_rows(source / name, pair)
        if source == ROBOCASA:
            assert rows(out / "summary/baseline" / name) == csv_rows(BASELINE / name, pair)
    digests = {f"th{read_json(p)['threshold']}": sha256(p) for p in (out / "maps").glob("*.json")}
    assert set(digests) == modes - {"dense"}
    for mode, digest in digests.items():
        assert digest == sha256(source / pair / "maps" / f"{mode}.json")
    totals["maps"] += len(digests)
    latency = {}
    component = {}
    for file, folder in (("rollouts", "eval"), ("e2e", "latency"), ("action", "component")):
        source_dir = source / pair / folder if source != LIBERO or folder != "component" else source / folder / pair
        expected = {f"{folder}/{f.relative_to(source_dir).as_posix()}": f for f in source_dir.rglob("*.json")}
        with tarfile.open(out / "raw" / f"{file}.tar.gz") as archive:
            members = [item for item in archive.getmembers() if item.isfile()]
            assert set(expected) == {item.name for item in members} and len(members) == len(expected)
            for item in members:
                data = archive.extractfile(item).read()
                check_public_text(data, item.name)
                record = json.loads(data)
                assert record == json.loads(redact(expected[item.name].read_bytes())), (pair, item.name)
                mode = record["condition"]
                assert record["map_sha256"] == digests.get(mode)
                if file == "rollouts":
                    totals[file] += 1
                    continue
                assert record["warmups"] == 3 and record["batch_size"] == 1
                assert len(record["samples"]) == n and record["steps"] == steps
                for sample in record["samples"]:
                    key = (mode, sample["episode_id"])
                    table = latency if file == "e2e" else component
                    assert key not in table
                    table[key] = (sample["noise_seed"], sample["action_sha256"])
                    totals[file] += 1
    assert latency == component and len(latency) == n * len(modes)
    for f in (out / "figures").glob("*.pdf"):
        assert f.with_suffix(".png").is_file()
    assert len(list((out / "figures").glob("*.png"))) == 6
    assert len(list((out / "figures").glob("*.pdf"))) == 6
    if source == ROBOCASA:
        diagnostic = out / "diagnostics/interleaved-e2e"
        for f in diagnostic.glob("round-*.json"):
            doc = read_json(f)
            assert doc == json.loads(redact((DIAGNOSTIC / pair / f.name).read_bytes()))
            for sample in doc["samples"]:
                key = (sample["condition"], sample["episode_id"])
                assert latency[key] == (sample["noise_seed"], sample["action_sha256"])
                totals["diagnostic_e2e"] += 1
    print(f"{pair}: {len(digests)} maps, {len(latency)} matched replays per formal pass")

assert totals == {"maps": 42, "rollouts": 840, "e2e": 840, "action": 840, "diagnostic_e2e": 936}, totals
for root in local_paths:
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix
        if ext == ".gz" and not p.name.endswith(".tar.gz"):
            check_public_text(gzip.decompress(p.read_bytes()), p)
        if ext in {".md", ".py", ".json", ".csv", ".txt", ".log", ".patch"}:
            check_public_text(p.read_bytes(), p)
        if ext == ".md":
            for target in re.findall(r"\]\(([^)]+)\)", p.read_text()):
                if "://" not in target:
                    path = (p.parent / target.split("#")[0]).resolve()
                    assert path.exists() and path.is_relative_to(REPO), (p, target)
print(dict(totals))
