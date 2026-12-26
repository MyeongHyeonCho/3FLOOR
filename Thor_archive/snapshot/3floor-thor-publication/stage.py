"""Stage the audited Thor measurements by model and benchmark for publication."""
import csv
import gzip
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path


HOME = Path.home()
WORK = Path(__file__).resolve().parent
REPO = WORK / "repository"
THRESHOLD = REPO / "Threshold_based"
LIBERO = HOME / "3floor-thor/runs/thor-libero-init0-20261206-121913"
ROBOCASA = Path((HOME / "3floor-thor-robocasa/round2-active-run").read_text().strip())
BASELINE = Path((ROBOCASA / "provenance/baseline-run.txt").read_text().strip())
LIBERO_PUBLIC = THRESHOLD / "5090/thor_latency_libero"
ROBOCASA_PUBLIC = THRESHOLD / "5090/thor_latency_robocasa24"
INDEX = THRESHOLD / "Thor_latency/results"
DIAGNOSTIC = ROBOCASA / "diagnostics/interleaved-e2e"
TABLES = ("summary.csv", "paired_task_latency.csv", "component_by_step.csv")
MODELS = {
    "pi-libero": ("π0.5", "LIBERO", LIBERO, LIBERO_PUBLIC, 13, 10),
    "gr00t-libero": ("GR00T N1.6", "LIBERO", LIBERO, LIBERO_PUBLIC, 13, 4),
    "gr00t-robocasa": ("GR00T N1.6", "RoboCasa24", ROBOCASA, ROBOCASA_PUBLIC, 24, 4),
    "xiaomi-robocasa": ("Xiaomi-Robotics-1", "RoboCasa24", ROBOCASA, ROBOCASA_PUBLIC, 24, 5),
}
PUBLISHED_MAP_COMMIT = "653b1dfe5272f9d7570c3b81624e0fc8c929dbc0"
ROUND2_RUNBOOK = "4c348da088dfae9349be6619dcd19f87359e378e"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def redact(data):
    return (data.replace(str(HOME).encode(), b"$HOME")
            .replace(b"coco-jetson-thor", b"thor-run-host")
            .replace(b"GPU-a7c66ad2-6dbb-0ab8-c1a2-37ba6dba3600", b"thor-run-gpu")
            .replace(b"a7c66ad2-6dbb-0ab8-c1a2-37ba6dba3600", b"thor-run-gpu"))


def published_copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(redact(source.read_bytes()))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(source, pair):
    with source.open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if row["pair"] == pair]


def write_csv(dest, rows):
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive(dest, sources, prefix):
    files = list(sorted(sources.rglob("*.json")))
    with dest.open("wb") as target, gzip.GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as tar:
            for path in files:
                data = redact(path.read_bytes())
                file = tarfile.TarInfo(f"{prefix}/{path.relative_to(sources).as_posix()}")
                file.size, file.mode = len(data), 0o644
                tar.addfile(file, io.BytesIO(data))
    return len(files)


def model_records(pair, source, public, count, steps):
    out = public / "models" / pair
    for folder in ("summary", "raw", "maps", "provenance", "figures"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    summary = csv_rows(source / "summary.csv", pair)
    for table in TABLES:
        write_csv(out / "summary" / table, csv_rows(source / table, pair))
    source_maps = read_json(source / "map-index.json")
    map_index = {}
    for path in sorted((source / pair / "maps").glob("th*.json")):
        entry = source_maps[f"{pair}/maps/{path.name}"]
        assert sha256(path) == entry["sha256"]
        shutil.copyfile(path, out / "maps" / path.name)
        map_index[path.name] = entry
    assert len(map_index) == len(summary) - 1
    write_json(out / "provenance/map-index.json", map_index)

    for phase, count_expected in (
        ("rollouts", count * len(summary)), ("e2e", len(summary)), ("action", len(summary))
    ):
        dest = out / "raw" / f"{phase}.tar.gz"
        if source == LIBERO:
            shutil.copyfile(LIBERO_PUBLIC / "raw" / pair / dest.name, dest)
            with tarfile.open(dest) as tar:
                actual = sum(item.isfile() and item.name.endswith(".json") for item in tar)
        else:
            rel = {"rollouts": "eval", "e2e": "latency", "action": "component"}[phase]
            actual = archive(dest, source / pair / rel, rel)
        assert actual == count_expected, (pair, phase, actual)

    if source == LIBERO:
        dense = read_json(LIBERO_PUBLIC / "provenance/dense-input-sha256.json")["models"][pair]
        assert all(sha256(source / pair / "latency_inputs" / x["filename"]) == x["sha256"] for x in dense)
        base_modes = {row["condition"] for row in summary}
        verify = read_json(source / "verification.json")
        verification = {k: verify[k] // 2 for k in ("rollouts", "e2e_samples", "action_samples", "maps_verified", "saved_dense_inputs")}
        verification["paired_replay_hashes"] = verification["e2e_samples"]
        verification["initial_rgb_mismatches"] = []
    else:
        inputs = source / pair / "latency_inputs"
        manifest = read_json(inputs / "manifest.json")
        seeds = {row["episode_id"]: row["noise_seed"]
                 for row in read_json(source / pair / "latency/dense.json")["samples"]}
        dense = []
        for key, entry in manifest.items():
            path = inputs / f"{key}.npz"
            assert sha256(path) == entry["snapshot_sha256"]
            dense.append(dict(episode_id=key, filename=path.name, bytes=path.stat().st_size,
                              noise_seed=seeds[key], **entry))
        base_modes = {row["condition"] for row in csv_rows(BASELINE / "summary.csv", pair)}
        verification = read_json(source / "verification.json")[pair]
        verification["maps_verified"] = len(summary) - 1
        verification["saved_dense_inputs"] = verification["dense_npz_verified"]
        archived = out / "summary/baseline"
        archived.mkdir(exist_ok=True)
        for table in TABLES:
            write_csv(archived / table, csv_rows(BASELINE / table, pair))
        write_csv(out / "summary/round2_added.csv", csv_rows(source / "summary_round2.csv", pair))
        publish_diagnostic(out, pair)

    assert len(dense) == count
    write_json(out / "provenance/dense-input-sha256.json", dense)
    write_json(out / "provenance/verification.json", verification)
    write_csv(out / "provenance/source-runs.csv", [
        {"condition": row["condition"], "measurement_run_id": (
            BASELINE.name if source == ROBOCASA and row["condition"] in base_modes else source.name
        ), "action_steps": steps, "sample_count_per_phase": count,
         "map_sha256": map_index.get(row["condition"] + ".json", {}).get("sha256", "")}
        for row in summary
    ])
    return summary


def publish_diagnostic(out, pair):
    dest = out / "diagnostics/interleaved-e2e"
    dest.mkdir(parents=True, exist_ok=True)
    for table in ("e2e_comparison.csv", "paired_e2e_contrasts.csv"):
        write_csv(dest / table, csv_rows(DIAGNOSTIC / table, pair))
    for path in sorted((DIAGNOSTIC / pair).glob("*.json")):
        published_copy(path, dest / path.name)
    first, last = None, None
    for path in sorted(dest.glob("round-*.json")):
        for sample in read_json(path)["samples"]:
            begin, end = sample["started_ns"], sample["stopped_ns"]
            first = begin if first is None else min(first, begin)
            last = end if last is None else max(last, end)
    assert first is not None and first < last
    with (DIAGNOSTIC / "clock-samples.csv").open(newline="", encoding="utf-8") as stream:
        clocks = [row for row in csv.DictReader(stream) if first <= int(row["monotonic_ns"]) <= last]
    write_csv(dest / "clock-samples.csv", clocks)


def make_model_readme(pair, name, benchmark, source, public, count, steps, summary):
    dest = public / "models" / pair
    lines = [
        f"# Jetson Thor · {name} · {benchmark}", "",
        f"Dense와 {len(summary)-1}개 Th 조건에서 태스크 {count}개를 평가했다. 조건당 시뮬레이션 롤아웃, "
        f"E2E 재생, Action 재생을 각각 {count}회 기록했다. 모델의 denoising 스텝은 {steps}회다. "
        "두 지연 패스는 동일한 Dense 관측과 노이즈 시드를 사용했고, 조건당 워밍업 3회는 제외했다.", "",
        "| 조건 | 성공 | 재사용 셀 | E2E P50 / P90 (ms) | Action P50 / P90 (ms) | Dense 대비 E2E / Action |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        condition = "Dense" if row["condition"] == "dense" else "Th " + row["condition"][2:]
        cells = row.get("reuse_cells", row.get("reused_cells"))
        lines.append(
            f"| {condition} | {row['success']}/{row['n']} | {cells} | "
            f"{float(row['e2e_p50_ms']):.1f} / {float(row['e2e_p90_ms']):.1f} | "
            f"{float(row['action_p50_ms']):.1f} / {float(row['action_p90_ms']):.1f} | "
            f"{float(row['e2e_speedup_vs_dense']):.2f}× / {float(row['action_speedup_vs_dense']):.2f}× |"
        )
    lines += [
        "", "## 결과 파일", "",
        "- [전체 CSV](summary/) · [롤아웃과 타이밍 JSON 아카이브](raw/) · [고정 재사용 맵](maps/)",
        "- [조건별 실행 ID와 맵 SHA-256](provenance/source-runs.csv) · "
        "[Dense 관측 해시](provenance/dense-input-sha256.json) · [검증 결과](provenance/verification.json)",
        "- [지연 P50/P90](figures/latency_percentiles.pdf) · [배속과 성공 횟수](figures/speedup_and_success.pdf) · "
        "[태스크별 지연 차이](figures/task_paired_latency.pdf) · [스텝별 Action 지연](figures/action_timing_by_step.pdf)",
        "- [스텝·레이어별 맵](figures/reuse_map_grid.pdf) · [Th별 맵 변화](figures/reuse_map_changes.pdf) · "
        "[맵 변화 CSV](figures/reuse_map_transitions.csv)", "",
        "[![E2E와 Action 배속 및 성공 횟수](figures/speedup_and_success.png)](figures/speedup_and_success.pdf)", "",
        "[![인접 임계값 사이에 새로 재사용하거나 다시 계산하는 셀](figures/reuse_map_changes.png)](figures/reuse_map_changes.pdf)", "",
    ]
    if source == ROBOCASA:
        lines += [
            "## 실행 이력과 E2E 재측정", "",
            "기존 실행의 [집계 원본](summary/baseline/)과 두 신규 조건의 [추가 집계](summary/round2_added.csv)를 제공한다. "
            "위 표의 배속은 기존 실행에서 얻은 같은 모델의 Dense P50을 분자로 쓴다. Thor는 120W 동적 클록으로 실행했다.", "",
            "조건 순서를 교차한 E2E 재측정은 동일한 24개 Dense 관측을 조건당 3번 사용했다. "
            "그래프의 각 방법은 그 방법에서 측정한 Dense P50으로 정규화했다. "
            "[재측정 그래프](diagnostics/interleaved-e2e/e2e_comparison.pdf) · "
            "[재측정 CSV와 원자료](diagnostics/interleaved-e2e/)", "",
        ]
    lines += [
        "맵 JSON은 공개 원본 바이트를 보존했다. 측정 JSON의 호스트명과 GPU UUID는 공개용 식별자로 치환했다. "
        "Dense 관측 NPZ는 Thor에 보관하며 여기에는 검증 해시를 제공한다.", "",
    ]
    (dest / "README.md").write_text("\n".join(lines), encoding="utf-8")


def environment():
    destination = ROBOCASA_PUBLIC / "environment"
    for stage, run in (("baseline", BASELINE), ("round2", ROBOCASA)):
        logs = run / "logs"
        dest = destination / stage
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("formal-run-settings.json", "host-formal-start.txt", "gr-packages.txt", "xr-packages.txt",
                     "sim-packages.txt", "source-revisions.txt", "checkpoint-verification.txt", "code-sha256.txt",
                     "input-verification.log", "robocasa-thor-preflight.txt", "xiaomi-egl-smoke.txt",
                     "gr00t-robocasa-thor-preflight.json", "xiaomi-robocasa-thor-preflight.json",
                     "prepare.log", "report.log"):
            published_copy(logs / name, dest / name)
        for name in ("run.log", "tegrastats.log"):
            (dest / f"{name}.gz").write_bytes(gzip.compress(redact((logs / name).read_bytes()), mtime=0))
        for name in ("map-index.json", "plan.json", "verification.json", "additional-schedule.json"):
            published_copy(run / name, dest / name)
        published_copy(run / "provenance/result-files.sha256", dest / "source-result-files.sha256")
    for name in ("round2-map-verification.log", "inherited-validation.json", "runbook-sha256.txt"):
        published_copy(ROBOCASA / "logs" / name, destination / "round2" / name)
    for name in ("round2-source-revisions.txt", "runbook-gpu-isolation.patch", "robocasa-kitchen-assets.json"):
        published_copy(ROBOCASA / "provenance" / name, destination / "round2" / name)
    published_copy(DIAGNOSTIC / "measurement-environment.json", destination / "interleaved-e2e.json")


def indices():
    ROBOCASA_PUBLIC.mkdir(parents=True, exist_ok=True)
    (ROBOCASA_PUBLIC / "README.md").write_text(f"""# Jetson Thor · RoboCasa24 threshold-based latency

- [GR00T N1.6 · RoboCasa24](models/gr00t-robocasa/)
- [Xiaomi-Robotics-1 · RoboCasa24](models/xiaomi-robocasa/)

기존 실행 `{BASELINE.name}`의 롤아웃 432개와 독립 지연 패스 각 432개에,
`{ROBOCASA.name}`의 신규 롤아웃 96개와 패스별 96개를 추가했다.
정식 측정은 롤아웃 528개, E2E 528개, Action 528개로 검증했다. E2E 교차 재측정 936호출은 모델별 진단 디렉터리에 보관한다.

랩 환경은 Jetson Thor 120W 동적 클록이다. E2E는 저장한 관측을 로드한 후 정책 전처리부터 CPU 액션 반환까지 재며,
Action은 DiT forward의 CUDA 이벤트 시간을 GR00T 4회, Xiaomi 5회 합산했다.
초기 RGB 차이 10건은 롤아웃 검증에 기록했다. 지연 패스는 동일한 Dense 관측을 사용했다.
[환경 로그와 원본 실행 검증](environment/) · [공개 파일 SHA-256](artifact_checksums.sha256)

[고정 실행 계획서](https://github.com/MyeongHyeonCho/3FLOOR/blob/{ROUND2_RUNBOOK}/Threshold_based/Thor_latency/RoboCasa24.md) ·
[추가 H100 맵 출처](https://github.com/MyeongHyeonCho/3FLOOR/tree/{PUBLISHED_MAP_COMMIT}/Threshold_based/H100/additional_thresholds/round2)
""", encoding="utf-8")
    INDEX.mkdir(parents=True, exist_ok=True)
    (INDEX / "README.md").write_text("""# Jetson Thor threshold-based latency 결과

| 벤치마크 | 모델 | 정식 조건 | 조건당 표본 |
|---|---|---:|---:|
| LIBERO | [π0.5](../../5090/thor_latency_libero/models/pi-libero/) | Dense + 11 Th | 13 |
| LIBERO | [GR00T N1.6](../../5090/thor_latency_libero/models/gr00t-libero/) | Dense + 11 Th | 13 |
| RoboCasa24 | [GR00T N1.6](../../5090/thor_latency_robocasa24/models/gr00t-robocasa/) | Dense + 9 Th | 24 |
| RoboCasa24 | [Xiaomi-Robotics-1](../../5090/thor_latency_robocasa24/models/xiaomi-robocasa/) | Dense + 11 Th | 24 |

각 모델 페이지에 실측 지연과 성공률, 그래프 PNG/PDF, 원자료, 고정 맵과 SHA-256을 제공한다.
맵 그림의 칸은 denoising 스텝·레이어·attention/MLP에 해당한다.
임계값 사이의 변경 그림은 앞 조건 대비 새로 재사용하거나 다시 계산하는 칸을 표시한다.
네 모델·벤치마크의 인접 Th 변화 38쌍 중 37쌍에서 기존 재사용 셀 일부가 다시 계산에 들어갔다.

- [기존 LIBERO 결과와 환경 로그](../../5090/thor_latency_libero/)
- [RoboCasa24 실행 이력과 환경 로그](../../5090/thor_latency_robocasa24/)
- [그림 생성 스크립트](reproduction/)
""", encoding="utf-8")


if __name__ == "__main__":
    for pair, (name, benchmark, source, public, count, steps) in MODELS.items():
        summary = model_records(pair, source, public, count, steps)
        make_model_readme(pair, name, benchmark, source, public, count, steps, summary)
        print(f"{pair}: {len(summary)} conditions, {count * len(summary)} records per phase.")
    environment()
    indices()
