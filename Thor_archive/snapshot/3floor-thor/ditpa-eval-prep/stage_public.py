"""Stage the completed DiTPA results for the existing 3FLOOR repository."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil


def redacted(data):
    return (data.replace(str(Path.home()).encode(), b"$HOME")
            .replace(b"coco-jetson-thor", b"thor-run-host")
            .replace(b"GPU-a7c66ad2-6dbb-0ab8-c1a2-37ba6dba3600", b"thor-run-gpu")
            .replace(b"a7c66ad2-6dbb-0ab8-c1a2-37ba6dba3600", b"thor-run-gpu"))


def stage(run, target):
    pairs = {"pi-libero": "π0.5", "gr00t-libero": "GR00T N1.6"}
    verification = json.loads((run / "verification.json").read_text(encoding="utf-8"))
    if not verification["verified"] or verification["measured_policy_calls"] != 60:
        raise ValueError("Incomplete DiTPA benchmark")
    for name in ("summary.csv", "paired_task_latency.csv"):
        shutil.copyfile(run / name, target / name)
    (target / "verification.json").write_bytes(redacted((run / "verification.json").read_bytes()))
    shutil.copyfile(Path(__file__).with_name("summarize.py"), target / "reproduction/summarize.py")
    shutil.copytree(run / "figures", target / "figures", dirs_exist_ok=True)
    for pair in pairs:
        destination = target / pair
        destination.mkdir(exist_ok=True)
        (destination / "replay.json").write_bytes(redacted((run / pair / "replay.json").read_bytes()))

    env = target / "environment"
    for name in ("clock-limits-start.json", "clock-limits-end.json", "host-start.txt", "code-sha256.txt", "capture.log"):
        data = redacted((run / "logs" / name).read_bytes())
        if name == "host-start.txt":
            data = b"\n".join(line.rstrip() for line in data.splitlines()).rstrip() + b"\n"
        (env / name).write_bytes(data)
    for name in ("clocks.csv", "tegrastats.log"):
        (env / (name + ".gz")).write_bytes(gzip.compress(redacted((run / "logs" / name).read_bytes()), mtime=0))
    source = Path((run / "source-run.txt").read_text().strip())
    base_provenance = {
        "run_id": run.name, "source_run_id": source.name,
        "ditpa_reference": "7be831e7aeb170c992a330ea995e8e0761966418",
        "source_3floor_plan": "1ac7f60c08c084202ed94debe6e1e63ace108266",
    }
    (target / "provenance/run.json").write_text(json.dumps(base_provenance, indent=2) + "\n", encoding="utf-8")
    for path in (target / "provenance").iterdir():
        path.write_bytes(redacted(path.read_bytes()))

    with (target / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = {(row["pair"], row["condition"]): row for row in csv.DictReader(stream)}
    lines = [
        "# ditpa_eval · Jetson Thor · LIBERO-Long", "",
        "DiTPA의 denoising iteration reuse를 π0.5와 GR00T N1.6의 LIBERO 정책에 적용해 "
        "같은 입력의 Dense 대비 E2E 지연을 측정했다.", "",
        "| 모델 | 재사용 스텝 (0부터 시작) | Dense E2E P50 | DiTPA E2E P50 | P50 배속 |",
        "|---|---|---:|---:|---:|",
    ]
    for pair, label in pairs.items():
        dense, ditpa = rows[pair, "dense"], rows[pair, "ditpa"]
        count = int(ditpa["reused_step_count"])
        lines.append(f"| {label} | 1–{count} ({count}/{ditpa['native_steps']}) | "
                     f"{float(dense['e2e_p50_ms']):.2f} ms | {float(ditpa['e2e_p50_ms']):.2f} ms | "
                     f"{float(ditpa['speedup_vs_dense']):.2f}× |")
    lines += [
        "", "## 적용과 측정", "",
        "0번 스텝에서 계산한 각 레이어의 attention·MLP 출력을 바로 다음 연속 스텝에 재사용한다. "
        "π0.5는 1–4번, GR00T는 1–2번에 적용했다. 각 스텝의 현재 residual, 모델별 정규화·게이트와 "
        "10-step·4-step 스케줄러 업데이트를 유지했다. "
        "[DiTPA 원본 레이어 구현](https://github.com/fengbintu/ISCA2026-DiTPA/blob/7be831e7aeb170c992a330ea995e8e0761966418/scripts/modeling_llama.py#L789-L842) · "
        "[원본 스케줄러](https://github.com/fengbintu/ISCA2026-DiTPA/blob/7be831e7aeb170c992a330ea995e8e0761966418/scripts/action_planner_modeling.py#L355-L390)", "",
        "LIBERO-Long 태스크 **0·1·2·8·9**의 init 0 첫 관측을 사용했다. 태스크·조건당 동일 관측·노이즈 시드로 "
        "3회 추론했고, 조건 순서는 교차했다. 조건당 워밍업 3회는 제외했다. **60호출**을 측정했으며 "
        "시뮬레이터는 관측 캡처에서 액션 없이 종료했다. E2E는 관측 전처리부터 CPU 액션 반환과 CUDA 동기화까지다.", "",
        "120W 모드에서 GPU 1,386 MHz, EMC 4,266 MHz, CPU 2,601 MHz를 고정했다. "
        "태스크 0·8·9는 양쪽 모델에서 이전 Dense 관측·노이즈·액션 해시와 대조했다. "
        "다섯 태스크 모두 각 조건 안에서 반복 액션 해시가 일치했다. [검증 기록](verification.json)", "",
        "## 산출물", "",
        "- π0.5 · [CoCo PNG](figures/pi-libero/03_policy_latency.png) · [PDF](figures/pi-libero/03_policy_latency.pdf) · [호출 원자료](pi-libero/replay.json)",
        "- GR00T N1.6 · [CoCo PNG](figures/gr00t-libero/03_policy_latency.png) · [PDF](figures/gr00t-libero/03_policy_latency.pdf) · [호출 원자료](gr00t-libero/replay.json)",
        "- [조건 요약 CSV](summary.csv) · [태스크별 대응 지연 CSV](paired_task_latency.csv) · [CoCo 검증](figures/coco-validation.json)",
        "- [관측·시드·SHA-256](provenance/input-manifest.json) · [환경 로그](environment/) · [재현 코드](reproduction/) · [공개 파일 체크섬](SHA256SUMS)", "",
        "공개 파일에는 관측 해시를 제공하고 NPZ는 Thor에 보관한다. 호스트명, GPU 식별자와 로컬 홈 경로는 공개용으로 치환했다.", "",
    ]
    (target / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    args = parser.parse_args()
    stage(args.run, args.target)
