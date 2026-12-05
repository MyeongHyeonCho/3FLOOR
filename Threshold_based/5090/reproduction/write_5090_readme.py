"""Produce the 5090 result landing page and paired outcome table after completion."""
import csv
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
PAIRS = {"pi-libero": ("π0.5", 10), "gr00t-libero": ("GR00T N1.6", 4)}
MODES = ("dense", "th0.98", "th0.96", "th0.94")


def load(path):
    return json.loads(path.read_text())


def exact_mcnemar(gains, losses):
    n = gains+losses
    if not n:
        return 1.
    return min(1., 2 * sum(math.comb(n,k) for k in range(min(gains,losses)+1)) / 2**n)


def build():
    assert (ROOT/"5090-complete.json").is_file()
    parity=load(ROOT/"parallel_conformance.json")
    schedules=load(ROOT/"rollout_schedule.json")
    tasks=load(ROOT/"plan.json")
    matches=sum(not x["differences"] for x in parity["checks"])
    lines = [
        "# RTX 5090 · LIBERO cosine-threshold 재사용",
        "",
        "π0.5와 GR00T N1.6의 기본 denoising 추론에서 코사인 유사도로 정한 고정 재사용 맵을 평가했다. "
        "각 모델에서 프로파일링 26회, dense와 임계값 3조건에서 최종 평가 520회를 수행했다. "
        "합계는 **프로파일링 52회, 맵 6개, 최종 평가 1,040회**다.",
        "",
        "[모델별 CoCo 플롯 및 지표](figures/README.md) · [압축 원자료](ARCHIVES.md) · "
        "[파일 목록과 SHA-256](artifact_manifest.json)",
        "",
        "## 폐루프 성공률과 추론 지연시간",
        "",
        "| 모델 | 조건 | 재사용 칸 | Spatial | LIBERO-10 | 전체 성공 | E2E p50 | E2E p90 | 배속 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    paired_rows=[]
    for pair,(title,steps) in PAIRS.items():
        work=ROOT/pair
        with (work/"summary.csv").open() as f:
            stats={r["condition"]:r for r in csv.DictReader(f)}
        with (work/"by_task.csv").open() as f:
            sub=list(csv.DictReader(f))
        layers=18 if steps==10 else 32
        dense=None
        for mode in MODES:
            r=stats[mode]
            episodes={job["id"]:load(work/"eval"/mode/f"{job['id']}.json") for job in tasks[pair]["eval"]}
            counts=[sum(int(row["success"]) for row in sub if row["condition"]==mode and row["suite"]==suite)
                    for suite in ("libero_spatial","libero_10")]
            if int(r["timed_calls"])!=130 or int(r["episodes"])!=130 or sum(counts)!=int(r["success"]):
                raise ValueError("Invalid final report coverage")
            if mode=="dense":
                dense=episodes
            gains=sum(not dense[k]["success"] and v["success"] for k,v in episodes.items())
            losses=sum(dense[k]["success"] and not v["success"] for k,v in episodes.items())
            if int(r["gained"])!=gains or int(r["lost"])!=losses:
                raise ValueError("Paired transition summary mismatch")
            paired_rows.append(dict(model=title,condition=mode,n=130,gained=gains,lost=losses,
                                    delta_percentage_points=100*(gains-losses)/130,
                                    mcnemar_exact_two_sided=exact_mcnemar(gains,losses)))
            mode_label="Dense" if mode=="dense" else mode[2:]
            reused=f"{r['reuse_cells']}/{2*layers*steps}"
            lines.append(f"| {title} | {mode_label} | {reused} | {counts[0]}/100 | {counts[1]}/30 | "
                         f"{r['success']}/130 | {float(r['median_ms']):.2f} ms | {float(r['p90_ms']):.2f} ms | "
                         f"{float(r['speedup_vs_dense']):.2f}× |")
    lines.extend([
        "",
        "성공률은 동일 초기 상태를 기준으로 짝지었다. 성공↔실패로 바뀐 수와 양측 exact McNemar 원값은 "
        "별도 표에 담았다. 다중 비교는 보정하지 않았다. [짝 비교 CSV](paired_success.csv)",
        "",
        "## 태스크와 맵",
        "",
        "- 각 모델은 LIBERO-Spatial 태스크 0–9와 LIBERO-10 태스크 0·8·9를 사용했다. "
        "프로파일링은 각 태스크 init 20·21, 최종 평가는 init 0–9였다. "
        "각 조건의 분모는 Spatial 100회와 LIBERO-10 30회다.",
        "- π0.5는 기본 10-step, GR00T N1.6은 기본 4-step이다. 두 정책 모두 호출당 최대 10개 액션을 실행했다.",
        "- 층·분기·스텝 쌍별 FP32 코사인에서 에피소드별 동일 가중치의 경험적 P10을 계산했다. "
        "마지막으로 계산한 출력과의 P10이 Th 이상이면 재사용한다. "
        "표의 분모는 기본 추론의 전체 attention·MLP 칸이다.",
        "",
        "## 측정과 병렬화 검증",
        "",
        f"- 두 LIBERO 스위트의 대표 에피소드와 dense·Th 3조건에서 직렬과 병렬을 비교했다. "
        f"검사 {len(parity['checks'])}건 중 모든 비교 필드가 일치한 건수는 {matches}건이다. "
        "비교 필드에 초기 관측 해시, 최종 성공 여부, 전체 액션 묶음 시퀀스의 해시가 포함된다. "
        "[검증 레코드](parallel_conformance.json)",
        f"- 공식 성공률 롤아웃은 동시 정책 워커 한도 {schedules['worker_limit']}개에서 실행했다. "
        f"스케줄러가 관측한 최대 GPU 메모리 사용량은 {schedules['peak_memory_mib']:,} MiB다. "
        "병렬화 검증용 에피소드는 공식 분모에서 제외했다. [스케줄 기록](rollout_schedule.json)",
        "- 공식 지연시간은 조건마다 **동일한 held-out 에피소드 130개의 첫 dense 관측과 노이즈 시드**를 "
        "GPU 단독 사용 상태에서 batch 1로 재생해 측정했다. 전후처리와 GPU 동기화를 포함하고 "
        "시뮬레이터와 워밍업을 제외했다. 병렬 폐루프 로그의 호출 시간은 실행 진단용이다.",
        "",
        "[재현 설정과 러너](reproduction/)",
        "",
    ])
    pub=ROOT/"public"
    pub.mkdir(exist_ok=True)
    (pub/"README.md").write_text("\n".join(lines))
    with (pub/"paired_success.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,list(paired_rows[0])); writer.writeheader(); writer.writerows(paired_rows)


if __name__=="__main__":
    build()
