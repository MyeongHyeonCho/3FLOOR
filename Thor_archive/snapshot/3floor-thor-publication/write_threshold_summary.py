"""Write the four model result guides and the Threshold_based summary index."""
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "repository/Threshold_based/summary"
PAIRS = {
    "pi-libero": ("π0.5", "LIBERO", "RTX 5090", 10, 360),
    "gr00t-libero": ("GR00T N1.6", "LIBERO", "RTX 5090", 4, 256),
    "gr00t-robocasa": ("GR00T N1.6", "RoboCasa24", "H100", 4, 256),
    "xiaomi-robocasa": ("Xiaomi-Robotics-1", "RoboCasa24", "H100", 5, 360),
}


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def show_condition(mode):
    return "Dense" if mode == "dense" else mode.replace("th", "Th ")


def show_success(row):
    a, n = int(row["successes"]), int(row["episodes"])
    return f"{a}/{n} ({100*a/n:.1f}%)"


def fig(path):
    return f"[PNG]({path}.png) · [PDF]({path}.pdf)"


intro = [
    "# Threshold-based reuse 총정리", "",
    "요청한 기준 커밋의 Dense·Th 평가와 완료된 Thor 고정 클록 재측정을 바탕으로 "
    "네 모델·벤치마크의 성공률, P50 지연·배속, 재사용 맵을 모았다. "
    "[기준 커밋](https://github.com/MyeongHyeonCho/3FLOOR/tree/5856edde89032a9edafedc272d8c5619074f6775/Threshold_based)", "",
    "| 모델·벤치마크 | 비교 조건 | 주요 성공 평가 | Dense → 최저 Th 성공 | Thor E2E P50 Dense → 최저 Th |",
    "|---|---|---|---:|---:|",
]

for pair, (model, benchmark, primary_name, steps, total_cells) in PAIRS.items():
    here = ROOT / pair
    data = here / "data"
    rtx = benchmark == "LIBERO"
    primary = read(data / "success_primary.csv")
    thor_success = read(data / "success_thor.csv")
    thor_timing = read(data / "latency_thor.csv")
    first, last = thor_timing[0], thor_timing[-1]
    modes = [row["condition"] for row in thor_timing]
    assert [row["condition"] for row in primary] == [row["condition"] for row in thor_success] == modes
    intro.append(
        f"| [{model} · {benchmark}]({pair}/) | Dense + {len(modes)-1} Th | {primary_name} · 조건당 {primary[0]['episodes']}회 | "
        f"{show_success(primary[0])} → {show_success(primary[-1])} | "
        f"{float(first['e2e_p50_ms']):.1f} → {float(last['e2e_p50_ms']):.1f} ms |"
    )
    max_success = max(int(row["successes"]) for row in primary)
    max_conditions = ", ".join(show_condition(row["condition"]) for row in primary if int(row["successes"]) == max_success)
    thor_values = [float(row["e2e_p50_ms"]) for row in thor_timing]
    if all(new < old for old, new in zip(thor_values, thor_values[1:])):
        trend = "Thor E2E P50은 측정한 조건 순서대로 감소했다."
    else:
        idx = thor_values.index(min(thor_values))
        trend = f"Thor E2E P50의 최저값은 {show_condition(modes[idx])}에서 {thor_values[idx]:.1f} ms였다."
    docs = [
        f"# {model} · {benchmark}", "",
        f"주요 성공률은 {primary_name}에서 조건당 {primary[0]['episodes']}회로 평가했다. "
        f"최고 성공 횟수는 **{max_success}/{primary[0]['episodes']}**이며 해당 조건은 {max_conditions}다. "
        f"Jetson Thor의 E2E P50은 Dense {float(first['e2e_p50_ms']):.1f} ms에서 "
        f"{show_condition(last['condition'])} {float(last['e2e_p50_ms']):.1f} ms로 변했다. {trend}", "",
        "## 성공률", "",
        f"- {primary_name} 성공률과 Dense 대비 성공·실패 전환. {fig('figures/success/success_primary')}",
        f"- {primary_name} 태스크별 성공 횟수. {fig('figures/success/success_by_task_primary')}",
        f"- Jetson Thor 성공률과 Dense 대비 전환. {fig('figures/success/success_thor')}",
        "- [주요 성공률 CSV](data/success_primary.csv) · [태스크별 CSV](data/success_by_task_primary.csv) · [Thor 성공률 CSV](data/success_thor.csv)", "",
        "[![성공률 및 Dense 대비 전환](figures/success/success_primary.png)](figures/success/success_primary.pdf)", "",
        "## P50 지연과 배속", "",
    ]
    if rtx:
        docs += [
            "RTX 5090은 조건당 130회 추론했다. Jetson Thor 고정 클록 재측정은 모델마다 Dense 관측 13개를 조건당 3회 교차 재생했다. "
            "E2E와 VLM·Action 계측은 각각 조건당 39회이며, 배속의 Dense는 같은 장비와 패스에서 측정했다.", "",
            f"- RTX 5090 정책 호출. {fig('figures/latency/rtx5090/03_policy_latency')}",
            f"- RTX 5090 Action. {fig('figures/latency/rtx5090/action_latency')}",
            "- [RTX 5090 P50 CSV](data/latency_rtx5090.csv) · [Action 스텝별 P50](data/action_steps_rtx5090.csv)", "",
        ]
    else:
        docs += [
            "Jetson Thor에서는 이전 Dense 입력 24개를 조건당 3회 재생했다. GPU 1,386 MHz, EMC 4,266 MHz, CPU 2,601 MHz "
            "고정 클록에서 계측 없는 E2E와 VLM·DiT 계측을 별도 패스로 측정했다. "
            "Thor 성공률은 이전 시드 0 롤아웃 기준이며, 이 재측정에서는 추가 롤아웃 없이 지연만 측정했다.", "",
        ]
    docs += [
        f"- Jetson Thor 정책 호출. {fig('figures/latency/thor/03_policy_latency')}",
        f"- Jetson Thor Action. {fig('figures/latency/thor/action_latency')}",
        "- [Thor P50 CSV](data/latency_thor.csv) · [Action 스텝별 P50](data/action_steps_thor.csv)", "",
        "[![Jetson Thor E2E P50 지연과 배속](figures/latency/thor/03_policy_latency.png)](figures/latency/thor/03_policy_latency.pdf)", "",
        f"Trade-off의 성공률은 {primary_name}, E2E P50은 Jetson Thor 고정 클록 실측값이다. "
        f"같은 모델·Th의 고정 맵에 대응하는 값을 하나의 점으로 표시했다. "
        f"{fig('figures/tradeoff/06_latency_success')} · [좌표와 측정 장비 CSV](data/success_latency_tradeoff.csv)", "",
        "## 재사용 맵", "",
        f"{steps}개 denoising 스텝의 레이어별 attention·MLP를 표시한다. 전체 재사용 비율의 분모는 항상 계산하는 step 0을 포함한 "
        f"{total_cells}개 셀이다. 인접 Th 그림은 새로 재사용하는 셀과 다시 계산하는 셀을 보여준다.", "",
    ]
    for pdf in sorted((here / "figures/maps").glob("01_threshold_maps_*.pdf"), key=lambda p: p.name, reverse=True):
        th = " · ".join(f"{int(t)/100:.2f}" for t in pdf.stem.removeprefix("01_threshold_maps_").split("_"))
        docs.append(f"- Th {th}의 맵. {fig('figures/maps/' + pdf.stem)}")
    docs += [
        f"- 스텝별 attention·MLP 재사용률. {fig('figures/maps/02_branch_reuse')}",
        f"- 인접 Th 간 재사용 셀 변화. {fig('figures/maps/02b_map_changes')}",
        "- [맵 JSON](maps/) · [원본 SHA-256 인덱스](data/map-index.json) · "
        "[조건별 셀 수](data/reuse_by_threshold.csv) · [스텝별 재사용률](data/reuse_by_step.csv) · [인접 Th 변화](data/reuse_map_changes.csv)", "",
        "[![재사용 셀의 추가와 재계산](figures/maps/02b_map_changes.png)](figures/maps/02b_map_changes.pdf)", "",
        "## 조건별 수치", "",
        f"| 조건 | {primary_name} 성공 | Thor 성공 | Thor E2E P50 | Thor Action P50 | 재사용 셀 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, b, t in zip(primary, thor_success, thor_timing, strict=True):
        docs.append(
            f"| {show_condition(t['condition'])} | {show_success(a)} | {show_success(b)} | "
            f"{float(t['e2e_p50_ms']):.2f} ms | {float(t['action_p50_ms']):.2f} ms | {t['reuse_cells']}/{total_cells} |"
        )
    docs += ["", "## 원본 및 실행 기록", ""]
    if rtx:
        docs += [
            f"- [RTX 5090 전체 실험](../../5090/additional_th084_th078/) · [기존 모델별 CoCo 그림](../../5090/additional_th084_th078/figures/{pair}/)",
            f"- [Jetson Thor 이전 동적 클록 실험](../../5090/thor_latency_libero/models/{pair}/)",
            "- [Thor 고정 클록 재측정 원자료](data/fixed_clock_raw/) · [공통 클록·환경·검증 기록](../libero_fixed_clock_validation/)",
        ]
    else:
        docs += [
            "- [H100 누적 롤아웃 원본](../../H100/additional_thresholds/round2/success_rate/)",
            f"- [Jetson Thor 이전 동적 클록 실험](../../5090/thor_latency_robocasa24/models/{pair}/)",
            "- [Thor 고정 클록 재측정 원자료](data/fixed_clock_raw/) · [공통 클록·환경·검증 기록](../fixed_clock_validation/)",
        ]
    docs += ["- [총정리 인덱스](../) · [그림 재현](../reproduction/)", ""]
    (here / "README.md").write_text("\n".join(docs), encoding="utf-8")

intro += [
    "", "## 측정 범위", "",
    "- **LIBERO 성공률**은 RTX 5090에서 13개 태스크 × 초기 상태 10개, Thor에서 같은 13개 태스크의 init 0을 평가했다. "
    "Thor 고정 클록 지연은 Dense 입력 13개 × 3회 재생으로 측정했다. RTX 5090에서 잰 P50 지연도 제공한다.",
    "- **RoboCasa24 성공률**은 H100에서 24개 태스크 × 시드 0–9, Thor에서 같은 24개 태스크의 시드 0을 평가했다. "
    "대표 지연은 Thor 고정 클록의 24개 입력 × 3회 재생이며, 성공률 분모와 지연 표본 수는 각각 표시한다.",
    "- **재사용 맵**은 5090·H100 공개 원본과 Thor 적용본의 SHA-256을 대조한 42개다. 그림은 CoCo v1.6으로 생성했고 지연과 배속은 P50을 사용한다.",
    "- **Trade-off**는 LIBERO의 RTX 5090 성공률 또는 RoboCasa24의 H100 성공률을 Jetson Thor 고정 클록 E2E P50과 짝지었다.",
    "- 후속 RoboCasa24 조건은 GR00T Th 0.68·0.58, Xiaomi Th 0.62·0.52다. [H100 추가 맵과 성공률 평가 계획](../H100/additional_thresholds/step_0.10/) · [Thor 지연 실행 계획](../Thor_latency/RoboCasa24.md)",
    "", "[원본 지연 CSV 출처와 SHA-256](latency-sources.json) · [LIBERO 고정 클록 검증](libero_fixed_clock_validation/) · "
    "[RoboCasa24 고정 클록 검증](fixed_clock_validation/) · "
    "[그림 재현](reproduction/) · [전체 파일 SHA-256](SHA256SUMS)", "",
]
(ROOT / "README.md").write_text("\n".join(intro), encoding="utf-8")
