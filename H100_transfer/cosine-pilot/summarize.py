"""Summarize rollout output cosine similarities without fitting on rewards."""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CASES = {
    "pi05-libero": ("π0.5 · LIBERO", 10),
    "groot-libero": ("GR00T N1.6 · LIBERO", 4),
    "groot-kitchen": ("GR00T N1.6 · RoboCasa", 4),
    "xiaomi-kitchen": ("Xiaomi-Robotics-1 · RoboCasa", 5),
}
BRANCHES = ("attn", "mlp")
THRESHOLDS = (0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995, 0.997, 0.999, 0.9995)
FIRST_SWEEP = (0.95, 0.98, 0.99)


def load(case, steps):
    root = ROOT / case
    with (root / "samples.csv").open() as f:
        entries = [(int(r["call"]), int(r["layer"]), BRANCHES.index(r["branch"]),
                    int(r["ref_step"]), int(r["step"]), float(r["cosine"]))
                   for r in csv.DictReader(f)]
    n_calls = max(row[0] for row in entries) + 1
    layers = max(row[1] for row in entries) + 1
    scores = np.full((n_calls, layers, len(BRANCHES), steps, steps), np.nan)
    found = set()
    for call, layer, branch, ref_step, step, score in entries:
        idx = call, layer, branch, ref_step, step
        if idx in found or not (0 <= ref_step < step < steps) or abs(score) > 1:
            raise ValueError(f"Invalid sample in {case}: {idx}, {score}")
        found.add(idx)
        scores[idx] = score
    expected = n_calls * layers * len(BRANCHES) * steps * (steps - 1) // 2
    if expected != len(found):
        raise ValueError(f"Incomplete score coverage for {case}: {len(found)}/{expected}")
    metadata = json.loads((root / "metadata.json").read_text())
    recorded = (metadata.get("calls"), metadata.get("layers"), metadata.get("steps"))
    if any(value is not None and value != wanted
           for value, wanted in zip(recorded, (n_calls, layers, steps), strict=True)):
        raise ValueError(f"Recording metadata does not match samples in {case}")
    return scores, metadata


def summary(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return dict(n=0, undefined=values.size, minimum="", p10="", median="", mean="", p90="", maximum="")
    p10, median, p90 = np.quantile(finite, [.1, .5, .9])
    return dict(n=len(finite), undefined=values.size-len(finite), minimum=finite.min(), p10=p10,
                median=median, mean=finite.mean(), p90=p90, maximum=finite.max())


def compute(case, scores):
    _, layers, n_branches, steps, _ = scores.shape
    branch_rows = []
    for gap in range(1, steps):
        for i, branch in enumerate(BRANCHES):
            sliced = scores[:, :, i, np.arange(steps-gap), np.arange(gap, steps)]
            branch_rows.append(dict(case=case, gap=gap, branch=branch, **summary(sliced.ravel())))
    step_rows = []
    for step, branch_idx in product(range(1, steps), range(n_branches)):
        step_rows.append(dict(case=case, step=step, ref_step=step-1, branch=BRANCHES[branch_idx],
                              **summary(scores[:, :, branch_idx, step-1, step].ravel())))
    q10 = np.full((layers, n_branches, steps, steps), np.nan)
    for k in range(1, steps):
        for j in range(k):
            # np.quantile leaves cells with undefined observations as NaN.
            q10[:, :, j, k] = np.quantile(scores[:, :, :, j, k], .1, axis=0)
    thresholds = []
    for th in THRESHOLDS:
        saved = [0] * n_branches
        adjacent = [0] * n_branches
        longest = 0
        for layer, branch in product(range(layers), range(n_branches)):
            source = 0
            for k in range(1, steps):
                adjacent[branch] += int(q10[layer, branch, k-1, k] >= th)
                if q10[layer, branch, source, k] >= th:
                    saved[branch] += 1
                    longest = max(longest, k-source)
                else:
                    source = k
        slots = (steps - 1) * layers * n_branches
        thresholds.append(dict(case=case, threshold=th, reused_attn=saved[0], reused_mlp=saved[1],
                               reused=sum(saved), interior_candidates=slots,
                               pct_eligible=100*sum(saved)/slots,
                               pct_dense_cells=100*sum(saved)/(steps*layers*n_branches),
                               adjacent_eligible=sum(adjacent), max_consecutive_reuses=longest))
    return branch_rows, step_rows, thresholds


def write_csv(filename, rows):
    with (ROOT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(out, branch_rows, thresholds):
    lines = [
        "# Native full denoising 출력 코사인 파일럿", "",
        "각 조합에서 실제 태스크 에피소드 한 개를 기본 전체 스텝으로 실행했다. "
        "같은 층의 같은 attention·MLP 분기에서 출력 텐서를 펼쳐 비교했고, 코사인은 FP32로 계산했다.",
        "", "## 실행과 인접 스텝 통계", "",
        "| 모델 · 벤치마크 | 태스크 | 기본 스텝 | 정책 호출 | 성공 | attention p10 / 중앙값 / p90 | MLP p10 / 중앙값 / p90 |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for case, info in out.items():
        task = "Spatial task 0 · init 0" if case.endswith("libero") else "PnPCounterToCab · seed 0"
        success = {True: "성공", False: "실패", None: "미측정"}[info["metadata"].get("success")]
        adjacent = [r for r in branch_rows if r["case"] == case and r["gap"] == 1]
        values = [" / ".join(f"{r[k]:.4f}" for k in ("p10", "median", "p90")) for r in adjacent]
        lines.append(f"| {info['title']} | {task} | {info['steps']} | {info['calls']} | {success} | "
                     + " | ".join(values) + " |")
    missing = [title for case, (title, _) in CASES.items() if case not in out]
    if missing:
        lines.extend(["", "실행 결과 대기 중인 조합은 " + ", ".join(missing) + "이다."])
    lines.extend([
        "", "## 첫 임계값 후보", "",
        "0.95, 0.98, 0.99에서 칸별 하위 10백분위를 임계값과 비교했다. "
        "한 분기의 마지막 계산 스텝을 추적하며 이 기준을 계속 충족하는 동안 연속 재사용을 허용했다.",
        "", "| 모델 · 벤치마크 | 0.95 | 0.98 | 0.99 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for case, info in out.items():
        rows = {r["threshold"]: r for r in thresholds if r["case"] == case}
        values = [f"{rows[t]['pct_dense_cells']:.1f}%" for t in FIRST_SWEEP]
        lines.append(f"| {info['title']} | " + " | ".join(values) + " |")
    lines.extend([
        "", "표의 분모는 첫 스텝을 포함한 기본 추론의 전체 attention·MLP 칸 수다. "
        "각 값은 한 에피소드의 출력으로 생성한 후보 맵에서 재사용 표시가 붙은 칸의 비율이다. "
        "성공 열은 기본 dense 롤아웃의 결과다. 임계값별 성공률과 지연시간은 후속 에피소드에서 측정해야 한다.",
        "", "관측은 같은 에피소드 안의 정책 호출들이므로, 보정과 검증을 분리할 때 초기 상태나 에피소드 단위로 나눈다.",
        "", "[스텝 간격별 원자료 집계](cosine_by_branch_and_gap.csv) · "
        "[인접 스텝별 집계](cosine_by_adjacent_step.csv) · [임계값별 후보 맵 통계](threshold_screen.csv) · "
        "[실행 메타데이터](summary.json)", "",
    ])
    (ROOT / "report.ko.md").write_text("\n".join(lines))


def main():
    branch_rows, step_rows, thresholds = [], [], []
    out = {}
    for case, (title, steps) in CASES.items():
        if not (ROOT / case / "metadata.json").is_file():
            continue
        scores, meta = load(case, steps)
        branch, step, scan = compute(case, scores)
        branch_rows.extend(branch)
        step_rows.extend(step)
        thresholds.extend(scan)
        out[case] = dict(title=title, calls=scores.shape[0], layers=scores.shape[1],
                         steps=steps, metadata=meta)
    if not out:
        raise SystemExit("There are no complete pilot recordings")
    write_csv("cosine_by_branch_and_gap.csv", branch_rows)
    write_csv("cosine_by_adjacent_step.csv", step_rows)
    write_csv("threshold_screen.csv", thresholds)
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False)+"\n")
    write_report(out, branch_rows, thresholds)
    print("Adjacent cosine, p10 / median / p90:")
    for r in branch_rows:
        if r["gap"] == 1:
            print(r["case"], r["branch"], r["n"], *(f"{r[k]:.4f}" for k in ("p10","median","p90")))
    print("Pilot-only reuse fraction among all dense branch calls:")
    for case in out:
        print(case, " ".join(f"{r['threshold']:g}={r['pct_dense_cells']:.1f}%" for r in thresholds if r["case"] == case))


if __name__ == "__main__":
    main()
