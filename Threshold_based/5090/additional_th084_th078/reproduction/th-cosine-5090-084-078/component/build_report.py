"""Validate matched LIBERO action-expert CUDA timings and render their tables and figures."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("TH_PROJECT",ROOT.parents[1])).resolve()
sys.path.insert(0, str(PROJECT))
import coco_style as style

MODELS = {"gr00t-libero": ("GR00T N1.6", 4), "pi-libero": ("π0.5", 10)}
OLD_MODES = ("dense", "th0.98", "th0.96", "th0.94", "th0.92", "th0.90", "th0.88", "th0.86")
NEW_MODES = ("th0.84", "th0.82", "th0.80", "th0.78")
MODES = (*OLD_MODES, *NEW_MODES)
OLD_COMPONENT = PROJECT / "action-dit-latency-5090"
ORIGINAL = PROJECT / "th-cosine-native-results"
PREVIOUS_RUNS = {
    **dict.fromkeys(MODES[:4], ORIGINAL),
    **dict.fromkeys(MODES[4:6], PROJECT / "th-cosine-5090-extension"),
    **dict.fromkeys(OLD_MODES[6:], PROJECT / "th-cosine-5090-088-086"),
    **dict.fromkeys(NEW_MODES, PROJECT / "th-cosine-5090-084-078"),
}


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def condition_label(name):
    return "Dense" if name == "dense" else name[2:]


def validate_pair(input_dir, pair):
    reference = read(ORIGINAL/pair/"latency/dense.json")
    cohort = {s["episode_id"]:s for s in reference["samples"]}
    expected = {
        f"{suite}_t{task:02d}_i{init:02d}"
        for suite,tasks in (("libero_spatial",range(10)),("libero_10",(0,8,9)))
        for task in tasks for init in range(10)
    }
    require(len(reference["samples"]) == 130 and set(cohort) == expected, "Unexpected reference LIBERO cohort")
    med_dense = None
    rows, by_step, raw_hashes = [], [], {}
    for name in MODES:
        relative = Path(pair)/(name+".json")
        path = input_dir/relative
        if name in OLD_MODES:
            previous = OLD_COMPONENT/relative
            if path.exists():
                require(path.read_bytes() == previous.read_bytes(), f"{path}: previous measurement differs from original")
            else:
                path = previous
        raw_bytes = path.read_bytes()
        raw_hashes[relative.as_posix()] = hashlib.sha256(raw_bytes).hexdigest()
        raw = json.loads(raw_bytes)
        if "condition" in raw:
            require(raw["condition"] == name, f"{path}: wrong condition")
        if "pair" in raw:
            require(raw["pair"] == pair, f"{path}: wrong model pair")
        run = PREVIOUS_RUNS[name]/pair
        e2e = read(run/"latency"/(name+".json"))
        for key in ("gpu_uuid","hostname","torch_version","cuda_version","matmul_precision"):
            require(raw[key] == e2e[key] == reference[key], f"{path}: different {key}")
        require(e2e["input_manifest_sha256"] == reference["input_manifest_sha256"] and
                e2e["gpu_uuid"] == reference["gpu_uuid"], f"{run}: different E2E cohort or device")
        expected_sha = hashlib.sha256((run/"maps"/(name+".json")).read_bytes()).hexdigest() if name != "dense" else None
        for key, correct in (("map_sha256",expected_sha),("input_manifest_sha256",reference["input_manifest_sha256"]),
                             ("gpu_uuid",reference["gpu_uuid"]),("steps",MODELS[pair][1]),("batch_size",1)):
            if key in raw:
                require(raw[key] == correct, f"{path}: invalid {key}")
        samples = raw["samples"]
        data = {r["episode_id"]:r for r in samples}
        require(len(samples) == len(data) == 130 and set(data) == expected, f"{path}: duplicate/missing LIBERO episodes")
        e2e_samples = {r["episode_id"]:r for r in e2e["samples"]}
        require(len(e2e["samples"]) == len(e2e_samples) == 130 and set(e2e_samples) == expected,
                f"{run}: inconsistent E2E observations")
        require(raw.get("verified_matching_action_hashes") == len(samples) and raw.get("warmups") == 3,
                f"{path}: action parity or warmup metadata changed")
        for identifier,sample in data.items():
            step_ms = np.asarray(sample["step_ms"], dtype=float)
            require(step_ms.shape == (MODELS[pair][1],) and np.isfinite(step_ms).all()
                    and (step_ms>0).all() and abs(step_ms.sum()-sample["component_ms"]) < 1e-6,
                    f"{path}/{identifier}: unexpected number or sum of per-step CUDA times")
            require(sample["action_sha256"] == e2e_samples[identifier]["action_sha256"],
                    f"{path}/{identifier}: instrumented action differs from the previous fixed-input replay")
            for key in ("initial_observation_sha256", "noise_seed"):
                if key in sample:
                    require(sample[key] == cohort[identifier][key], f"{path}/{identifier}: invalid {key}")
        ms = np.array([r["component_ms"] for r in samples], dtype=float)
        require(ms.shape == (130,) and np.isfinite(ms).all() and (ms>0).all(), f"{path}: bad component_ms")
        median,p90 = np.percentile(ms,[50,90])
        require(np.allclose([median,p90],[raw["median_ms"],raw["p90_ms"]],rtol=0,atol=1e-8),
                f"{path}: recorded percentiles disagree with raw event times")
        if name == "dense":
            med_dense = median
        full_ms = np.array([r["policy_ms"] for r in e2e_samples.values()])
        require(np.isfinite(full_ms).all() and (full_ms>0).all(), f"{run}: invalid E2E measurements")
        rows.append(dict(pair=pair,condition=name,n=len(ms),p50_component_ms=float(median),p90_component_ms=float(p90),
                         p50_speedup_vs_dense=float(med_dense/median),prior_p50_full_policy_ms=float(np.median(full_ms))))
        step_times = np.asarray([r["step_ms"] for r in samples],dtype=float)
        percentiles = np.percentile(step_times,[50,90],axis=0).T
        for step,(median_step,p90_step) in enumerate(percentiles):
            by_step.append(dict(pair=pair,condition=name,step=step,n=len(samples),
                                p50_step_ms=float(median_step),p90_step_ms=float(p90_step)))
    return rows, by_step, raw_hashes


def figure(pair, rows):
    model, steps = MODELS[pair]
    fig, (ax,) = style.layout(1,left=.105,right=.98,bottom=.27,top=.78)
    style.axis(ax, grid="y")
    x = np.arange(len(rows))
    width = .36
    for offset,key,color in ((-.5,"p50_component_ms",style.BLACK),(.5,"p90_component_ms",style.RED)):
        ax.bar(x+width*offset,[r[key] for r in rows],width=width,
               facecolor=color,edgecolor=style.BLACK,linewidth=.40,zorder=3)
    ax.set_xticks(x, [condition_label(r["condition"]) for r in rows])
    ax.set_xlim(-.55,len(rows)-.45)
    style.ticks(ax,style.nice_ticks(0,max(r["p90_component_ms"] for r in rows)*1.025,zero=True))
    ax.set_ylabel("Action expert latency (ms)" if pair == "pi-libero" else "Action DiT latency (ms)")
    ax.set_xlabel("Cosine threshold")
    component = "Gemma action expert" if pair == "pi-libero" else "action DiT"
    style.caption(ax,f"{model} {component} · LIBERO · {steps} denoising steps")
    style.legend(fig,(ax,),[("P50",style.BLACK),("P90",style.RED)])
    return fig


def write_markdown(path, rows_by_pair):
    lines = [
        "# LIBERO action DiT와 action expert 지연시간",
        "",
        "RTX 5090에서 dense와 열한 개 코사인 임계값을 비교했다. Dense부터 Th 0.86까지의 여덟 조건은 기존 측정값을 사용했고, Th 0.84·0.82·0.80·0.78은 새로 측정했다. Spatial 10개 태스크와 LIBERO-10 태스크 0·8·9의 "
        "초기 상태 0–9에서 얻은 첫 dense 관측을 사용했다. 조건별 워밍업 3회 후 같은 관측 130개를 배치 크기 1로 재생했다.",
        "",
        "각 관측에서 같은 CUDA 스트림의 이벤트 쌍으로 스텝별 Transformer 실행 시간(ms)을 측정한 뒤 한 정책 호출 단위로 합산했다. "
        "아래 P50과 P90은 130개 호출에서 구한 백분위수다. 배속은 같은 모델의 dense P50을 해당 조건의 P50으로 나눴다. "
        "마지막 열은 같은 관측에서 이전에 별도로 측정한 전체 정책 호출 P50이다. "
        "3,120개 호출 모두에서 출력한 액션 10개의 SHA-256이 같은 입력·조건의 이전 실행과 일치했다.",
    ]
    for pair,rows in rows_by_pair.items():
        model,steps = MODELS[pair]
        boundary = {
            "pi-libero": "스텝마다 Gemma `_expert_forward`에서 RoPE, 18개 레이어와 마지막 정규화를 측정했다. "
                         "PaliGemma 접두부, 액션·시간 임베딩, 마스크 준비, 액션 출력 투영 및 Euler 업데이트는 측정 구간 밖에 있다.",
            "gr00t-libero": "스텝마다 `AlternateVLDiT.forward`의 시간 인코딩, 32개 Transformer 블록, "
                            "내부 출력 변조·정규화·투영을 측정했다. Backbone, 외부 액션 인코더·디코더 및 Euler 업데이트는 측정 구간 밖에 있다.",
        }[pair]
        component = "Gemma action expert" if pair == "pi-libero" else "action DiT"
        label = "Expert" if pair == "pi-libero" else "DiT"
        lines.extend(["",f"## {model} {component} · {steps}스텝","",boundary,"",
                      f"| 조건 | {label} P50 (ms) | {label} P90 (ms) | {label} P50 배속 | 이전 전체 정책 P50 (ms) |",
                      "|---|---:|---:|---:|---:|"])
        for r in rows:
            lines.append(f"| {condition_label(r['condition'])} | {r['p50_component_ms']:.2f} | "
                         f"{r['p90_component_ms']:.2f} | {r['p50_speedup_vs_dense']:.2f}× | {r['prior_p50_full_policy_ms']:.2f} |")
        lines.extend(["",f"[{model} 그래프 PNG](figures/{pair}.png) · [PDF](figures/{pair}.pdf)"])
    lines.extend(["","스텝별 표는 각 스텝에서 관측 130개의 P50과 P90을 독립적으로 집계한다. 스텝 번호는 0부터 시작한다. "
                  "[GR00T action DiT CSV](gr00t-action-dit.csv) · [π0.5 action expert CSV](pi-action-expert.csv) · [전체 표 CSV](summary.csv) · [스텝별 CSV](by_step.csv)",""])
    path.write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=ROOT)
    p.add_argument("--output-dir", type=Path, default=ROOT)
    args = p.parse_args()
    results = {pair:validate_pair(args.input_dir,pair) for pair in MODELS}
    data = {pair:tables[0] for pair,tables in results.items()}
    output = args.output_dir.resolve()
    output.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(prefix=".render-",dir=output) as directory:
        temp=Path(directory)
        rows = [row for pair_rows in data.values() for row in pair_rows]
        by_step = [row for _,step_rows,_ in results.values() for row in step_rows]
        component_only = {
            pair:[{k:v for k,v in row.items() if k != "prior_p50_full_policy_ms"} for row in model_rows]
            for pair,model_rows in data.items()
        }
        for filename,records in (("summary.csv",rows),("gr00t-action-dit.csv",component_only["gr00t-libero"]),
                                 ("pi-action-expert.csv",component_only["pi-libero"]),("by_step.csv",by_step)):
            with (temp/filename).open("w",newline="") as f:
                writer=csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        write_markdown(temp/"report.ko.md",data)
        for pair,pair_rows in data.items():
            style.save(figure(pair,pair_rows),temp/"figures"/pair)
        files = sorted(p for p in temp.rglob("*") if p.is_file())
        artifact_hashes = {p.relative_to(temp).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        raw_hashes = {k:v for _,_,lookup in results.values() for k,v in lookup.items()}
        result = dict(schema=1,status="complete",conditions=list(MODES),historical_conditions=list(OLD_MODES),
                      new_conditions=list(NEW_MODES),pairs=list(MODELS),samples_per_condition=130,
                      measured_calls=sum(row["n"] for row in rows),
                      fresh_measured_calls=sum(row["n"] for row in rows if row["condition"] in NEW_MODES),
                      summary_rows=len(rows),by_step_rows=len(by_step),
                      raw_sha256=raw_hashes,artifacts_sha256=artifact_hashes)
        marker = temp/"component-complete.json"
        marker.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
        for artifact in [*files,marker]:
            dest=output/artifact.relative_to(temp)
            dest.parent.mkdir(exist_ok=True,parents=True)
            artifact.replace(dest)
    print(output/"report.ko.md",flush=True)


if __name__ == "__main__":
    main()
