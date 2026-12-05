"""Stage four more RTX 5090 thresholds together with twelve-condition policy and action-transformer comparisons."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import tarfile
import tempfile

import package_component

HERE = Path(__file__).resolve().parent
PAIRS = {"pi-libero": (10, 18), "gr00t-libero": (4, 32)}
MODEL = {"pi-libero": "π0.5", "gr00t-libero": "GR00T N1.6"}
OLD = ("dense", "th0.98", "th0.96", "th0.94")
PREVIOUS = ("th0.92", "th0.90")
LAST = ("th0.88", "th0.86")
HISTORICAL = OLD + PREVIOUS + LAST
NEW = ("th0.84", "th0.82", "th0.80", "th0.78")
CONDITIONS = HISTORICAL + NEW
BASE_COMMIT = "5eb13dad6c19b63e73af6c2dba1021650c26681d"
BASE_MANIFEST_SHA = "aa7bbcff3b4af95a63d338cd59e98bf31638c2667827e541bad53f4f6d462e2b"
BASE_URL = f"https://github.com/MyeongHyeonCho/3FLOOR/tree/{BASE_COMMIT}/Threshold_based/5090"
PREVIOUS_COMMIT = "a917b89324fc3782077d7d9eda94716b811c4bf9"
PREVIOUS_MANIFEST_SHA = "4a4425ea9859422189f6c5c97460ab4e5188f611adf211d36302822d98836132"
PREVIOUS_URL = f"https://github.com/MyeongHyeonCho/3FLOOR/tree/{PREVIOUS_COMMIT}/Threshold_based/5090/additional_th092_th090"
LAST_COMMIT = "a2ab0b740523697cba30bdfefe21028032b0a723"
LAST_MANIFEST_SHA = "bf77fa71dfb988e80638a76626ac72905a44d7a459b33d67f7363a894c911b78"
LAST_URL = f"https://github.com/MyeongHyeonCho/3FLOOR/tree/{LAST_COMMIT}/Threshold_based/5090/additional_th088_th086"
RUNTIME = ("hostname", "gpu", "gpu_uuid", "torch_version", "cuda_version")
PLOT_STEMS = ("01a_extension_maps_084_082", "01b_extension_maps_080_078", "02_branch_reuse", "03_policy_latency", "04_success_and_transitions",
              "05_success_by_task", "06_latency_success")


def check(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def describe(data):
    return {"bytes": len(data), "sha256": sha(data)}


def put(stage, relative, data):
    path = stage/relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_json(stage, relative, value):
    put(stage, relative, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(stage, name, rows):
    path = stage/name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def anchored_manifest(path, digest):
    data = path.read_bytes()
    check(sha(data) == digest, f"Invalid manifest for pinned commit: {path}")
    return json.loads(data)


def historical_files(native, previous, last):
    """Index only historical raw data. The source manifests are checked by the caller."""
    check(previous["baseline_commit"] == BASE_COMMIT and previous["baseline_manifest_sha256"] == BASE_MANIFEST_SHA,
          "Historical extensions must descend from the same native run")
    check(previous["new_conditions"] == list(PREVIOUS), "Wrong prior threshold extension")
    index = {}
    check(last["new_conditions"] == list(LAST) and last["previous_extension_commit"] == PREVIOUS_COMMIT and
          last["previous_extension_manifest_sha256"] == PREVIOUS_MANIFEST_SHA and last["baseline_commit"] == BASE_COMMIT,
          "Incorrect provenance for 0.88 / 0.86")
    for doc in (native, previous, last):
        for path, info in doc["files"].items():
            if "/maps/" in path or "/latency/" in path:
                check(path not in index, path)
                index[path] = info
    archives = [item["members"] for item in native["archives"]]
    for extension in (previous, last):
        archives.extend(item["members"] for item in extension["archives"].values())
    for members in archives:
        for path, info in members.items():
            check(path not in index, path)
            index[path] = info
    return index


def mode_source(mode, base, previous, last, results):
    if mode in OLD:
        return base
    if mode in PREVIOUS:
        return previous
    if mode in LAST:
        return last
    return results


def check_manifest_file(raw, info, label):
    check(describe(raw) == {k: info[k] for k in ("bytes", "sha256")}, label)


def preflight(results, base, previous, last, known):
    old_plan, previous_plan, last_plan, full_plan = (read_json(src/"plan.json") for src in (base, previous, last, results))
    plan, map_hashes = {}, {}
    for pair, (steps, layers) in PAIRS.items():
        now, old, mid = full_plan[pair], old_plan[pair], previous_plan[pair]
        check(["th"+v for v in now["thresholds"]] == list(NEW), (pair, "new thresholds"))
        check(["th"+v for v in old["thresholds"]] == list(OLD[1:]), (pair, "old thresholds"))
        check(["th"+v for v in mid["thresholds"]] == list(PREVIOUS), (pair, "previous extension thresholds"))
        check(["th"+v for v in last_plan[pair]["thresholds"]] == list(LAST), (pair, "0.88 / 0.86 cohort"))
        for name, count in (("profile", 26), ("eval", 130)):
            jobs = now[name]
            check(jobs == old[name] == mid[name] == last_plan[pair][name] and len(jobs) == len({q["id"] for q in jobs}) == count, (pair, name))
        check({v["id"] for v in now["eval"]}.isdisjoint(v["id"] for v in now["profile"]), pair)
        plan[pair] = now
        sources = []
        for job in now["profile"]:
            prefix = f'{pair}/profile/{job["id"]}'
            raw = (base/prefix/"samples.csv").read_bytes()
            info = known[prefix+"/samples.csv"]
            check_manifest_file(raw, info, prefix)
            sources.append(dict(episode=job["id"], calls=info["policy_calls"], csv_sha256=sha(raw)))
        hashes = {"dense": None}
        for mode in CONDITIONS[1:]:
            src = mode_source(mode, base, previous, last, results)
            key = f"{pair}/maps/{mode}.json"
            raw = (src/key).read_bytes()
            doc = json.loads(raw)
            if mode in HISTORICAL:
                check_manifest_file(raw, known[key], key)
            check((doc["pair"], doc["threshold"], doc["profile_episodes"], doc["steps"], doc["layers"]) ==
                  (pair, mode[2:], sources, steps, layers), key)
            cells = doc["cells"]
            coords = [(c["step"], c["layer"], c["branch"]) for c in cells]
            all_cells = {(k, l, b) for k in range(steps) for l in range(layers) for b in ("attn","mlp")}
            check(len(cells) == len(all_cells) and set(coords) == all_cells, (key, "coordinates"))
            plan_coords = [tuple(k) for k in doc["plan"]]
            check(len(plan_coords) == len(set(plan_coords)) and
                  set(plan_coords) == {c for c, v in zip(coords, cells) if v["reuse"]} and
                  all(k != 0 for k, _, _ in plan_coords), (key, "plan"))
            hashes[mode] = sha(raw)
        map_hashes[pair] = hashes
    return plan, map_hashes


def load_condition(source, pair, mode, jobs, map_hash, expected_inputs, known):
    directory = source/pair/"eval"/mode
    check({p.stem for p in directory.glob("*.json")} == {j["id"] for j in jobs}, (directory, "episode IDs"))
    key = f"{pair}/latency/{mode}.json"
    timing_raw = (source/key).read_bytes()
    if mode in HISTORICAL:
        check_manifest_file(timing_raw, known[key], key)
    timing = json.loads(timing_raw)
    check((timing["condition"], timing["pair"], timing["map_sha256"], timing["steps"], timing["batch_size"],
           timing["warmups"], timing["n"], len(timing["samples"])) ==
          (mode, pair, map_hash, PAIRS[pair][0], 1, 3, 130, 130), key)
    check(timing["input_manifest_sha256"] == expected_inputs, key)
    rows, record_info, times = [], {}, []
    for job, sample in zip(jobs, timing["samples"], strict=True):
        rel = f'{pair}/eval/{mode}/{job["id"]}.json'
        raw = (source/rel).read_bytes()
        rec = json.loads(raw)
        if mode in HISTORICAL:
            check_manifest_file(raw, known[rel], rel)
        check((rec["job"], rec["condition"], rec["map_sha256"], rec["steps_native"], rec["steps"]) ==
              (job, mode, map_hash, PAIRS[pair][0], PAIRS[pair][0]), rel)
        check('5090' in rec["gpu"] and all(rec[c] == timing[c] for c in RUNTIME), (rel, "runtime"))
        check(type(rec["success"]) is bool and 0 < rec["steps_env"] <= job["cap"] and
              rec["calls"] == math.ceil(rec["steps_env"]/10) == len(rec["latency_ms"]), (rel, "episode"))
        dense = rec if mode == "dense" else read_json(source/pair/"eval/dense"/(job["id"]+".json"))
        check((sample["episode_id"], sample["suite"], sample["task"], sample["init"], sample["noise_seed"],
               sample["initial_observation_sha256"]) ==
              (job["id"], job["suite"], job["task"], job["init"], job["seed"]*1000,
               dense["initial_observation"]), (rel, "dense replay input"))
        if rec["initial_observation"] == dense["initial_observation"]:
            check(sample["action_sha256"] == rec["first_action_sha256"], (rel, "first action on identical input"))
        check(math.isfinite(sample["policy_ms"]) and sample["policy_ms"] > 0, (rel, "latency"))
        rows.append(rec)
        times.append(sample["policy_ms"])
        record_info[rel] = {**describe(raw), "calls": rec["calls"]}
    return rows, times, record_info


def p90(values):
    ordered = sorted(values)
    index = (len(ordered)-1)*0.9
    a, b = math.floor(index), math.ceil(index)
    return ordered[a] + (index-a)*(ordered[b]-ordered[a])


def verify_csv_rows(printed, derived, name):
    check(len(printed) == len(derived), (name, "length"))
    for i, (line, expected) in enumerate(zip(printed, derived, strict=True)):
        for k, value in line.items():
            check(k in expected, (name, k))
            want = expected[k]
            ok = math.isclose(float(value), want, rel_tol=1e-10, abs_tol=1e-10) if isinstance(want, (int, float)) else value == want
            check(ok, (name, i, k, value, want))


def summarize(pair, mode, data, dense, reuse):
    rows, times = data
    baseline, baseline_ms = dense
    for a, b in zip(baseline,rows,strict=True):
        check(all(a[key] == b[key] for key in ("job", "initial_state", "instruction", *RUNTIME)),
              (pair,mode,b["job"]["id"],"mismatched dense reset or runtime"))
    wins = sum(r["success"] for r in rows)
    med = statistics.median(times)
    overall = dict(pair=pair, condition=mode, episodes=len(rows), success=wins, success_pct=100*wins/len(rows),
                   gained=sum(b["success"] and not a["success"] for a,b in zip(baseline,rows)),
                   lost=sum(a["success"] and not b["success"] for a,b in zip(baseline,rows)),
                   initial_observation_hash_mismatches=sum(a["initial_observation"] != b["initial_observation"]
                                                          for a,b in zip(baseline,rows)),
                   timed_calls=len(times), median_ms=med, p90_ms=p90(times),
                   speedup_vs_dense=statistics.median(baseline_ms)/med, reuse_cells=reuse, gpu=rows[0]["gpu"])
    task_groups = {}
    for r, ms in zip(rows, times, strict=True):
        j = r["job"]
        task_groups.setdefault((j["suite"], j["task"]), []).append((r["success"], ms))
    tasks = []
    for (suite, task), entries in task_groups.items():
        successes, sample_ms = zip(*entries, strict=True)
        tasks.append(dict(pair=pair, condition=mode, suite=suite, task=task, episodes=len(entries), success=sum(successes),
                          timed_calls=len(entries), median_ms=statistics.median(sample_ms), p90_ms=p90(sample_ms)))
    return overall, tasks


def exact_mcnemar(gain, lost):
    n = gain+lost
    return min(1, 2*sum(math.comb(n,k) for k in range(min(gain,lost)+1))/(2**n))


def paired_reports(stage, results, conditions=CONDITIONS):
    success, latency = [], []
    for pair, modes in results.items():
        for ref, target in combinations(conditions, 2):
            a, a_ms = modes[ref]
            b, b_ms = modes[target]
            transitions = Counter((x["success"],y["success"]) for x,y in zip(a,b,strict=True))
            gain, loss = transitions[(False, True)], transitions[(True, False)]
            common = dict(pair=pair, reference=ref, target=target, n=len(a))
            success.append(dict(**common, both_succeeded=transitions[(True,True)], both_failed=transitions[(False,False)],
                                gained=gain, lost=loss, delta_percentage_points=100*(gain-loss)/len(a),
                                mcnemar_exact_two_sided=exact_mcnemar(gain,loss)))
            # Positive paired saving means that the target completed its policy call faster.
            saved = [x-y for x,y in zip(a_ms,b_ms,strict=True)]
            latency.append(dict(**common, reference_p50_ms=statistics.median(a_ms), target_p50_ms=statistics.median(b_ms),
                                p50_speedup=statistics.median(a_ms)/statistics.median(b_ms),
                                median_paired_saving_ms=statistics.median(saved), mean_paired_saving_ms=statistics.mean(saved),
                                target_faster=sum(d>0 for d in saved), tied=sum(d==0 for d in saved),
                                target_slower=sum(d<0 for d in saved)))
    write_csv(stage, "paired_success.csv", success)
    write_csv(stage, "paired_latency.csv", latency)


def archive_episodes(source, stage, pair, index):
    dest = stage/pair/"eval-additional.tar.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=6) as gz:
        with tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as tf:
            for key in sorted(index):
                raw = (source/key).read_bytes()
                check_manifest_file(raw,index[key],key)
                info = tarfile.TarInfo(key)
                info.size, info.mtime, info.mode = len(raw), 0, 0o644
                tf.addfile(info,io.BytesIO(raw))
    with tarfile.open(dest, "r:gz") as tf:
        check(tf.getnames() == sorted(index), dest)
        for item in tf:
            check_manifest_file(tf.extractfile(item).read(),index[item.name],item.name)
    return {**describe(dest.read_bytes()), "members": index}


def source_artifacts(results, base, previous, last, stage, base_manifest, previous_manifest, last_manifest):
    for name in ("runner.py", "time_5090.py", "orchestrate_5090.py", "run-pair-5090.sh", "status_5090.py",
                 "plot_twelve_conditions_5090.py", "audit_extension_5090.py", "package_component.py",
                 "recheck_initial_observation.py"):
        put(stage, f"reproduction/th-cosine-5090-084-078/{name}", (results/name).read_bytes())
    put(stage,"reproduction/th-cosine-5090-084-078/pack_extension.py",Path(__file__).read_bytes())
    for name in ("parallel_conformance.json", "rollout_schedule.json", "5090-complete.json",
                 "audit-extension-maps.json", "audit-extension-final.json", "initial-observation-recheck.json"):
        put(stage,"provenance/"+name,(results/name).read_bytes())
    put(stage,"provenance/published_base_manifest.json",base_manifest.read_bytes())
    put(stage,"provenance/published_previous_manifest.json",previous_manifest.read_bytes())
    put(stage,"provenance/published_last_manifest.json",last_manifest.read_bytes())
    put(stage,"provenance/historical_component_sha256.json",(results/"historical_component_sha256.json").read_bytes())
    inherited = (
        (base.parent/"coco_style.py", "reproduction/coco_style.py", read_json(base_manifest)),
        (base/"plot_5090.py", "reproduction/th-cosine-native-results/plot_5090.py", read_json(base_manifest)),
        (last/"plot_eight_conditions_5090.py", "reproduction/th-cosine-5090-088-086/plot_eight_conditions_5090.py", read_json(last_manifest)),
        (previous/"plot_extension_5090.py", "reproduction/th-cosine-5090-extension/plot_extension_5090.py", read_json(previous_manifest)),
    )
    for src, rel, source_index in inherited:
        raw = src.read_bytes()
        check_manifest_file(raw, source_index["files"][rel], rel)
        put(stage,rel,raw)
    return read_json(results/"parallel_conformance.json"), read_json(results/"rollout_schedule.json")


def verify_markers(results, maps):
    done = read_json(results/"5090-complete.json")
    check(set(done["pairs"]) == set(PAIRS) and set(done["conditions"]) == {"dense", *NEW}, "Incomplete run")
    qa, schedule = read_json(results/"parallel_conformance.json"), read_json(results/"rollout_schedule.json")
    check(len(qa["checks"]) == 3*2*(1+len(NEW)) and qa["passed"] == all(not r["differences"] for r in qa["checks"]), "Parity")
    check(schedule["worker_limit"] >= 1 and (qa["passed"] or schedule["worker_limit"] == 1), "Rollout concurrency")
    for filename, phase in (("audit-extension-maps.json", "maps"), ("audit-extension-final.json", "full")):
        audit = read_json(results/filename)
        check(audit["status"] == "pass" and audit["phase"] == phase and set(audit["pairs"]) == set(PAIRS), filename)
        for pair, item in audit["pairs"].items():
            expected = {m: maps[pair][m] for m in ("dense", *NEW)}
            check(item["map_sha256"] == expected and item["profile_episodes"] == 26, (filename, pair))
            if phase == "full":
                check(set(item["evaluation"]["per_arm"]) == set(expected), (filename, pair, "final audit"))


def figures(results, stage, summaries):
    src = results/"public/figures"
    validation = read_json(src/"coco-validation.json")["figures"]
    stems = {"00_twelve_condition_overview"} | {f"{p}/{stem}" for p in PAIRS for stem in PLOT_STEMS}
    check(set(validation) == stems, ("Incomplete plotted set", set(validation)^stems))
    plotted = read_csv(src/"twelve_condition_results.csv")
    keyed = {(r["pair"], r["condition"]): r for r in plotted}
    check(len(plotted) == len(keyed) == len(summaries), "Incomplete figure values")
    verify_csv_rows([keyed[r["pair"],r["condition"]] for r in summaries],summaries,"twelve-condition plots")
    required = {f"{stem}.{ext}" for stem in stems for ext in ("pdf", "png")}
    required |= {"README.md", "coco-validation.json", "twelve_condition_results.csv"}
    extras = [p for p in src.rglob("*") if p.is_file() and p.relative_to(src).as_posix() not in required]
    check(all(p.suffix.lower() in {".csv", ".json", ".md"} for p in extras), ("Unexpected figure artifacts", extras))
    for name in sorted(required | {p.relative_to(src).as_posix() for p in extras}):
        data = (src/name).read_bytes()
        check(data, name)
        if name.endswith(".pdf"):
            check(data.startswith(b"%PDF"),name)
        elif name.endswith(".png"):
            check(data.startswith(b"\x89PNG\r\n\x1a\n"),name)
        put(stage,"figures/"+name,data)


def readme(stage, records, qa, schedule):
    lines = ["# RTX 5090 · LIBERO 추가 임계값 0.84·0.82·0.80·0.78", "",
        "π0.5와 GR00T N1.6에서 임계값 0.84·0.82·0.80·0.78을 추가해 각각 130개의 동일한 초기 상태로 평가했다. "
        "이번에 추가한 폐루프 에피소드는 1,040개다. 단독 GPU에서는 각각 1,040회씩 전체 정책 지연시간과 액션 Transformer 내부 시간을 별도 측정했다. "
        "전체 열두 조건의 비교에는 [기존 dense·0.98·0.96·0.94 실측]("+BASE_URL+")·"
        "[0.92·0.90 실측]("+PREVIOUS_URL+")·[0.88·0.86 실측]("+LAST_URL+")을 포함했다. 각 모델의 프로파일링 26회와 기존 여덟 조건의 수치를 재사용했다.", "",
        "[모든 그림](figures/README.md) · [조건별 비교](summary.csv) · [태스크별 비교](by_task.csv) · "
        "[짝지은 성공 전환](paired_success.csv) · [짝지은 지연시간](paired_latency.csv) · [액션 Transformer 내부 지연시간](component/report.ko.md)", "",
        "| 모델 | 조건 | 성공 | 성공률 | 재사용 칸 | E2E P50 | E2E P90 | dense 대비 속도 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in records:
        pair = row["pair"]
        steps,layers = PAIRS[pair]
        lines.append(f'| {MODEL[pair]} | {row["condition"]} | {row["success"]}/130 | {row["success_pct"]:.2f}% | '
                     f'{row["reuse_cells"]}/{steps*layers*2} | {row["median_ms"]:.2f} ms | {row["p90_ms"]:.2f} ms | '
                     f'{row["speedup_vs_dense"]:.3f}× |')
    lines.extend(["", "## 실험 조건", "",
        "- LIBERO-Spatial 태스크 0–9는 최대 280 환경 스텝, LIBERO-10 태스크 0·8·9는 최대 520 스텝이다. "
        "프로파일링은 태스크당 init 20·21, 평가는 init 0–9이다. 각 조건의 성공률 분모는 Spatial 100회와 LIBERO-10 30회다.",
        "- π0.5는 네이티브 10스텝 × 18층, GR00T N1.6은 4스텝 × 32층이다. 각 층의 attention/MLP를 독립적으로 처리한다. "
        "두 정책 모두 호출당 최대 10개 액션을 실행한다. 첫 denoising 스텝은 항상 계산한다. "
        "에피소드마다 같은 총 가중치를 준 경험적 코사인 P10이 임계값 이상이면 마지막 실제 계산 출력을 재사용한다.",
        f'- 직렬·병렬 비교 {len(qa["checks"])}건 중 {sum(not v["differences"] for v in qa["checks"])}건에서 비교 필드가 모두 일치했다. '
        f'공식 롤아웃의 동시 워커 한도는 {schedule["worker_limit"]}개였다. 검증용 실행은 성공률 분모에서 제외했다. '
        '[병렬 동등성 기록](provenance/parallel_conformance.json) · [스케줄](provenance/rollout_schedule.json)',
        "- 공식 지연시간은 130개 held-out 에피소드의 첫 dense 관측과 CPU 노이즈 시드를 고정해 각 조건에서 한 번씩 측정했다. "
        "GPU 단독, 배치 1, 제외한 워밍업 3회 후 측정했다. 입력 전처리부터 CPU 액션 배열 반환까지 GPU 동기화를 포함한다. "
        "시뮬레이터와 리셋은 측정 밖에 있다. 병렬 폐루프 에피소드 JSON의 호출별 지연시간은 진단용이다. "
        "추가 조건은 후속 세션에서 측정했으므로 과거 조건과의 지연시간 차이에는 세션 간 변동이 포함될 수 있다.",
        '- 폐루프 초기 상태와 지시문은 동일하다. 같은 초기 상태에서 첫 관측 해시가 dense와 다른 에피소드 수는 '
        f'추가 1,040회 중 {sum(r["initial_observation_hash_mismatches"] for r in records if r["condition"] in NEW)}개였다. '
        '첫 관측 해시가 같으면 동일 조건에서 최초 액션까지 비트 단위로 대조했다.',
        '- GR00T Th 0.80에서 관측 해시가 달랐던 한 에피소드를 단독 GPU로 한 번 재검증했다. '
        '관측과 고정 입력의 첫 액션이 모두 일치할 때 재실행 기록을 채택한다. '
        '[최초 기록과 재검증 기록](provenance/initial-observation-recheck.json)',
        "- 속도비는 기준 P50과 비교 대상 P50의 비율이다. paired_latency.csv의 paired saving은 같은 입력에서 "
        "기준 지연시간에서 대상 지연시간을 뺀 값이다. paired_success.csv의 McNemar p는 양측 정확검정의 다중비교 보정 전 값이다.",
        "", "## 원자료와 재현", "",
        "- [π0.5 에피소드 520개](pi-libero/eval-additional.tar.gz) · [GR00T 에피소드 520개](gr00t-libero/eval-additional.tar.gz) · "
        "[두 모델 평가 계획](plan.json) · [원자료별 SHA-256과 크기](artifact_manifest.json)",
        "- [π0.5의 맵](pi-libero/maps/) · [GR00T의 맵](gr00t-libero/maps/) · "
        "[π0.5 독립 지연시간](pi-libero/latency/) · [GR00T 독립 지연시간](gr00t-libero/latency/) · "
        "[맵 검증](provenance/audit-extension-maps.json) · [최종 검증](provenance/audit-extension-final.json)",
        "- [액션 모듈 요약](component/summary.csv)과 [스텝별 지연시간](component/by_step.csv)의 값은 별도 계측한 CUDA 이벤트에서 나온다. 데이터는 이번 8개 모델·임계값 조합 1,040회와 앞선 16개 조합 2,080회로 구성된다. "
        "각 모델의 계측 범위와 조건별 CUDA 이벤트 원자료는 [모듈 보고서](component/report.ko.md)에서 확인할 수 있다.",
        "- [추가 조건용 실행 코드](reproduction/th-cosine-5090-084-078/)와 "
        "[기존 어댑터·실행 환경·코드]("+BASE_URL+"/reproduction)를 같은 프로젝트 루트에 복원한다. "
        "기존 원자료의 프로파일을 압축 해제한 뒤 추가 실행 작업 디렉터리에 모델별 profile을 연결한다. "
        "측정 입력 배열은 공개 산출물에서 제외했다. 원본 dense 평가를 다시 실행하면 첫 관측 캐시를 복원할 수 있다. "
        "저장된 관측·액션 SHA-256으로 복원 결과를 대조한다. 배포된 셸 래퍼의 TH_PROJECT는 원래 프로젝트 절대 경로다.",
        "", "이 디렉터리에서 결과 파일을 검사하고 추가 에피소드를 풀 수 있다.", "", "```bash",
        "sha256sum -c artifact_checksums.sha256", "tar -xzf pi-libero/eval-additional.tar.gz",
        "tar -xzf gr00t-libero/eval-additional.tar.gz", "```", ""])
    put(stage,"README.md","\n".join(lines).encode())


def build(results, base, previous, last, base_manifest, previous_manifest, last_manifest, stage):
    manifest = anchored_manifest(base_manifest, BASE_MANIFEST_SHA)
    mid = anchored_manifest(previous_manifest, PREVIOUS_MANIFEST_SHA)
    recent = anchored_manifest(last_manifest, LAST_MANIFEST_SHA)
    known = historical_files(manifest, mid, recent)
    plan, maps = preflight(results, base, previous, last, known)
    verify_markers(results, maps)
    payload = {"schema": 3, "baseline_commit": BASE_COMMIT, "baseline_manifest_sha256": BASE_MANIFEST_SHA,
               "previous_extension_commit": PREVIOUS_COMMIT, "previous_extension_manifest_sha256": PREVIOUS_MANIFEST_SHA,
               "last_extension_commit": LAST_COMMIT, "last_extension_manifest_sha256": LAST_MANIFEST_SHA,
               "historical_conditions": list(HISTORICAL), "conditions_compared": list(CONDITIONS),
               "new_conditions": list(NEW), "new_closed_loop_episodes": 1040, "new_isolated_timings": 1040, "new_component_timings": 1040,
               "archives": {}, "pairs": {}}
    qa, schedule = source_artifacts(results, base, previous, last, stage, base_manifest, previous_manifest, last_manifest)
    summaries, all_tasks, all_data = [], [], {}
    for pair in PAIRS:
        modes, index = {}, {}
        jobs = plan[pair]["eval"]
        expected_inputs = manifest["pairs"][pair]["latency_input_manifest_sha256"]
        check(expected_inputs == mid["pairs"][pair]["input_manifest_sha256"] == recent["pairs"][pair]["input_manifest_sha256"], (pair, "prior timing inputs"))
        for mode in CONDITIONS:
            src = mode_source(mode, base, previous, last, results)
            rows,times,entries = load_condition(src, pair, mode, jobs, maps[pair][mode], expected_inputs, known)
            modes[mode] = rows,times
            reuse = 0 if mode == "dense" else len(read_json(src/pair/"maps"/(mode+".json"))["plan"])
            summary,tasks = summarize(pair,mode,modes[mode],modes["dense"],reuse)
            summaries.append(summary)
            all_tasks.extend(tasks)
            if mode in NEW:
                index.update(entries)
                for label in ("maps", "latency"):
                    rel = f"{pair}/{label}/{mode}.json"
                    put(stage,rel,(src/rel).read_bytes())
        all_data[pair] = modes
        for src, which in ((base, OLD), (previous, ("dense", *PREVIOUS)), (last, ("dense", *LAST)), (results, ("dense", *NEW))):
            for file, table in (("summary.csv",summaries),("by_task.csv",all_tasks)):
                relevant = [r for r in table if r["pair"] == pair and r["condition"] in which]
                verify_csv_rows(read_csv(src/pair/file),relevant,src/pair/file)
                if src == results:
                    put(stage,f"{pair}/{file}",(src/pair/file).read_bytes())
        check(len(index) == 520, pair)
        payload["archives"][f"{pair}/eval-additional.tar.gz"] = archive_episodes(results,stage,pair,index)
        payload["pairs"][pair] = {"episodes_per_condition":130, "isolated_calls_per_condition":130,
                                  "map_sha256":{k: maps[pair][k] for k in NEW},
                                  "input_manifest_sha256":expected_inputs}
    write_json(stage,"plan.json",plan)
    write_csv(stage,"summary.csv",summaries)
    write_csv(stage,"by_task.csv",all_tasks)
    paired_reports(stage,all_data)
    sources = {mode: mode_source(mode, base, previous, last, results) for mode in CONDITIONS}
    payload["component"] = package_component.stage_results(results, stage, sources, NEW, summaries)
    figures(results,stage,summaries)
    readme(stage,summaries,qa,schedule)
    put(stage,".gitattributes",b"* -text\n")
    payload["files"] = {p.relative_to(stage).as_posix(): describe(p.read_bytes()) for p in sorted(stage.rglob("*")) if p.is_file()}
    check(all(info["bytes"] < 50*1024**2 for info in payload["files"].values()), "Staged file exceeds 50 MiB")
    write_json(stage,"artifact_manifest.json",payload)
    files = dict(payload["files"])
    files["artifact_manifest.json"] = describe((stage/"artifact_manifest.json").read_bytes())
    sums = "".join(f'{files[name]["sha256"]}  {name}\n' for name in sorted(files))
    put(stage,"artifact_checksums.sha256",sums.encode())
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--previous", type=Path, help="Working result tree for 0.92 and 0.90")
    parser.add_argument("--last", type=Path, help="Working result tree for 0.88 and 0.86")
    parser.add_argument("--last-manifest", type=Path, help="artifact_manifest.json from commit a2ab0b7")
    parser.add_argument("--previous-manifest", type=Path, help="artifact_manifest.json from commit a917b89")
    parser.add_argument("--base-manifest", type=Path, help="Original artifact_manifest.json from the fixed parent commit")
    parser.add_argument("--out", type=Path, help="Absent or empty destination directory")
    parser.add_argument("--preflight", action="store_true", help="Check prior source hashes, all profile sources and the new maps now")
    args = parser.parse_args()
    args.results = args.results.resolve()
    base = (args.base or args.results.parent/"th-cosine-native-results").resolve()
    previous = (args.previous or args.results.parent/"th-cosine-5090-extension").resolve()
    last = (args.last or args.results.parent/"th-cosine-5090-088-086").resolve()
    last_anchor = args.last_manifest or args.results/"published_last_manifest.json"
    anchor = args.base_manifest or args.results/"published_base_manifest.json"
    prev_anchor = args.previous_manifest or args.results/"published_previous_manifest.json"
    if args.preflight:
        manifest = anchored_manifest(anchor, BASE_MANIFEST_SHA)
        prev_manifest = anchored_manifest(prev_anchor, PREVIOUS_MANIFEST_SHA)
        recent = anchored_manifest(last_anchor, LAST_MANIFEST_SHA)
        known = historical_files(manifest, prev_manifest, recent)
        plan, maps = preflight(args.results, base, previous, last, known)
        verified = 0
        for pair in PAIRS:
            expected_inputs = manifest["pairs"][pair]["latency_input_manifest_sha256"]
            check(expected_inputs == prev_manifest["pairs"][pair]["input_manifest_sha256"] == recent["pairs"][pair]["input_manifest_sha256"], pair)
            summaries, tasks, averages = [], [], {}
            for mode in HISTORICAL:
                source = mode_source(mode, base, previous, last, args.results)
                rows, times, _ = load_condition(source,pair,mode,plan[pair]["eval"],maps[pair][mode],expected_inputs,known)
                averages[mode] = rows, times
                reuse = 0 if mode == "dense" else len(read_json(source/pair/"maps"/(mode+".json"))["plan"])
                summary, detail = summarize(pair,mode,averages[mode],averages["dense"],reuse)
                summaries.append(summary)
                tasks.extend(detail)
                verified += len(rows)
            for source, group in ((base, OLD), (previous, ("dense", *PREVIOUS)), (last, ("dense", *LAST))):
                for name, records in (("summary.csv",summaries), ("by_task.csv",tasks)):
                    verify_csv_rows(read_csv(source/pair/name),[r for r in records if r["condition"] in group],source/pair/name)
        sources = {mode: mode_source(mode, base, previous, last, args.results) for mode in HISTORICAL}
        component_history = package_component.preflight(args.results, sources)
        print(json.dumps({"baseline_commit":BASE_COMMIT, "last_extension_commit":LAST_COMMIT,
                          "historical_component_timings":component_history,"previous_extension_commit":PREVIOUS_COMMIT,
                          "verified_historical_rollouts":verified,"verified_paired_historical_timings":verified,
                          "verified_profile_sources":52,"new_maps":{p:{m:v[m] for m in NEW} for p,v in maps.items()}},indent=2))
        return
    if args.out is None:
        parser.error("--out required for packaging")
    out = args.out.resolve()
    check(out not in (args.results, base, previous, last) and last not in out.parents and base not in out.parents and
          previous not in out.parents and out not in args.results.parents and
          (not out.exists() or out.is_dir() and not any(out.iterdir())), "Use an absent or empty distinct staging directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pack-extension-", dir=out.parent) as temp:
        stage = Path(temp)/"additional_th084_th078"
        stage.mkdir()
        payload = build(args.results,base,previous,last,anchor,prev_anchor,last_anchor,stage)
        if out.exists():
            out.rmdir()
        stage.rename(out)
    print(json.dumps({"destination":str(out), "hashed_files":len(payload["files"])+1,
                      "new_episodes":1040, "new_full_policy_timed_calls":1040, "new_component_timed_calls":1040},indent=2))


if __name__ == "__main__":
    main()
