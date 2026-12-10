"""Export exp5 DiTPA-tau to 3FLOOR DiTPA_baseline/hinton/tau/ (maps/, tau_sweep.csv, success.csv, README.md, code/),
sanitized like export_3floor.py (paths -> ${PROJECT_ROOT} etc., no other users' names); fails if anything leaks.
  python3 export_tau.py
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import export_3floor as EX

HERE = Path(__file__).resolve().parent
DST = Path(os.environ.get("EXPORT_TAU_DST", Path.home() / "git/3FLOOR/DiTPA_baseline/hinton/tau"))  # override for dry runs
PAIRS = ("pi-libero", "gr00t-libero", "gr00t-robocasa", "xiaomi-robocasa")
NAME = {"pi-libero": "π0.5 · LIBERO", "gr00t-libero": "GR00T N1.6 · LIBERO", "gr00t-robocasa": "GR00T N1.6 · RoboCasa Kitchen 24",
        "xiaomi-robocasa": "Xiaomi-Robotics-1 · RoboCasa Kitchen 24"}
CODE = ("fit_tau.py", "tau_eval_maps.py", "run_tau.sh", "export_tau.py", "subset_pi05.py", "th_subsets.py",
        "run_th_subsets_worker.sh", "run_subsets.sh", "fit_subsets.py", "fit_tau_ext.py", "run_tau_gr_now.sh",
        "run_tau_rc.sh", "run_tau_ladder.sh", "run_tau_ladder_pi.sh", "fit_tau_xiaomi.py", "run_tau_xr.sh", "run_next_1207.sh", "comparison_check.py")
LADDER_WORK = {"pi-libero": "pi05", "gr00t-libero": "gr00t-libero", "gr00t-robocasa": "gr00t-robocasa"}
TH_CELLS = {"pi-libero": {"0.940": 231, "0.960": 212, "0.980": 157}, "gr00t-libero": {"0.940": 105, "0.960": 81, "0.980": 47}}


def rows(p: Path):
    return list(csv.DictReader(p.open())) if p.exists() else []


def fmt(x, f="{:.2e}"):
    if x in ("", None):
        return "–"
    if f == "{:.3f}" and float(x) < 0.001:
        return f"{float(x):.1e}"
    return f.format(float(x))


def main():
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "maps").mkdir(parents=True)
    (DST / "code").mkdir()
    sweep, success, fits, plans, ladders, lad_rows = [], [], {}, {}, {}, []
    for pair in PAIRS:
        res = HERE / "results" / pair / "tau"
        if not (res / "fit_tau.json").exists():
            continue
        fits[pair] = json.loads((res / "fit_tau.json").read_text())
        (DST / "maps" / pair).mkdir()
        for f in sorted((HERE / "maps" / pair / "tau").glob("*.json")):
            EX.copy_clean(f, DST / "maps" / pair / f.name)
        EX.copy_clean(res / "fit_tau.json", DST / f"fit_tau_{pair}.json")
        sweep += rows(res / "tau_sweep.csv")
        sub = HERE / "results" / pair / "subsets" / "fit_subsets.json"
        if sub.exists():
            EX.copy_clean(sub, DST / f"state_aware_subsets_{pair}.json")
        if (res / "eval_plan.json").exists():
            plans[pair] = json.loads((res / "eval_plan.json").read_text())
            cl = {r["condition"]: r for r in rows(res / "closed_loop" / "summary.csv")}
            dense = cl.get("dense", {})
            for m in plans[pair]["maps"]:
                r = cl.get(m["map"], {})
                success.append({"pair": pair, "label": m["label"], "map": m["map"], "reuse_steps": " ".join(map(str, m.get("steps", []))),
                                "status": m["status"], "success": r.get("success", ""), "episodes": r.get("episodes", ""),
                                "dense_success": dense.get("success", ""), "gained": r.get("gained", ""), "lost": r.get("lost", ""),
                                "mcnemar_exact_p": r.get("mcnemar_exact_p", ""), "gpu": r.get("gpu", "")})
            for f in sorted((res / "closed_loop").glob("*.csv")):
                EX.copy_clean(f, DST / f"closed_loop_{pair}_{f.name}")
            work = HERE / "work" / ("pi05" if pair == "pi-libero" else pair) / "tau" / ("all/out" if pair == "xiaomi-robocasa" else "out")
            if work.exists():
                EX.tar_dir(work, DST / f"closed_loop_{pair}_eval.tar.gz", f"{pair}/tau_eval")
        # tau ladder below the plan's grid (user request 12-06), fit_tau_ext.py + run_tau_ladder*.sh
        if (res / "ladder_A.json").exists():
            ladders[pair] = json.loads((res / "ladder_A.json").read_text())
            EX.copy_clean(res / "ladder_A.json", DST / f"ladder_A_{pair}.json")
            EX.copy_clean(res / "tau_sweep_ext.csv", DST / f"tau_sweep_ext_{pair}.csv")
            lad_cl = {r["condition"]: r for r in rows(res / "closed_loop_ladder" / "summary.csv")}
            main_cl = {r["condition"]: r for r in rows(res / "closed_loop" / "summary.csv")}
            main_steps = {tuple(m.get("steps", [])): m["map"] for m in plans.get(pair, {}).get("maps", []) if m.get("status") == "run"}
            lad_names = {tuple(json.loads(f.read_text())["selected"]): f.stem
                         for f in sorted((HERE / "maps" / pair / "tau_ladder_run").glob("*.json"))}
            for x in ladders[pair]["ladder"]:
                st = tuple(x["steps"])
                if st in lad_names:
                    name, cl = lad_names[st], lad_cl
                    status = "사다리 실행" if lad_cl.get(lad_names[st]) else "사다리 실행 중"
                elif st in main_steps:
                    name, cl, status = main_steps[st], main_cl, "1차 τ 실행"
                else:
                    name, cl = x["map"], {}
                    status = f"기존 exp5 n={len(st)}과 같은 맵" if x["contiguous"] else "돌리지 않음"
                r = cl.get(name, {})
                lad_rows.append({"pair": pair, "map": x["map"], "run_as": name if r else "", "reuse_steps": " ".join(map(str, st)),
                                 "tau_min": x["tau_range"][0], "tau_max": x["tau_range"][1], "saving_cells": x["saving_cells"],
                                 "sel_mse_median": x.get("sel_mse_median", x.get("calib_mse_median")),
                                 "contiguous": x["contiguous"], "closed_loop": status, "success": r.get("success", ""),
                                 "episodes": r.get("episodes", ""), "dense_success": cl.get("dense", {}).get("success", "") if r else "",
                                 "gained": r.get("gained", ""), "lost": r.get("lost", ""), "mcnemar_exact_p": r.get("mcnemar_exact_p", ""),
                                 "libero_10_success": r.get("libero_10_success", ""),
                                 "libero_spatial_success": r.get("libero_spatial_success", "")})
            for f in sorted((res / "closed_loop_ladder").glob("*.csv")):
                EX.copy_clean(f, DST / f"closed_loop_ladder_{pair}_{f.name}")
            lw = HERE / "work" / LADDER_WORK.get(pair, "-") / "tau_ladder" / "out"
            if lw.exists() and (res / "closed_loop_ladder" / "summary.csv").exists():
                EX.tar_dir(lw, DST / f"closed_loop_ladder_{pair}_eval.tar.gz", f"{pair}/tau_ladder_eval")
    for name, data in (("tau_sweep.csv", sweep), ("success.csv", success), ("ladder_success.csv", lad_rows)):
        if data:
            keys = list(dict.fromkeys(k for r in data for k in r))
            with (DST / name).open("w", newline="") as f:
                w = csv.DictWriter(f, keys)
                w.writeheader()
                w.writerows(data)
    for c in CODE:
        EX.copy_clean(HERE / c, DST / "code" / c)
    if (HERE / "results" / "ditpa_comparison_check.csv").exists():  # comparison_check.py (user request 12-11)
        EX.copy_clean(HERE / "results" / "ditpa_comparison_check.csv", DST / "ditpa_comparison_check.csv")
    (DST / "README.md").write_text(EX.clean(readme(fits, sweep, success, lad_rows)))
    EX.scan(DST)
    print("exported to", DST)


def readme(fits, sweep, success, lad_rows=()):
    L = []
    w = L.append
    w("# DiTPA-τ: 유사도 임계값으로 후보를 고르는 DiTPA S2 (Hinton)\n")
    w("팀 계획 \"exp5_ditpa 추가: DiTPA S2의 유사도 임계값 후보 선정 반영\"을 실행한 결과다. 기존 exp5 결과(`../`)는 바꾸지 않았다.\n")
    w("## 규칙\n")
    w("1. 칸 값: (층, 분기, step j, step k), j<k마다 step j 출력과 step k 출력의 FP32 코사인을 구하고, 보정 call 전체에서 "
      "에피소드 가중치를 같게 둔 경험적 P10을 쓴다. Threshold 러너의 `fit`과 같은 알고리즘이다.")
    w("2. step 점수 s(k, r): step k의 모든 층 × {attn, mlp} 칸에서 q10(·, ·, r, k)를 묶는다. 규칙 A(주)는 칸 평균, 규칙 B(보조)는 칸 최솟값이다.")
    w("3. 후보 C(τ): last = 0에서 시작해 k = 1…K−1을 차례로 본다. s(k, last) ≥ τ이면 후보에 넣고, 아니면 last = k로 바꾼다. step 0은 항상 계산한다.")
    w("4. 후보마다 단독 생략 MSE를 구한다. 값은 기존 DiTPA 보정 call의 중앙값(Hinton)이고, 작은 순서로 정렬한다.")
    w("5. 맵 두 가지를 만든다.")
    w("   - D_τ: C(τ) 전체를 재사용한다.")
    w("   - D_τ,n: MSE가 작은 n개만 재사용한다. |C| < n이면 불가로 기록한다.")
    w("6. 최종 맵에서 실제 last 기준으로 s(k, last) ≥ τ를 다시 확인한다. 어긴 step은 빼고 `dropped_on_recheck`에 남긴다.")
    w("7. 재사용 방식: 선택한 step은 모든 층의 attn·mlp 출력을 마지막으로 계산한 step의 출력으로 대신한다. Euler 갱신, adaLN, gate는 계산한다.")
    w("8. τ는 0.900–0.995를 0.005 간격으로 본다.")
    w("9. 오프라인 MSE는 맵을 실제로 재사용한 상태에서 잰 값이다(`subset_pi05.py`, `th_subsets.py`).\n")
    w("## 프로파일 출처와 확인\n")
    for pair, f in fits.items():
        chk = f.get("threshold_check") or {}
        c = "; ".join(f"τ={k}: q10 {v['q10_equal']} 일치, 재사용 칸 {v['plan_cells']} = Threshold {v['threshold_map_cells']}"
                      for k, v in chk.items())
        w(f"- {NAME[pair]}: {f['profile']['source']} ({f['profile']['episodes']} 에피소드, {f['profile']['calls']} call)"
          + (f". Threshold 맵과 비교: {c}" if c else ""))
    w("")
    w("## τ 스윕 (D_τ, 규칙 A·B)\n")
    w("- 표의 값은 명목 절감(재사용 칸 ÷ 전체 칸)과 오프라인 action MSE 중앙값이다.")
    w("- π0.5 선택 MSE는 exp2 train 140 call, test MSE는 exp2 test 140 call에서 쟀다. GR00T는 보정 call에서 쟀다.")
    w("- Threshold 열은 같은 τ에서 Threshold 맵이 재사용하는 칸 수다. 전체 칸은 π0.5 360, GR00T 256, Xiaomi 360이다.\n")
    for pair in fits:
        rs = [r for r in sweep if r["pair"] == pair and r["map"] == "D_tau"]
        selk = "train_mse_median" if pair == "pi-libero" else "calib_mse_median"
        w(f"### {NAME[pair]}\n")
        w("| τ | 규칙 | C(τ) | D_τ 재사용 step | 재사용 칸 | 절감 | MSE 중앙값(선택) | MSE 중앙값(test) | Threshold 칸 |")
        w("|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            w(f"| {r['tau']} | {r['rule']} | {r['candidates'] or '–'} | {r['reuse_steps'] or '없음(dense)'} | {r['reused_cells']} | "
              f"{fmt(r['saving_cells'], '{:.0%}')} | {fmt(r.get(selk, ''))} | {fmt(r.get('test_mse_median', ''))} | "
              f"{TH_CELLS.get(pair, {}).get(r['tau'], '') if r['rule'] == 'A' else ''} |")
        mc = fits[pair].get("main_condition")
        if mc:
            w(f"\nPareto(규칙 A, 비용 = 명목 절감, 정확도 = 선택 MSE 중앙값)에서 절감 40%에 가장 가까운 점이 주 조건이다: "
              f"재사용 step {mc['steps']}, 절감 {mc['saving_cells']:.0%}, 맵 `{mc['map']}` (같은 맵이 나오는 τ/n: {', '.join(mc['labels'])}).")
        w("")
    if success:
        w("## 폐루프 성공률\n")
        w("- 조건: LIBERO 130 에피소드(init 0–9), RoboCasa Kitchen 24 240 에피소드를 같은 프로세스·같은 GPU에서 dense와 짝지어 돌렸다.")
        w("- 판정: McNemar exact 양측 검정. 실행은 eager이고, 지연시간은 재지 않았다.\n")
        w("| 조합 | 맵 | 재사용 step | 성공 | dense | 얻음/잃음 | p | 비고 |")
        w("|---|---|---|---|---|---|---|---|")
        for r in success:
            w(f"| {NAME[r['pair']]} | {r['label']} `{r['map']}` | {r['reuse_steps'] or '–'} | "
              f"{(r['success'] + '/' + r['episodes']) if r['success'] else '–'} | {r['dense_success'] or '–'} | "
              f"{('+' + r['gained'] + '/−' + r['lost']) if r['gained'] else '–'} | {fmt(r['mcnemar_exact_p'], '{:.3f}')} | "
              f"{'' if r['status'] == 'run' else r['status']} |")
        w("")
        if any(r["pair"] == "xiaomi-robocasa" for r in success):
            w("- Xiaomi-RoboCasa(사용자 요청 12-06 23:00): 맵만 새로 돌렸다(`run_tau_xr.sh`). dense는 기존 exp5 eval(`../xiaomi-robocasa`, 182/240)의 "
              "같은 에피소드를 쓰고, 맵은 그 dense를 돌린 GPU에서 돌렸다(GPU0 125, GPU1 115). 같은 프로세스 짝이 아니므로 실행 간 잡음이 섞인다"
              "(exp5 같은 GPU 재실행에서 성공 일치 11/12).\n")
    if lad_rows:
        w("## τ 사다리: τ를 0.500까지 낮춘 맵 (계획 밖 추가)\n")
        w("- 계획의 τ 범위(0.900–0.995)에서는 GR00T 맵이 {1}, {1,3} 둘뿐이고, π0.5는 절감 40–60%만 폐루프를 돌렸다.")
        w("- 같은 규칙 A(칸 평균, 마지막 계산 step 기준, 재확인 포함)로 τ를 0.500까지 낮춰, 재사용 step 집합이 바뀌는 지점마다 맵을 하나씩 만들었다(`fit_tau_ext.py`).")
        w("- 맵 이름의 τ는 그 집합이 나오는 가장 높은 τ다. 주 조건(계획 τ 범위의 Pareto)은 바꾸지 않았다.")
        w("- 폐루프는 사다리마다 한 실행에서 새 dense와 짝지었다(`run_tau_ladder.sh`, `run_tau_ladder_pi.sh`, RoboCasa는 `run_next_1207.sh`).")
        w("  - π0.5는 절감 20·30·70·80·90%에서 그 절감이 처음 나오는 가장 높은 τ의 맵을 돌렸다. 40–60%는 위의 폐루프 결과를 쓴다.")
        w("  - RoboCasa는 처음에 {1,3}만 돌렸다. 나머지 {1}, {1,2}, {1,2,3}은 기존 exp5 n=1–3 맵과 같다. 12-07에 네 맵 모두를 한 실행에서 새 dense와 다시 돌렸다(240 에피소드).")
        w("- 결과 (eager, GPU 공유, LIBERO 130·RoboCasa 240 에피소드, 에피소드마다 같은 GPU에서 dense와 짝):")
        w("  - π0.5: τ0.99–0.83(절감 20–80%)은 모두 dense 125/130과 차이가 없다(최저 τ0.83 122/130, p 0.453). "
          "같은 절감의 기존 연속 맵(`../sweep_curve.csv`, 스윕 실행, GPU0, 그 실행 dense 125/130)은 n=7 121/130, n=8 114/130(p 0.003)이다. "
          "90%(τ0.535)는 연속 n=9와 같은 맵이고 95/130으로 떨어진다(스윕 n=9 94/130).")
        w("  - GR00T-LIBERO: τ0.96–0.77(절감 25–75%) 4개 맵 모두 dense 123/130과 차이가 없다.")
        w("  - GR00T-RoboCasa: τ0.96–0.72(절감 25–75%) 4개 맵 모두 dense 149/240과 차이가 없다(147–158/240, p ≥ 0.175). "
          "얻음/잃음이 맵마다 35–68 에피소드로 커서 실행 간 잡음이 크다. 같은 {1,3}이 1차 실행에서는 152/240(dense 156)이었다.\n")
        for pair in dict.fromkeys(r["pair"] for r in lad_rows):
            w(f"### {NAME[pair]}\n")
            w("| 맵 | τ 범위 | 재사용 step | 절감 | 연속? | MSE 중앙값(선택) | 폐루프 | 성공 | dense | 얻음/잃음 | p |")
            w("|---|---|---|---|---|---|---|---|---|---|---|")
            for r in [x for x in lad_rows if x["pair"] == pair]:
                w(f"| `{r['map']}` | {r['tau_min']:.3f}–{r['tau_max']:.3f} | {r['reuse_steps']} | {r['saving_cells']:.0%} | "
                  f"{'예' if r['contiguous'] else '아니오'} | {fmt(r['sel_mse_median'])} | "
                  f"{r['closed_loop']} | {(r['success'] + '/' + r['episodes']) if r['success'] else '–'} | {r['dense_success'] or '–'} | "
                  f"{('+' + r['gained'] + '/−' + r['lost']) if r['gained'] else '–'} | {fmt(r['mcnemar_exact_p'], '{:.3f}')} |")
            w("")
    cc = rows(HERE / "results" / "ditpa_comparison_check.csv")
    if cc:
        w("## Threshold 비교 그림의 DiTPA 칸 점검 (사용자 요청 12-11)\n")
        w("- 대상은 `Threshold_based/summary/ditpa_comparison`의 그림과 `points.csv`, Thor 측정 `Threshold_based/ditpa_eval`이다(커밋 09587cd, 12-06).")
        w("- 표 전체는 [`ditpa_comparison_check.csv`](ditpa_comparison_check.csv)에 있고, `comparison_check.py`로 만들었다.\n")
        w("| 조합 | DiTPA-τ 주 조건 (재사용 step) | Hinton 성공 | 같은 실행 dense (얻음/잃음, p) | 그림 성공률 | Thor DiTPA 조건 | 정규화 latency: 그림 / 같은 측정 dense 기준 |")
        w("|---|---|---|---|---|---|---|")
        for r in cc:
            w(f"| {NAME[r['pair']]} | `{r['tau_main_map']}` ({r['reuse_steps'].replace(' ', ', ')}) | "
              f"{r['hinton_success']}/{r['hinton_episodes']} ({r['hinton_success_pct']}%) | "
              f"{r['paired_dense_success']} (+{r['gained']}/−{r['lost']}, p {r['mcnemar_exact_p']}) | {r['figure_ditpa_success_pct']}% | "
              f"{r['thor_ditpa_condition']} | {float(r['figure_norm_latency']):.3f} / {float(r['same_run_norm_latency']):.3f} |")
        w("")
        w("1. 그림의 DiTPA 성공률은 네 칸 모두 Hinton 값과 같다(반올림). Xiaomi는 177/240 = 73.75%이고, 그림의 73.7은 버림 값이다.")
        w("2. Xiaomi latency는 step 수를 5 → 4로 줄인 조건에서 쟀다. 성공률은 5 step을 돌리며 step 4가 step 3의 출력을 재사용한 조건이다"
          "(`maps/xiaomi-robocasa/ditpa_dtau0900_A.json`, 72칸). 재사용 step도 Euler 업데이트·adaLN·gate는 계산하므로 step 축소보다 "
          "조금 느릴 것이다(추정). 같은 맵으로 Thor에서 다시 재야 짝이 맞는다.")
        w("3. 그림은 DiTPA P50을 다른 측정(`success_latency_tradeoff.csv`의 Naive P50)으로 나눴다. 같은 Thor 측정의 dense로 나눈 값은 표의 오른쪽 값이다.")
        w("4. 그림의 Naive·Ours 성공률은 RTX 5090·H100 실행이고, DiTPA는 Hinton(RTX PRO 6000·5000) 실행이다. "
          "DiTPA를 짝지은 dense가 그림의 Naive와 다르다. RoboCasa는 dense만 다시 돌려도 Hinton에서 149–159/240이었다.")
        w("5. π0.5와 GR00T의 latency는 연속 step(1…n)을 재사용해 쟀고, 성공률 맵은 π0.5 {1,2,4,6}, GR00T {1,3}처럼 비연속이다. "
          "재사용 step 수와 칸 수가 같으므로, 어느 step을 재사용하는지가 latency를 바꾸지 않는다면 짝이 맞는다(가정).\n")
    w("## 원문·계획과 다른 점\n")
    w("1. Pareto 비용으로 지연시간 대신 명목 절감(재사용 칸 ÷ 전체 칸)을 썼다. π0.5는 tau_sweep.csv에 MAC 기준 절감도 함께 적었다.")
    w("2. 원문의 \"20 iteration마다 full denoising\"은 생략했다.")
    w("3. π0.5 보정 에피소드(LIBERO 26)는 관측을 저장하지 않았다.")
    w("   - 그래서 Pareto 정확도와 선택 MSE는 exp2 저장 관측의 train 140 call로 계산했다.")
    w("   - test MSE는 exp2 test 140 call로 계산했다.")
    w("4. GR00T 오프라인 MSE는 보정 call(LIBERO 26, Kitchen 48 에피소드)에서 쟀다. 따로 떼어 둔 test call은 없다.")
    w("5. 오프라인 MSE는 그 맵의 step들을 실제로 재사용한 상태에서 쟀다.")
    w("   - 재사용 step에서는 셀을 따로 계산해 코사인을 재고, 그 결과는 버린다.")
    w("   - 첫 배치(첫 call)에서 기존 재사용 경로와 bit 단위로 같은지 확인했다.")
    w("6. 칸 P10 프로파일 출처")
    w("   - π0.5와 GR00T-LIBERO: Threshold 5090 프로파일(같은 보정 에피소드)을 썼다.")
    w("   - GR00T-RoboCasa: Hinton에서 다시 잰 값을 썼다.")
    w("   - Xiaomi-RoboCasa: 기존 DiTPA 보정(Hinton, Kitchen 48 에피소드)의 인접 step 코사인만 있다. 후보 판정은 앞 step이 후보가 아니면 "
      "항상 k−1과 비교하므로, 첫 후보까지는 인접 값만으로 정확하다. τ 0.900–0.995에서는 step 4만 후보가 되어(점수 0.849/0.862/0.896/0.907) "
      "비인접 쌍이 필요 없었다(`fit_tau_xiaomi.py`). MSE는 한 step 맵이라 보정의 단독 생략 MSE와 같다.")
    w("   - 단독 생략 MSE와 폐루프는 Hinton에서 쟀다.")
    w("7. 마지막 step을 강제로 계산하지는 않는다. 계획서와 같다.")
    w("8. τ 사다리(위 절)는 계획 밖 추가다. τ를 0.500까지 낮췄고, 주 조건은 계획 범위에서 정한 그대로 두었다.")
    w("9. GR00T-LIBERO {1,3}은 두 번 돌렸다. 1차는 126/130(dense 123, p 0.45), 사다리 실행은 124/130(dense 123, p 1.0)이다.")
    w("10. GR00T-RoboCasa {1,3} 폐루프는 계획의 \"시간이 남으면\" 항목으로 돌렸다. 사다리 실행(12-07)에서 한 번 더 돌렸다: 155/240(dense 149, p 0.42).")
    w("11. Xiaomi-RoboCasa는 계획 밖 추가다(사용자 요청, Threshold 비교 그림의 DiTPA 칸). τ 주 조건은 step 4 하나(절감 20%)다. "
      "기존 DiTPA S2 맵 {3}, {2,3}과 다르다. dense는 새로 돌리지 않고 exp5 eval의 dense를 같은 GPU로 짝지었다.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
