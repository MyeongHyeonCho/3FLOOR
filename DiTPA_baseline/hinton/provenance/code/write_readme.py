"""Write DiTPA_baseline/hinton/README.md (Korean, for the 3FLOOR teammates) from exp5 results.

  python3 write_readme.py [--repo ~/git/3FLOOR]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = [("pi-libero", "π0.5", "LIBERO"), ("gr00t-libero", "GR00T N1.6", "LIBERO"),
         ("gr00t-robocasa", "GR00T N1.6", "RoboCasa Kitchen 24"), ("xiaomi-robocasa", "Xiaomi-Robotics-1", "RoboCasa Kitchen 24")]
STEPS = {"pi-libero": (10, 18), "gr00t-libero": (4, 32), "gr00t-robocasa": (4, 32), "xiaomi-robocasa": (5, 36)}
WORK = {"pi-libero": HERE / "work/pi05"}


def rd(p):
    return json.loads(p.read_text()) if p.exists() else None


def csvrows(p):
    return list(csv.DictReader(p.open())) if p.exists() else None


def gpu_short(s):
    return (s.replace("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "RTX PRO 6000")
             .replace("NVIDIA RTX PRO 5000 Blackwell", "RTX PRO 5000"))


def _conf_steps(x):
    """(serial (steps, success), parallel-eval (steps, success)) for one conformance row, or None."""
    import glob
    w = WORK.get(x["pair"], HERE / "work" / x["pair"])
    ep = x["episode"]
    if ep[0] == "kitchen24":
        pat = f"*{ep[1]}_s{int(ep[2]):03d}.json"
    else:
        pat = f"*{ep[0]}_t{int(ep[1]):02d}_i{int(ep[2]):02d}.json"
    out = []
    for d in (w / x["serial_dir"] / "out" / x["condition"], w / "eval" / "out" / x["condition"]):
        f = sorted(glob.glob(str(d / pat)))
        if len(f) != 1:
            return None
        r = json.loads(Path(f[0]).read_text())
        n = r.get("steps", r.get("env_steps"))
        cap = (r.get("job") or {}).get("cap")
        out.append((n, bool(r.get("success")), cap is not None and n == cap))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path.home() / "git/3FLOOR")
    a = ap.parse_args()
    L = []
    w = L.append
    w("# Hinton · DiTPA S2 기준선 (스텝 단위 전체 재사용)\n")
    w("계획서 \"10단계(수정본)\"의 DiTPA S2 기준선이다. 선택한 denoising 스텝에서 모든 층의 attention·FFN 출력을 "
      "직전에 계산한 스텝의 출력으로 대체하고, Euler 업데이트는 그대로 수행한다. 네 조합(π0.5-LIBERO, GR00T N1.6-LIBERO, "
      "GR00T N1.6-RoboCasa24, Xiaomi-RoboCasa24)에서 보정 에피소드로 스케줄을 정하고(A), 실행 경로를 검증한 뒤(B), "
      "폐루프 성공률을 dense와 짝지어 비교했다(C). π0.5는 오프라인 오차도 비교했다(D). **지연시간은 측정하지 않았다**: "
      "다른 사용자의 작업과 GPU를 공유하는 eager 실행이고, 지연시간은 별도 환경에서 잰다.\n")
    pending = [f"{model} · {bench}" for pair, model, bench in PAIRS
               if not (HERE / "results" / pair / "summary.csv").exists()]
    if pending:
        w(f"> 중간 기록: {', '.join(pending)}의 평가가 아직 진행 중이다. 끝나면 같은 형식으로 채운다.\n")
    # ---- A
    w("## A. 스케줄 (THOR_SCHEDULE_READY)\n")
    w("| 조합 | 기본 스텝 | 맵 | 재사용 스텝 | 후보 스텝 | τ | 재사용 칸 | 명목 절감 |")
    w("| --- | ---: | --- | --- | --- | ---: | ---: | ---: |")
    for pair, model, bench in PAIRS:
        fit = rd(HERE / "maps" / pair / f"ditpa_fit_{pair}.json")
        n, layers = STEPS[pair]
        if not fit:
            w(f"| {model} · {bench} | {n} | 진행 중 | | | | | |")
            continue
        for cond, m in sorted(fit["maps"].items(), key=lambda kv: kv[1]["reused_cells"]):
            sv = f"{100 * m['saved_fraction_nominal']:.1f}%" if "saved_fraction_nominal" in m else "–"
            w(f"| {model} · {bench} | {n} | [{cond}]({pair}/maps/{cond}.json) | {', '.join(map(str, m['chosen_steps']))} | "
              f"{', '.join(map(str, m['candidates']))}{' (포화)' if m.get('saturated') else ''} | {m['tau']:.5f} | "
              f"{m['reused_cells']}/{n * layers * 2} | {sv} |")
    w("")
    for pair, model, bench in PAIRS:  # steps the cosine gate excluded although their single-skip MSE was small
        fit = rd(HERE / "maps" / pair / f"ditpa_fit_{pair}.json")
        if not fit:
            continue
        mse = {r["step"]: r["mse_skip_median"] for r in fit["step_table"]}
        cos = {r["step"]: r["cos_mean"] for r in fit["step_table"]}
        for cond, m in fit["maps"].items():
            worst = max(mse[k] for k in m["chosen_steps"])
            out = [k for k in mse if k not in m["candidates"] and mse[k] < worst]
            if out:
                w(f"- {model} · {bench} {cond}: 스텝 {', '.join(map(str, out))}의 단독 생략 MSE 중앙값"
                  f"({', '.join(f'{mse[k]:.2e}' for k in out)})은 선택 스텝의 최댓값({worst:.2e})보다 작았지만 코사인 점수"
                  f"({', '.join(f'{cos[k]:.4f}' for k in out)})가 τ보다 낮아 후보에서 빠졌다(DiTPA 규칙 그대로).")
    w("- 명목 절감은 π0.5만 exp2 비용 모델(x2core, Gemma expert 블록 외 연산 포함)로 계산했다. GR00T·Xiaomi는 재사용 칸 비율(예: 128/256)이 "
      "DiT attention·FFN 분기 중 생략 비율이다(norm·블록 외 연산 미포함).")
    w("- 보정 에피소드는 Threshold 실험과 같다. LIBERO는 Spatial 태스크 0–9와 LIBERO-10 태스크 0·8·9의 init 20·21(26회), "
      "Kitchen 24는 각 태스크 시드 100·101(48회)이다. 모두 이 서버에서 dense로 다시 돌렸다.")
    w("- 스텝 점수 s_k(k=1…n−1)는 스텝 k−1과 k의 attention·FFN 출력(잔차 합산 전 전체 텐서, FP32)의 코사인을 모든 층·분기에 대해 "
      "산술평균하고, 호출 평균을 에피소드별 동일 가중으로 평균한 값이다. 칸·호출 최솟값은 fit JSON의 `cos_min_cell_call`에 있다.")
    w("- τ는 s_k ≥ τ인 스텝이 ⌈1.5n⌉개 이상 남는 가장 큰 값, 즉 ⌈1.5n⌉번째로 큰 s_k다. 스텝 0은 후보에서 제외했다.")
    w("- **포화**: ⌈1.5n⌉이 후보 가능한 스텝 수(기본 스텝 − 1)보다 크면(π0.5 n≥7, GR00T n=3, Xiaomi n≥3) 모든 스텝이 후보가 되고 "
      "τ는 가장 낮은 점수가 된다. 이때 코사인 조건은 아무것도 거르지 않고 단독 생략 MSE 순위만으로 고른다(E 스윕용 확장, 원 규칙에는 "
      "이 경우가 정의돼 있지 않음). 스텝 0은 재사용할 이전 출력이 없어 n의 최댓값은 기본 스텝 − 1이다.")
    w("- 후보마다 그 스텝 하나만 건너뛰고(36·64·72칸 전부 직전 계산 스텝 재사용) dense 대비 액션 MSE를 보정 호출 전체에서 구해 "
      "중앙값이 작은 n개를 골랐다. π0.5는 n=4(D_40, 주 조건)·n=2(D_20), GR00T(4스텝)는 n=2(D_50)·n=1(D_25), "
      "Xiaomi(5스텝)는 n=2(D_40)·n=1(D_20)이다. 나머지 n(π0.5 1·3·5–9, GR00T 3, Xiaomi 3·4)은 E의 스윕에 쓴 맵이다. "
      "맵 이름의 숫자는 round(100·n/기본 스텝)이다.")
    w("- 맵 JSON은 Threshold 맵과 같은 키(pair, steps, layers, plan, always_compute_steps, max_consecutive_reuse, rule, "
      "profile_episodes, cells)를 쓰고 `condition`, `ditpa`(스텝별 점수·MSE 표)를 더했다. `cells[].compared_step`은 k−1, "
      "`source_step`은 직전 계산 스텝이다. 연속 재사용 제한은 없다(DiTPA 그대로).\n")
    # ---- C
    w("## C. 폐루프 성공률\n")
    w("| 조합 | 조건 | 재사용 칸 | 스위트별 성공 | 전체 성공 | 얻음/잃음 | McNemar p | 초기 상태/관측 불일치 | GPU |")
    w("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |")
    for pair, model, bench in PAIRS:
        s = csvrows(HERE / "results" / pair / "summary.csv")
        if not s:
            w(f"| {model} · {bench} | 진행 중 | | | | | | | |")
            continue
        for r in s:
            suites = " · ".join(f"{k.replace('_success', '')} {v}" for k, v in r.items() if k.endswith("_success") and k != "success")
            p = f"{float(r['mcnemar_exact_p']):.3f}" if r["mcnemar_exact_p"] else "–"
            gl = "–" if r["condition"] == "dense" else f"+{r['gained']}/−{r['lost']}"
            mis = ("–" if r["condition"] == "dense"
                   else f"{r['initial_state_hash_mismatches']}/{r['initial_observation_hash_mismatches']}")
            w(f"| {model} · {bench} | {r['condition']} | {r['reuse_cells']} | {suites} | {r['success']}/{r['episodes']} "
              f"({float(r['success_pct']):.1f}%) | {gl} | {p} | {mis} | {gpu_short(r['gpu'])} |")
    w("")
    w("- 평가 에피소드도 Threshold 실험과 같다. LIBERO는 13태스크 × init 0–9(Spatial 100 + LIBERO-10 30), Kitchen 24는 "
      "24태스크 × 시드 0–9(240). 에피소드 시드·호출별 노이즈·호출당 실행 액션 수·스텝 상한도 Threshold 러너와 같다.")
    w("- 한 에피소드의 모든 조건(dense, 맵들)은 같은 프로세스·같은 GPU에서 연달아 실행했다. 두 GPU(RTX PRO 6000, RTX PRO 5000)는 "
      "같은 입력에서도 출력이 비트 단위로 다르므로 짝은 항상 같은 GPU 안에서만 만든다. 표의 GPU 열은 에피소드 수 분포다.")
    w("- 초기 상태/관측 불일치는 dense와 짝지은 에피소드 중 리셋 직후 해시가 다른 수다. 상태는 물리 상태(LIBERO는 proprio 포함 "
      "비이미지 관측 또는 시뮬레이터 상태, Kitchen은 MuJoCo `sim.get_state()`), 관측은 렌더링 이미지를 포함한 해시다. 짝의 유효성은 상태 해시로 판단하고 "
      "(모든 짝에서 0이어야 함), 관측 해시 차이는 따로 센다. 팀원 H100 감사에서도 Kitchen은 물리 상태 해시가 같은데 초기 RGB 해시가 "
      "다른 태스크가 있었고, scene XML까지 같아도 RGB 채널 일부가 8비트 값 1만큼 달랐다(`H100_transfer/groot16-robocasa/results/"
      "audit.json`, `H100_transfer/xiaomi/reset_audit`). 여기서는 해시만 기록해 픽셀 차이 크기는 재지 않았다.")
    w("- McNemar는 불일치 쌍(얻음·잃음)에 대한 양측 exact 이항검정이고 다중 비교 보정은 하지 않았다. "
      "[짝 비교](paired_success.csv) · 조합별 `paired_episodes.csv`(에피소드별), `by_task.csv`.\n")
    # ---- B
    w("## B. 실행 경로\n")
    w("| 모델 | 재사용 위치 | 재사용 스텝에서도 계산하는 것 |")
    w("| --- | --- | --- |")
    w("| π0.5 (Gemma expert 18층) | self-attention 분기(q/k/v·RoPE·attention·o_proj)와 MLP 분기의 출력, gated residual 이전 | "
      "adaRMS(현재 스텝 time 조건의 scale·shift·gate), gated residual `h + gate_k·out_src`, 최종 norm, action in/out proj, time MLP |")
    w("| GR00T N1.6 (DiT 32층) | `attn1`, `ff` 모듈 출력, residual 합산 이전 | 현재 timestep의 AdaLayerNorm(norm1), LayerNorm(norm3), residual 합, "
      "action encoder/decoder |")
    w("| Xiaomi-Robotics-1 (DiT 36층) | `attn`, `mlp` 모듈 출력, gate 곱 이전 | 현재 t 임베딩의 adaLN(shift·scale·gate), RMSNorm, "
      "`h + gate_k·out_src` |")
    w("")
    for g in (0, 1):
        cb = rd(HERE / "results/pi-libero" / f"check_b_g{g}.json")
        if cb:
            w(f"- π0.5 비트 단위 검증({gpu_short(cb['gpu'])}, 같은 GPU에서 보정된 에피소드 {len(cb['episodes'])}개 × 첫 3호출 = "
              f"{len(cb['calls'])}호출): {'전부 일치' if cb['all_bit_exact'] else '불일치 있음'}. 비교 항목은 (a) 롤아웃 경로 dense = A의 dense, "
              f"(b) JSON 맵을 스텝 k로 제한해 롤아웃 경로로 실행 = A-3의 스텝 k 단독 생략 출력, (c) 전체 JSON 맵의 롤아웃 경로 = 오프라인 "
              f"드라이버, 호출당 재사용 칸 수 = 맵 칸 수. [{'check_b_g%d.json' % g}](pi-libero/check_b_g{g}.json)")
    cx = rd(HERE / "results/pi-libero/check_b_crossgpu_g0.json")
    if cx:
        w("- 처음 실행에서는 GPU1에서 보정한 호출을 GPU0에서 재생해 (a)(b)가 불일치했고, 같은 GPU 호출은 모두 일치했다. "
          "이것이 GPU 간 짝을 만들지 않는 근거다. [기록](pi-libero/check_b_crossgpu_g0.json)")
    cb = rd(HERE / "results/pi-libero/check_b_g0.json")
    if cb:
        o = cb["ops"]
        w(f"- π0.5 {o['map']}에서 건너뛴 스텝 {o['chosen_steps']}에 실행되는 leaf 모듈: "
          + ", ".join(f"`{m.replace('paligemma_with_expert.gemma_expert.model.', '')}`" for m in o["modules_in_skipped_steps"])
          + ". 실행되지 않는 모듈: " + ", ".join(f"`{m.replace('paligemma_with_expert.gemma_expert.model.', '')}`"
                                          for m in o["not_run_in_skipped_steps"]) + ". (attention 행렬곱은 self_attn 내부 연산이라 함께 빠진다.)")
    w("- GR00T·Xiaomi는 보정 호출마다 같은 관측을 dense로 다시 실행해 비트 단위로 같음을 확인했고(`repeat_equal`), 스텝 생략 "
      "실행에서는 호출마다 재사용된 분기 수가 2×층수인지 검사했다. 평가에서는 Threshold 러너와 같이 GR00T는 호출당 재사용 수 = 맵 칸 수를, Xiaomi는 denoising 스텝 수를 검사한다.\n")
    # ---- D
    d = rd(HERE / "results/pi-libero/offline_d.json")
    w("## D. 오프라인 오차 (π0.5)\n")
    if d:
        w(f"exp2 test 관측 {d['calls']}개(Spatial 70 + LIBERO-10 70, 보정과 별개). 같은 prefix·노이즈의 10-step dense 대비 "
          f"액션 MSE(정규화 공간 50×7). {gpu_short(d['gpu'])}, eager.\n")
        w("| 조건 | 명목 절감 | 중앙값 | 평균 | p90 |")
        w("| --- | ---: | ---: | ---: | ---: |")
        for k, v in d["conditions"].items():
            w(f"| {k} | {100 * v['saved_nominal']:.1f}% | {v['median']:.3g} | {v['mean']:.3g} | {v['p90']:.3g} |")
        for k in d:
            if k.endswith("_win_rate"):
                w(f"\n{k.replace('_win_rate', '')} 승률(호출별 MSE가 더 작은 비율, 동률 0.5): "
                  + ", ".join(f"vs {o} {100 * x:.1f}%" for o, x in d[k].items()))
        w("")
    else:
        w("진행 중\n")
    # ---- E: sweep over every n
    sw = [(pair, model, bench, csvrows(HERE / "results" / pair / "sweep" / "curve.csv")) for pair, model, bench in PAIRS]
    if any(c for *_, c in sw) or (HERE / "work/pi05/sweep/units").exists():
        w("## E. 재사용 스텝 수 전체 스윕\n")
        w("각 조합에서 n = 1 … 기본 스텝 − 1을 모두 A와 같은 규칙으로 만들어 돌렸다. C에서 이미 돌린 두 맵 외의 맵은 같은 평가 "
          "에피소드(LIBERO 130, Kitchen 24 240)마다 dense를 새로 한 번 더 돌리고 같은 프로세스·같은 GPU에서 이어서 실행했다. "
          "각 조건은 자기 실행의 dense와 짝지었다(실행 열: C 또는 스윕). eager, 다른 사용자와 GPU 공유, 지연시간은 재지 않았다.\n")
        w("| 조합 | n | 조건 | 건너뛰는 스텝 | 재사용 칸 | 명목 절감 | 성공 | 짝 dense | 얻음/잃음 | McNemar p | 실행 |")
        w("| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for pair, model, bench, cv in sw:
            if not cv:
                w(f"| {model} · {bench} | | 진행 중 | | | | | | | | |")
                continue
            for r in cv:
                ep = int(r["episodes"])
                succ = f"{r['success']}/{ep} ({100 * int(r['success']) / ep:.1f}%)"
                if r["condition"] == "dense":
                    w(f"| {model} · {bench} | 0 | dense | – | 0 | – | {succ} | – | – | – | {r['source']} |")
                    continue
                sv = f"{100 * float(r['saved_nominal']):.1f}%" if r["saved_nominal"] else "–"
                w(f"| {model} · {bench} | {r['n']}{' (포화)' if r['saturated'] == '1' else ''} | {r['condition']} | "
                  f"{r['chosen_steps'].replace(' ', ', ')} | {r['reused_cells']} | {sv} | {succ} | {r['paired_dense_success']} | "
                  f"+{r['gained']}/−{r['lost']} | {float(r['mcnemar_exact_p']):.3f} | {r['source']} |")
        w("")
        for pair, model, bench, cv in sw:
            dr = rd(HERE / "results" / pair / "sweep" / "dense_rerun.json")
            if not dr:
                continue
            g = dr["same_gpu"]
            st = [r for r in (cv or []) if r["source"] == "sweep" and r["condition"] != "dense"]
            mis = sum(int(r["initial_state_hash_mismatches"]) for r in st)
            w(f"- {model} · {bench} dense 재실행(C 실행의 dense 대 스윕 실행의 dense, 같은 에피소드가 같은 GPU에서 돈 {g['episodes']}개): "
              f"성공 {g['success_C']} → {g['success_sweep']}, 얻음/잃음 +{g['gained']}/−{g['lost']} (p={g['mcnemar_exact_p']:.3f}), "
              f"성공 여부 같음 {g['success_equal']}/{g['episodes']}, 전체 액션 해시 같음 {g['action_trace_equal']}/{g['episodes']}, "
              f"초기 상태 해시 같음 {g['initial_state_equal']}/{g['episodes']}. 스윕 짝(조건 대 스윕 dense)의 초기 상태 불일치 합계 {mis}. "
              f"스윕 실행 GPU 분포: {next((gpu_short(r['gpu']) for r in (cv or []) if r['condition'] == 'dense' and r['source'] == 'sweep'), '–')}.")
        w("- dense 재실행의 얻음/잃음은 재사용이 전혀 없을 때의 실행 간 잡음이다. 재사용 조건의 얻음/잃음이 이 범위 안이면 "
          "재사용 효과와 잡음을 구분할 수 없다(추정).")
        if (HERE / "work/xiaomi-robocasa/sweep/partial_dense_before_resume_1207").exists():
            w("- Xiaomi 스윕은 12-06 19:47에 113/240 에피소드에서 멈췄다가(사용자 요청, GPU를 DiTPA-τ에 넘김) 12-07 12:56에 이어서 "
              "남은 127개를 돌렸다(`run_next_1207.sh`). 멈출 때 dense만 끝나 있던 5개 에피소드는 그 dense를 쓰지 않고 처음부터 다시 "
              "돌렸다. 그래서 에피소드마다 dense와 n=3·4가 같은 프로세스·같은 GPU에서 돌았다는 조건은 그대로다. "
              "두 날의 GPU 공유 상태는 달랐다.")
        cb = rd(HERE / "results/pi-libero/sweep/check_b_g0.json")
        if cb:
            w(f"- π0.5 실행 경로 검증(B, {gpu_short(cb['gpu'])}, 모든 맵 {len(cb['maps'])}개 × {len(cb['calls'])}호출): "
              f"{'전부 비트 단위 일치' if cb['all_bit_exact'] else '불일치 있음'}. [check_b_g0.json](pi-libero/sweep/check_b_g0.json)")
        d2 = rd(HERE / "results/pi-libero/sweep/offline_d.json")
        if d2:
            d1 = rd(HERE / "results/pi-libero/offline_d.json") or {"conditions": {}}
            same = [k for k in d1["conditions"] if k in d2["conditions"]
                    and d1["conditions"][k]["median"] == d2["conditions"][k]["median"]
                    and d1["conditions"][k]["mean"] == d2["conditions"][k]["mean"]]
            w(f"\nπ0.5 오프라인 오차(D와 같은 test 관측 {d2['calls']}개, {gpu_short(d2['gpu'])}, eager). "
              f"D에 있던 조건({', '.join(same)})은 D와 같은 값이 나왔다.\n" if same else
              f"\nπ0.5 오프라인 오차(D와 같은 test 관측 {d2['calls']}개, {gpu_short(d2['gpu'])}, eager).\n")
            w("| 조건 | 명목 절감 | 중앙값 | 평균 | p90 |")
            w("| --- | ---: | ---: | ---: | ---: |")
            for k, v in sorted(d2["conditions"].items(), key=lambda kv: kv[1]["saved_nominal"]):
                w(f"| {k} | {100 * v['saved_nominal']:.1f}% | {v['median']:.3g} | {v['mean']:.3g} | {v['p90']:.3g} |")
        w("")
    # ---- conformance
    w("## 직렬·병렬 일치 검사\n")
    all_same = []
    for pair, model, bench in PAIRS:
        c = rd(HERE / "results" / pair / "conformance.json")
        if c is None:
            continue
        same = [x for x in c if x["same_gpu"]]
        all_same += [(model, bench, dict(x, pair=pair)) for x in same]
        ok = sum(x["initial_observation_equal"] and x["success_equal"] and x["action_trace_equal"] for x in same)
        w(f"- {model} · {bench}: 직렬 실행(GPU별 단일 워커) {len(c)}건 중 병렬 평가와 같은 GPU에서 돈 {len(same)}건에서 "
          f"초기 관측 해시·성공 여부·전체 액션 해시가 모두 같은 건수 {ok}/{len(same)}. GPU별(모두 같음/건수): "
          + ", ".join(f"{gpu_short(gg)} {sum(1 for x in same if x['serial_gpu'] == gg and x['initial_observation_equal'] and x['success_equal'] and x['action_trace_equal'])}"
                      f"/{sum(1 for x in same if x['serial_gpu'] == gg)}"
                      for gg in sorted({x['serial_gpu'] for x in same})) + ".")
        for x in same:
            if not (x["initial_observation_equal"] and x["success_equal"] and x["action_trace_equal"]):
                diff = [k.replace("_equal", "") for k in ("initial_observation_equal", "success_equal", "action_trace_equal")
                        if not x[k]]
                w(f"  - 불일치: {x['condition']} {'/'.join(map(str, x['episode']))} ({gpu_short(x['serial_gpu'])}, {x['serial_dir']}): "
                  f"{', '.join(diff)} 다름.")
        probe = rd(HERE / "results" / pair / "conformance_probe.json")
        if probe:
            w(f"  - 재현 실험: {probe['summary']}")
    w("- 직렬 세트 중 평가에서 다른 GPU로 배정된 에피소드는 GPU 간 비교라 위 집계에서 뺐다(`conformance.json`의 `same_gpu`=false).")
    if all_same:
        n_succ = sum(x["success_equal"] for _, _, x in all_same)
        n_obs = sum(x["initial_observation_equal"] for _, _, x in all_same)
        bad = [(m, b, x) for m, b, x in all_same if not x["action_trace_equal"]]
        dense_bad = sorted({f"{m} · {b}" for m, b, x in bad if x["condition"] == "dense"})
        w(f"- 같은 GPU 쌍 전체 {len(all_same)}건 중 성공 여부가 같은 건수 {n_succ}, 초기 관측 해시가 같은 건수 {n_obs}, "
          f"전체 액션 해시가 다른 건수 {len(bad)}."
          + (f" 액션 해시 불일치는 재사용이 없는 dense 조건에서도 나왔다({', '.join(dense_bad)}). 따라서 재사용 경로 자체의 문제로 보지 않는다."
             if dense_bad else ""))
        ep_steps = {}
        for m, b, x in bad:
            st = _conf_steps(x)
            if st:
                ep_steps[id(x)] = st
        n_step_diff = sum(1 for st in ep_steps.values() if st[0][0] != st[1][0])
        if ep_steps:
            w(f"- 액션 해시가 다른 {len(bad)}건 중 에피소드 스텝 수까지 다른 건수 {n_step_diff}/{len(ep_steps)}. 앞선 액션이 갈리면 "
              "이후 궤적이 달라져 끝나는 시점도 바뀐다.")
        for m, b, x in all_same:
            if not x["success_equal"]:
                st = ep_steps.get(id(x)) or _conf_steps(x)
                desc = (f": 직렬 {st[0][0]}스텝{'(상한)' if st[0][2] else ''} {'성공' if st[0][1] else '실패'}, 병렬 평가 {st[1][0]}스텝{'(상한)' if st[1][2] else ''} {'성공' if st[1][1] else '실패'}"
                        if st else "")
                w(f"- 성공 여부가 다른 건: {m} · {b} {x['condition']} {'/'.join(map(str, x['episode']))} "
                  f"({gpu_short(x['serial_gpu'])}){desc}. 같은 조건·같은 GPU에서 다시 돌려도 성공 여부가 바뀔 수 있으므로, "
                  "특히 RoboCasa 조합의 얻음/잃음에는 재사용과 무관한 실행 간 잡음이 섞여 있다(추정). 이 잡음의 크기를 따로 재는 "
                  "dense 반복 실행(dense 대 dense 짝)은 하지 않았다.")
    w("- π0.5 재현 실험에서 같은 GPU·같은 설정의 직렬 실행끼리도 액션 해시가 갈렸고, 한 번은 리셋 직후 물리 상태 해시가 같은데 "
      "렌더링 이미지 해시가 달랐다. 호출별 해시를 남긴 재실행끼리는 앞선 호출의 관측·액션이 모두 같은 상태에서 환경 관측이 먼저 "
      "달라졌다. 따라서 이 불일치는 병렬 실행 때문이 아니라 실행 간 비결정성(렌더링 포함)으로 본다(추정). GR00T·Xiaomi 워커는 "
      "호출별 해시를 남기지 않아 관측과 액션 중 어느 쪽이 먼저 갈렸는지는 확인하지 않았다. 성공률 비교는 같은 에피소드·같은 프로세스에서 "
      "조건을 연달아 돌린 짝이므로 이 차이는 짝 내부 잡음으로 들어간다.")
    w("")
    # ---- deviations
    w("## 계획·Threshold 프로토콜과 다른 점\n")
    w("1. **τ·층 집계**: 스텝 점수는 모든 층·분기의 코사인 산술평균(분기 동일 가중), 호출→에피소드→전체 평균이다. 중앙값·분위수·"
      "모듈별 점수는 쓰지 않았다. τ는 위 정의대로 ⌈1.5n⌉번째 점수다.")
    w("2. **MSE 공간**: π0.5는 정규화 액션(50×7 청크), GR00T는 정책이 반환한 액션 dict 값(물리 명령 단위, 키 순서로 이어붙임), "
      "Xiaomi는 모델 출력 액션이다. 같은 조합 안에서 스텝 순위를 정하는 데만 쓴다. 중앙값은 호출 단위로 모아서 구했다.")
    w("3. **gate 처리**: 재사용하는 것은 gate·residual 이전의 분기 출력이고, gate·shift·scale은 현재 스텝 조건으로 다시 계산한다(B 표). "
      "재사용 원본은 직전 계산 스텝이므로 연속 생략 스텝(예: π0.5 D_40의 1–4)은 모두 스텝 0의 출력을 쓴다.")
    w("4. **하드웨어**: 두 종류의 GPU에 작업을 나눴다. 보정 통계는 두 GPU 결과를 합쳤고, 평가 짝은 같은 GPU 안에서만 만들었다. "
      "GPU는 다른 사용자와 공유했고 eager로 실행했다.")
    w("5. **실행 코드**: π0.5는 exp2 하네스(x2core: Gemma 층 forward 훅, 시드·노이즈는 Threshold 러너와 같은 식)를 썼다. GR00T·Xiaomi는 "
      "팀원 H100 러너(`runner.py`)를 수정 없이 import해 같은 job·시뮬레이터 워커·재사용 컨트롤러·에피소드 루프를 쓰고, 보정 분석과 "
      "에피소드 단위 워커 분배만 감쌌다.")
    w("6. **환경**: Xiaomi 정책은 torch 2.9.0 / transformers 4.57.3 / flash-attn 2.8.3 환경에서 돌렸다(권장 2.8.0 / 4.57.1). "
      "Xiaomi 시뮬레이터 쪽에는 torch 2.8.0(CPU)·torchvision 0.23.0·transformers 4.57.1·tyro overlay를 더했고, Kitchen 에셋은 "
      "GR00T 체크아웃의 legacy 에셋(RoboCasa 0.2.0)을 하드링크했다(Xiaomi XML 보존). GR00T-LIBERO 시뮬레이터는 lerobot LIBERO 환경에서 "
      "5090 재현 패키지의 `sim_env.py`·`simulation.py`로 돌렸고, 초기 상태 해시가 5090 기록과 같다.")
    w("7. **일치 검사 순서**: 계획은 평가 전 직렬·병렬 일치 검사였다. π0.5·GR00T의 GPU0 세트는 평가 전에 돌렸지만, 평가 워커의 GPU "
      "배정은 메모리 상황에 따라 정해져 같은 GPU 짝이 생기지 않는 경우가 있었다. 그래서 같은 GPU 짝이 3건 미만인 GPU는 평가가 끝난 뒤 "
      "그 GPU에서 평가된 에피소드 3개(처음·중간·끝)를 같은 메모리 상한으로 직렬 재실행했다(`conf_post_g*`). Xiaomi는 다른 작업과 "
      "GPU를 나눠 쓰는 동안 평가 전 검사가 메모리 대기로 평가 시작을 막아서, 평가 뒤에만 돌렸다. GR00T 세트는 맵 로딩 버그"
      "(fit 보고서가 맵으로 읽힘)로 한 번 실패해 다시 돌렸다. π0.5 평가 130회는 모두 GPU0에서 돌아 GPU1 직렬 세트는 GPU 간 비교만 된다.")
    if (HERE / "work/pi05/sweep/units").exists():
        w("8. **n 스윕(E)**: 계획의 두 n 외에 가능한 n을 모두 돌렸다. ⌈1.5n⌉이 후보 수를 넘는 n은 코사인 조건이 의미를 잃는 "
          "포화 구간으로 확장했다(A 참고). 새 맵은 C의 dense를 재사용하지 않고 에피소드마다 dense를 다시 돌려 짝지었다. 실행 순서는 "
          "GR00T-LIBERO → GR00T-RoboCasa → π0.5 → Xiaomi였고, 앞 조합의 남은 유닛이 모두 배정되면 다음 조합을 시작해 두 GPU를 함께 썼다. "
          "스윕에서는 직렬·병렬 일치 검사를 따로 하지 않았다.")
    w("")
    w("## 파일\n")
    w("- `<조합>/maps/ditpa_d*.json`: 스케줄. `ditpa_fit_<조합>.json`: 스텝별 점수·MSE 표.")
    w("- `<조합>/summary.csv`, `by_task.csv`, `paired_episodes.csv`, `conformance.json`. 상위 `paired_success.csv`는 Threshold 형식.")
    w("- `<조합>/calib.tar.gz`: 보정 에피소드 JSON(호출별 코사인 9×층×2, 스텝별 단독 생략 MSE·해시). `eval.tar.gz`: 평가 에피소드 JSON.")
    w("- `<조합>/conformance_runs.tar.gz`: 직렬 일치 검사 에피소드 JSON(`conf_g*`: 평가 전, `conf_post_g*`: 평가 후 같은 GPU, "
      "π0.5 `conf_g0_rep*`: 불일치 재현 실험). `pi-libero/conformance_probe.json`: 재현 실험 요약.")
    w("- `pi-libero/check_b_g*.json`, `offline_d.json`. `provenance/`: 코드, STATUS 로그, GPU 목록. `artifact_manifest.json`: SHA-256.")
    if (HERE / "work/pi05/sweep/units").exists():
        w("- `<조합>/sweep/`: E 스윕의 `summary.csv`·`by_task.csv`·`paired_episodes.csv`·`paired_success.csv`, n별 곡선 `curve.csv`, "
          "dense 재실행 비교 `dense_rerun.json`, 에피소드 JSON `sweep_eval.tar.gz`. π0.5는 `check_b_g0.json`·`offline_d.json`도 있다. "
          "상위 `sweep_curve.csv`: 네 조합의 n별 성공을 한 표로 모은 것.")
    out = a.repo / "DiTPA_baseline/hinton/README.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(out)


if __name__ == "__main__":
    main()
