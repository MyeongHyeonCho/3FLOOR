"""Write exp2_module_reuse/SUMMARY.md from whatever results exist (safe to run at any time, CPU only)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def jl(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}e}" if isinstance(x, float) and (abs(x) < 1e-2 and x != 0) else f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def stage1():
    idx = HERE / "obs/index.json"
    if not idx.exists():
        return ["(관측 미수집)"]
    calls = json.loads(idx.read_text())["calls"]
    eps = {}
    for c in calls:
        eps.setdefault((c["suite"], c["task"], c["init"]), c["episode_success"])
    lines = [f"- 저장한 추론 호출 {len(calls)}개 / 에피소드 {len(eps)}개 (`obs/`, 이미지 uint8, noise 고정)"]
    for s in ("libero_spatial", "libero_10"):
        e = [v for k, v in eps.items() if k[0] == s]
        n = sum(c["suite"] == s for c in calls)
        lines.append(f"  - {s}: 에피소드 {len(e)}개, 성공 {sum(e)}/{len(e)}, 호출 {n}개")
    sp = RES / "split.json"
    if sp.exists():
        d = json.loads(sp.read_text())
        lines.append(f"- 분석 집합: suite별 {d['per_suite']}개 무작위(seed {d['seed']}) → train {len(d['train'])} / test {len(d['test'])}")
    return lines


def stage2():
    p = RES / "stage2.json"
    if not p.exists():
        return ["(2단계 결과 없음)"], {}
    d = json.loads(p.read_text())
    L = []
    q = d.get("q2q3")
    if q:
        L += [f"관측: Q2 {q['n_q2_calls']}개 호출(전체 분석 집합), Q3 {q['n_q3_calls']}개(train, suite별 절반). eager, batch 10, GPU1.", ""]
        L += ["| 지표 | 값 |", "|---|---|"]
        L.append(f"| **G1** Spearman(c = modulation 후 입력 변화, b = 출력 변화), attn+MLP branch, 샘플 단위 | **{q['G1_spearman_c_b']:.3f}** (n={q['G1_n']}) → {'통과(≥0.6): online δ 진행' if q['G1_spearman_c_b'] >= 0.6 else '미달(<0.6): 고정 map만'} |")
        for mod in ("qkv", "core", "o_proj", "mlp"):
            L.append(f"| Spearman(c, b) {mod} / 참고: 정규화 전 입력(raw) | {q[f'spearman_c_b_{mod}']:.3f} / {q[f'spearman_raw_b_{mod}']:.3f} |")
        for m in ("attn", "mlp"):
            L.append(f"| {m}: Spearman(a = 출력 cosine, 민감도) 샘플 / 칸 평균 | {q[f'spearman_a_sens_{m}_samples']:.3f} / {q[f'spearman_a_sens_{m}_cellmean']:.3f} |")
            L.append(f"| {m}: Spearman(c, 민감도) 샘플 / 칸 평균 | {q[f'spearman_c_sens_{m}_samples']:.3f} / {q[f'spearman_c_sens_{m}_cellmean']:.3f} |")
        L.append(f"| 평균 민감도(MSE) attn / mlp | {q['sens_mean_by_module']['attn']:.2e} / {q['sens_mean_by_module']['mlp']:.2e} |")
        L.append(f"| MAC당 민감도 attn / mlp | {q['sens_per_mac_by_module']['attn']:.2e} / {q['sens_per_mac_by_module']['mlp']:.2e} |")
        L.append("| 출력 cosine 평균 (qkv / core / o_proj / mlp) | " + " / ".join(f"{q['cos_mean_by_module'][m]:.4f}" for m in ("qkv", "core", "o_proj", "mlp")) + " |")
        st = q["sens_mean_by_step"]
        L.append("| step별 평균 민감도 k=1..9 | " + ", ".join(f"{st[str(k)]:.1e}" for k in range(1, 10)) + " |")
        ly = q["sens_mean_by_layer"]
        top = sorted(ly, key=ly.get)
        L.append(f"| 민감도 낮은 layer 5 / 높은 layer 5 | {', '.join(top[:5])} / {', '.join(top[-5:])} |")
        L += ["", f"그림: `{q['figs']['q2']['cos_out']}`, `{q['figs']['q2']['rel_out']}`, `{q['figs']['q2']['rel_in_mod']}` (모듈별 step×layer 평균·표준편차), `{q['figs']['q3']}` (칸별 민감도)", ""]
    q4 = d.get("q4")
    if q4:
        L += [f"Q4 (test {next(iter(q4['configs'].values()))['n']}개 호출, eager, batch 10). MSE = 10-step 원본 대비 action chunk(50×7, 정규화) MSE, 평균 ± 95% CI. "
              f"참고: batch 구성만 바꿔도 생기는 bf16 차이 {q4['noise_floor_batch_shape_mse']:.1e}.", ""]
        L += ["| 절감 목표 | 정책 | config | 실제 FLOPs 절감 | 평균 MSE ± 95% CI | S 대비 평균 차이(짝, 95% CI) | 중앙값 MSE | S보다 낮은 호출 비율 | 중앙 log10(MSE/S) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for t, rows in q4["matched"].items():
            for fam in ("S", "U", "A", "M", "Msim", "D"):
                if fam in rows:
                    r = rows[fam]
                    if fam == "S":
                        L.append(f"| {int(float(t) * 100)}% | S | {r['name']} | {r['saved'] * 100:.1f}% | {r['mse']:.2e} ± {r['ci95']:.1e} | - | {r['median']:.2e} | - | - |")
                        continue
                    L.append(f"| {int(float(t) * 100)}% | {fam} | {r['name']} | {r['saved'] * 100:.1f}% | {r['mse']:.2e} ± {r['ci95']:.1e} | "
                             f"{r['diff_vs_S']:+.2e} ± {r['diff_ci95']:.1e}{' (낮음)' if r['lower_than_S'] else (' (높음)' if r['higher_than_S'] else '')} | "
                             f"{r['median']:.2e} | {r['win_frac_vs_S'] * 100:.0f}% ± {r['win_ci95'] * 100:.0f} | {r['median_log10_ratio_vs_S']:+.2f} |")
        L += ["", f"**G2 (미리 정한 기준: 평균 MSE, 짝 95% CI)**: M 또는 D가 S보다 낮은 지점 {'있음 → 통과' if q4['G2_pass'] else '없음 → 실패'}.",
              f"**G2 보조 (중앙값·호출별 승률, MSE 분포 꼬리가 두꺼워 추가)**: {'통과 — M/D가 대부분의 짝 호출에서 S보다 낮음' if q4.get('G2_robust_pass') else '실패'}. "
              "평균은 소수 호출의 큰 오차가 좌우합니다(config별 상위 5% 호출이 평균에서 차지하는 비중: "
              + ", ".join(f"{n} {q4['configs'][n]['top5pct_share'] * 100:.0f}%" for n in ("S6", "U_r4", "M_40", "S4") if n in q4["configs"]) + ").",
              f"그림: `{q4['fig']}` (왼쪽 평균 ± 95% CI, 오른쪽 중앙값)", ""]
        add = q4.get("additivity")
        if add:
            L += ["가산성 점검(계산값): 단일 칸 민감도(Q3) 합으로 예측한 MSE 대 실제 평균 MSE. '연속 2번째 칸' = 바로 앞 step도 재사용해서 더 오래된 출력을 쓰는 칸.", "",
                  "| map | 칸 수 | 연속 2번째 칸 | 예측(합) | 실제 평균 | 실제/예측 |", "|---|---|---|---|---|---|"]
            for n in ("U_r2", "U_r4", "U_r6", "M_10", "M_20", "M_40", "M_60", "A_r5"):
                if n in add:
                    a = add[n]
                    L.append(f"| {n} | {a['cells']} | {a['cells_second_in_run']} | {a['pred_sum_single']:.2e} | {a['observed_mean']:.2e} | {a['obs_over_pred']:.1f}× |")
            L.append("")
    return L, d


def stage1_timing():
    p = RES / "q1_timing.json"
    if not p.exists():
        return ["- Q1 미측정. GPU1에 sbkim 작업이 계속 상주해 엄격 규칙으로는 못 쟀고, 완화 규칙(상주 프로세스 SM 0% 확인)으로 시작했다가 "
                "사용자 결정(12-04 16:20)으로 취소했습니다. latency는 Thor에서 잽니다(4단계). 기록: `results/q1_timing_strict_not_measured.json`, STATUS."]
    d = json.loads(p.read_text())
    if not d.get("measured"):
        return [f"- Q1 미측정: {d.get('reason')} ({d.get('gpu_state', {}).get('time', '')})"]
    e = d["eager"]
    c = d["conditions"]
    if "relaxed" in c.get("latency_rule", ""):
        res_ = ", ".join(f"{p['user']} {p['mem_mb'] / 1024:.0f} GB" for p in c.get("resident_other_procs", [])) or "없음"
        nb = len({b["block"] for b in c.get("blocks", [])})
        rule = (f"완화 규칙(사용자 결정 12-04): GPU1에 타 프로세스 상주({res_}, 메모리만). 측정 블록 {nb}개마다 pmon(0.5초 간격)으로 "
                f"타 프로세스 SM 0% 확인, 겹친 시도 {c.get('blocks_discarded', 0)}회는 버리고 재측정, 경합 표시로 남긴 블록 "
                f"{len(c.get('blocks_contended_kept', []))}개, 확인 못 한 블록 {len(c.get('blocks_unverified', []))}개. "
                f"메모리 상한 {c.get('mem_cap_gib')} GiB(최대 예약 {c.get('max_memory_reserved_gib')} GiB)")
    else:
        rule = f"GPU1에 다른 프로세스 없음(측정 후 확인: {c.get('no_other_procs_after')})"
    L = [f"조건: {c['gpu']}, batch 1, 관측 {c['n_obs']}개, {rule}.", "",
         "| 구간 | eager kernel ms/chunk | eager 비중 | compile microbench 비중 |", "|---|---|---|---|"]
    names = {"q1_qkv": "qkv", "q1_core": "core", "q1_oproj": "o_proj", "q1_mlp": "mlp", "q1_norm": "norm", "q1_resid": "resid"}
    comp = d.get("compile", {}).get("share_compile", {})
    for r, nm in names.items():
        L.append(f"| {nm} | {e['per_range_ms_per_chunk'][r]['device_ms']:.1f} | {e['device_share'][r] * 100:.1f}% | {comp.get(nm if nm != 'resid' else '-', float('nan')) * 100:.1f}% |")
    L.append(f"\nexpert 루프 wall(eager) {e['expert_wall_ms_median']:.1f} ms; layer 내부 kernel 합 {e['device_ms_in_layers']:.1f} ms (나머지는 launch·CPU 오버헤드).")
    lw = d.get("compile", {}).get("expert_loop_wrapper", {})
    if lw:
        L += ["", "expert 루프 전체(함수형 wrapper, batch 1, CUDA event 중앙값 20회):", "",
              "| config | eager ms | compile(max-autotune) ms | compile 시 S10 대비 시간 절감 |", "|---|---|---|---|"]
        b = lw.get("S10", {}).get("max-autotune", {}).get("expert_ms")
        for n, v in lw.items():
            e, c = v.get("eager", {}).get("expert_ms"), v.get("max-autotune", {}).get("expert_ms")
            L.append(f"| {n} | {'-' if e is None else f'{e:.1f}'} | {'-' if c is None else f'{c:.1f}'} | {'-' if (c is None or not b) else f'{(1 - c / b) * 100:.1f}%'} |")
    pol = d.get("policies_eager")
    if pol:
        L += ["", "| config | 명목 FLOPs 절감 | expert ms (eager, batch 1) | 시간 절감 |", "|---|---|---|---|"]
        for n, v in pol.items():
            L.append(f"| {n} | {v['saved_nominal'] * 100:.1f}% | {v['expert_ms_median']:.1f} | {v['time_saved'] * 100:.1f}% |")
    return L


def stage3(root=None):
    root = root or RES / "stage3"
    cfgs = sorted([p for p in root.glob("*/episodes.jsonl") if p.parent.name != "dryrun"]) if root.exists() else []
    if not cfgs:
        return ["(3단계 미실행)"]
    data = {p.parent.name: {(r["suite"], r["task"], r["init"]): r for r in jl(p)} for p in cfgs}
    selp = HERE / "configs_stage3/selection.json"
    order = [c["name"] for c in json.loads(selp.read_text())["configs"]] if selp.exists() else []
    rank = lambda n: (order.index(n.replace("__compile", "")) if n.replace("__compile", "") in order else 99, n)  # noqa: E731
    data = dict(sorted(data.items(), key=lambda kv: rank(kv[0])))
    L = ["| config | mode | 명목 절감 | Spatial SR | libero_10 SR | 짝 비교 vs 같은 mode 10-step: base성공→실패 / base실패→성공 | 성공 ep 평균 호출 수 / 길이 |",
         "|---|---|---|---|---|---|---|"]
    for n, eps in data.items():
        cfgp = root / n / "config.json"
        cj = json.loads(cfgp.read_text()) if cfgp.exists() else {}
        saved = cj.get("saved_nominal")
        base_name = "base10__compile" if n.endswith("__compile") else "base10"
        base_name = base_name if base_name in data else None
        sr = {}
        for s in ("libero_spatial", "libero_10"):
            e = [r for k, r in eps.items() if k[0] == s]
            sr[s] = f"{sum(r['success'] for r in e)}/{len(e)}" if e else "-"
        t10 = {t: [r["success"] for k, r in eps.items() if k[0] == "libero_10" and k[1] == t] for t in (0, 8, 9)}
        sr["libero_10"] += " (" + ", ".join(f"t{t} {sum(v)}/{len(v)}" for t, v in t10.items() if v) + ")" if any(t10.values()) else ""
        disc = "-"
        if base_name and n != base_name:
            common = set(eps) & set(data[base_name])
            a = sum(data[base_name][k]["success"] and not eps[k]["success"] for k in common)
            b = sum((not data[base_name][k]["success"]) and eps[k]["success"] for k in common)
            from math import comb
            nd = a + b
            pval = min(1.0, 2 * sum(comb(nd, i) for i in range(0, min(a, b) + 1)) / 2 ** nd) if nd else 1.0
            disc = f"{a} / {b} (n={len(common)}, McNemar p={pval:.2f})"
        succ = [r for r in eps.values() if r["success"]]
        cs = f"{np.mean([r['n_calls'] for r in succ]):.1f} / {np.mean([r['env_steps'] for r in succ]):.0f}" if succ else "-"
        L.append(f"| {n.replace('__compile', '')} | {cj.get('mode', '-')} | {'-' if saved is None else f'{saved * 100:.1f}%'} | {sr['libero_spatial']} | {sr['libero_10']} | {disc} | {cs} |")
    fails = []
    for n in data:
        for r in data[n].values():
            if "failure_summary" in r:
                fails.append(f"- {n}: {r['failure_summary']['episode']} (steps {r['env_steps']}, calls {r['n_calls']}, gripper 전환 {r['failure_summary']['gripper_sign_changes']}회)"
                             + (f", GIF `results/stage3/{n}/{r['failure_summary']['gif']}`" if r["failure_summary"].get("gif") else ""))
    if fails:
        L += ["", "실패 에피소드 기록(config별 처음 3개, 실행 중 저장):"] + fails[:18]
    dc = root / "discordant_cases.json"
    if dc.exists():
        L += ["", "10-step은 성공했는데 config가 실패한 에피소드(같은 seed·noise로 재실행해 GIF 저장, `results/stage3/<config>/discordant/`):"]
        for c in json.loads(dc.read_text())["cases"]:
            a, b = c["config_result"], c["base10"]
            L.append(f"- {c['config']} {c['episode']}: config 성공={a['success']} (steps {a['env_steps']}, gripper 전환 {a.get('gripper_sign_changes')}회), "
                     f"10-step 성공={b['success']} (steps {b['env_steps']}); 기록 재현 {a['reproduces_logged_outcome']}/{b['reproduces_logged_outcome']}"
                     + (f"; GIF `{c['config']}/discordant/{a['gif']}`, `{c['config']}/discordant/base10_same_episode/{b['gif']}`" if a.get("gif") and b.get("gif") else ""))
    return L


def stage5():
    off = RES / "sweep/offline_report.json"
    if not off.exists():
        return ["(미실행)"]
    o = json.loads(off.read_text())
    rows = {r["name"]: r for r in o["rows"]}
    L = [f"기준(λ 하나): {o['criterion']}. Mx = 연속 재사용 제한 없음, Mg = 같은 기준 + 그 절감률에 필요한 최소 연속 제한(2/3/4/없음 → 상한 59.6/69.5/79.5/89.4%).",
         f"조건: {o['conditions']}.", "",
         "| 절감 | S median / mean | Mg median / mean (S보다 낮은 호출 비율) | Mx median / mean (비율) | U median / mean (비율) |", "|---|---|---|---|---|"]
    for lv in range(10, 100, 10):
        S = rows.get(f"S{10 - lv // 10}")
        cells = []
        for n in (f"Mg_{lv}", f"Mx_{lv}", f"U_r{lv // 10}"):
            r = rows.get(n)
            cells.append("-" if not r else f"{r['median']:.1e} / {r['mean']:.1e} ({r.get('win_frac_vs_S', float('nan')) * 100:.0f}%)")
        L.append(f"| {lv}% | {S['median']:.1e} / {S['mean']:.1e} | " + " | ".join(cells) + " |")
    L += ["", "그림: `figs/sweep_offline.png` (왼쪽 중앙값, 오른쪽 평균 + bootstrap 95% CI). 2단계 M map(가드 2, step 9 계산)은 60%까지 Mg와 거의 같아 표(`results/sweep/offline_report.json`)에만 있습니다."]
    sr = RES / "sweep/sr_report.json"
    sel = HERE / "configs_sweep/selection.json"
    if sel.exists():
        sj = json.loads(sel.read_text())
        L += ["", f"폐루프 SR 세트(미리 정한 규칙: 70/80/90%마다 S + Mg·Mx 중 오프라인 중앙값이 낮은 쪽; 40/60%는 3단계 결과 재사용): {sj['order']}"]
    if sr.exists():
        d = json.loads(sr.read_text())
        L += [f"조건: {d['conditions']}. 10-step {d['base10']['success']}/{d['base10']['n']}.",
              "최적점 규칙(사용자 결정 12-04): 절감률을 올려 가며 처음으로 [SR 하락 > 5%p 또는 유의하게 낮음(McNemar 양측 p < 0.05)]이 나오면 멈추고, 그 직전 지점.", "",
              "| 계열 | config | 절감 | SR | 10-step 대비 하락 | base성공→실패 / base실패→성공 | McNemar p | 통과 |", "|---|---|---|---|---|---|---|---|"]
        for fam, f in d["families"].items():
            for r in f["points"]:
                if r.get("status") == "not run":
                    L.append(f"| {fam} | {r['name']} | {r['level']}% | 미실행 | | | | |")
                    continue
                L.append(f"| {fam} | {r['name']} | {r['level']}% | {r['success']}/{r['n']}{'' if r['complete'] else ' (진행 중)'} | {r['drop_pp']:+.1f}%p | "
                         f"{r['base_ok_cfg_fail']} / {r['base_fail_cfg_ok']} | {r['mcnemar_p']:.3f} | {'예' if r['pass'] else '아니오'} |")
        L += [""] + [f"- {fam} 최적점: {f['optimal']} ({f['optimal_level']}%)" + (" — 다음 단계에서 실패해 탐색 종료" if f["search_ended_by_failure"] else " — 실패 지점 없음(측정한 최대 절감)")
                     for fam, f in d["families"].items()]
        if (HERE / "figs/sweep_sr.png").exists():
            L.append("- 그림: `figs/sweep_sr.png`")
    return L


def parent_block():
    """5-line exp2 summary + link at the bottom of ../results/SUMMARY.md (between markers; replaced on every run)."""
    p2 = RES / "stage2.json"
    d = json.loads(p2.read_text()) if p2.exists() else {}
    q, q4 = d.get("q2q3"), d.get("q4")
    g1 = f"G1 Spearman(modulated-input change, output change) = {q['G1_spearman_c_b']:.3f} → {'online δ 진행' if q['G1_spearman_c_b'] >= 0.6 else '고정 map만'}" if q else "G1: 2단계 대기 중"
    if q4:
        bits = []
        for t, rows in q4["matched"].items():
            bits.append(f"{int(float(t) * 100)}%: S {rows['S']['mse']:.1e}" + "".join(f", {f} {r['mse']:.1e}" for f, r in rows.items() if f in ("U", "M", "D")))
        wins = "; ".join(f"{int(float(t) * 100)}% " + ", ".join(f"{f} {r['win_frac_vs_S'] * 100:.0f}%" for f, r in rows.items() if f in ("U", "M"))
                         for t, rows in q4["matched"].items())
        g2 = (f"test action MSE 평균(10-step 대비) " + "; ".join(bits) + f" → G2(평균) {'통과' if q4['G2_pass'] else '실패'}. "
              f"그러나 호출별로는 S보다 오차가 작은 비율이 {wins}이고, 평균은 소수 호출의 큰 오차가 좌우합니다"
              f" → G2 보조(중앙값·승률) {'통과' if q4.get('G2_robust_pass') else '실패'}")
    else:
        g2 = "Q4(같은 FLOPs 절감에서 S/U/A/M/D의 action MSE): 대기 중"
    s3 = stage3()
    def _tot(c):
        a, b = c.split("|")[4].strip().split()[0], c.split("|")[5].strip().split()[0]
        return f"{int(a.split('/')[0]) + int(b.split('/')[0])}/{int(a.split('/')[1]) + int(b.split('/')[1])}"
    rows3 = [l for l in s3[2:] if l.startswith("| ")]
    sr = ("3단계 폐루프 성공(Spatial 100 + libero_10 60, 짝, eager): " + "; ".join(
        f"{l.split('|')[1].strip()} {_tot(l)}" + (f" [{l.split('|')[6].strip().split(' (')[0]} 엇갈림, {l.split('|')[6].strip().split('McNemar ')[-1].rstrip(')')}]" if "McNemar" in l else "")
        for l in rows3)) if rows3 else "3단계 SR: 미실행"
    lines = ["<!-- exp2 begin -->", "", "### exp2: 모듈 출력 재사용(QKV/attention/MLP) vs step 축소, 같은 expert FLOPs 절감",
             "1. 목적: 10 step 안에서 이전 step의 attn/MLP branch 출력을 재사용하는 것이 같은 절감률의 step 축소(S8/6/4 = 20/40/60%)보다 action 오차·SR을 덜 해치는지 확인 (학습 없음).",
             "2. 설계: 칸 = (step, layer, attn|mlp), 가드(step 0·9 항상 계산, 연속 재사용 ≤2) → 절감 상한 59.6%, attention만은 24.7%.",
             f"3. {g1}.",
             f"4. {g2}.",
             f"5. {sr}. 자세한 표·그림·조건: [exp2_module_reuse/SUMMARY.md](../exp2_module_reuse/SUMMARY.md)",
             "", "<!-- exp2 end -->"]
    sp = HERE.parent / "results/SUMMARY.md"
    old = sp.read_text() if sp.exists() else ""
    if "<!-- exp2 begin -->" in old:
        old = old[:old.index("<!-- exp2 begin -->")].rstrip("\n") + "\n"
    sp.write_text(old + "\n" + "\n".join(lines) + "\n")


def stage6():
    f = RES / "dse/report.json"
    if not f.exists():
        return ["(진행 중 또는 미실행)"]
    d = json.loads(f.read_text())
    L = [f"조건: {d['conditions']}.", f"선택 규칙: {d['rule']}.", "",
         "같은 절감에서 step만 줄인 것과 비교하려면 10% 단위 행을 보면 됩니다(그 사이 목표에서 'step만'은 절감이 더 큰 다음 N입니다).", "",
         "| 목표 절감 | frontier config | N | N-step 안 재사용 | 실제 절감 | test 중앙값 | step만 (config, 절감, 중앙값) | 재사용만 N=10 (config, 중앙값) | frontier가 둘보다 낮음 | 호출별 승률 vs step만 | 평균 (frontier / step만) | 최악 5% 호출의 오차 비중 (frontier / step만) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d["frontier"]:
        so, ro = r.get("step_only_ref_test_median"), r.get("reuse_only_test_median")
        better = all(x is None or r["test_median"] < x for x in (so, ro)) and not (so is None and ro is None)
        sos = "" if so is None else f"{r['step_only_ref_saved'] * 100:.0f}%, {so:.1e}"
        win = "-" if "win_vs_step" not in r or r["best"] == r.get("step_only_ref") else f"{r['win_vs_step'] * 100:.0f}%"
        mean = "-" if "step_only_ref_test_mean" not in r else f"{r['test_mean']:.1e} / {r['step_only_ref_test_mean']:.1e}"
        tail = "-" if "step_only_ref_top5pct_share" not in r else f"{r['test_top5pct_share'] * 100:.0f}% / {r['step_only_ref_top5pct_share'] * 100:.0f}%"
        L.append(f"| {r['target'] * 100:.1f}% | {r['best']} | {r['N']} | {r['reuse_within_N'] * 100:.0f}% | {r['saved_total'] * 100:.1f}% | {r['test_median']:.1e} | "
                 f"{r.get('step_only_ref') or '-'} {sos} | {r.get('reuse_only_N10') or '-'} {'' if ro is None else f'{ro:.1e}'} | "
                 f"{'예' if better else '아니오'} | {win} | {mean} | {tail} |")
    if (HERE / "figs/dse.png").exists():
        L += ["", "그림: `figs/dse.png` (왼쪽: 설계 공간, 색 = test 중앙값; 오른쪽: frontier vs step만 vs 재사용만)."]
    return L


def stage7():
    D = RES / "ladder"
    L = []
    rA, rB = D / "report_A.json", D / "report_B.json"

    def grid(rep, fams, levels):
        by = {(r["family"], r["level"]): r for r in rep["rows"]}
        out = ["| 절감 | " + " | ".join(fams) + " |", "|---" * (len(fams) + 1) + "|"]
        for lv in levels:
            cells = []
            for fm in fams:
                r = by.get((fm, lv))
                if not r:
                    cells.append("-")
                    continue
                w = f" ({r['win_vs_M'] * 100:.0f}%)" if "win_vs_M" in r else ""
                cells.append(f"{r['median']:.1e}{w}")
            out.append(f"| {lv}% | " + " | ".join(cells) + " |")
        return out

    L += ["### 세분화 사다리 (A: 선택 규칙 = 민감도÷MAC + DP + 가드로 고정, 결정 단위만 바꿈)"]
    if rA.exists():
        a = json.loads(rA.read_text())
        L += [f"조건: {a['conditions']}", "칸 = test 오차 중앙값 (M 대비 call 단위 승률). U/U+는 N = 2, 3, 5가 만드는 절감률에만 있음(U+_N3 = U_N3).", ""]
        L += grid(a, ["S", "M", "U", "U+", "P", "L"], [10, 20, 30, 40, 50, 60, 70, 80])
        L += ["", "해석 기준 판정(중앙값 비교):"]
        for v in a.get("verdict", []):
            parts = []
            if "P<S" in v:
                parts.append(f"P < S: {'예' if v['P<S'] else '아니오'} ({v['P_vs_S']})")
            if "M<L<P" in v:
                parts.append(f"M < L < P: {'예' if v['M<L<P'] else '아니오'} (M / L / P = {v['M_L_P']})")
            if parts:
                L.append(f"- {v['level']}%: " + "; ".join(parts))
        nP = [v["P<S"] for v in a.get("verdict", []) if "P<S" in v]
        nL = [v["M<L<P"] for v in a.get("verdict", []) if "M<L<P" in v]
        L += [f"- 요약: P < S {sum(nP)}/{len(nP)}개 수준 → {'재사용 방식 자체의 이득으로 기록' if nP and all(nP) else '그대로 기록(일관되지 않음)'}; "
              f"M < L < P {sum(nL)}/{len(nL)}개 수준 → {'세분화의 이득으로 기록' if nL and all(nL) else '그대로 기록(일관되지 않음)'}.",
              f"- 그림: `{a['fig']}`. 표 원본: `results/ladder/report_A.json`."]
    else:
        L.append("(DSE 뒤 실행 예정)")
    L += ["", "### 선택 규칙 (B: 결정 단위 = (step, 층, 모듈)로 고정)"]
    if rB.exists():
        b = json.loads(rB.read_text())
        L += [f"조건: {b['conditions']}", "M-cos = (1 − 인접 step 출력 cosine)÷MAC, M-rule = 민감도 없이 MLP 우선·step 9와 MLP L0–L1 제외·MAC 큰 순(동률은 앞 step, 낮은 층), "
              "M-attn/M-mlp = 한 모듈 종류만. 가드는 모두 같음.", ""]
        L += grid(b, ["S", "M", "M-cos", "M-rule", "M-attn", "M-mlp", "D"], [10, 20, 30, 40, 50, 60])
        sp = b.get("spearman_324", {})
        L += ["", "324칸(step 1–9 × 18층 × 2모듈, train 20 calls 평균) Spearman: " + ", ".join(f"{k} ρ = {v['rho']:.3f}" for k, v in sp.items()) + "."]
        if b.get("D_included"):
            L.append("마지막 값 ≥ 0.6 → online δ(D) 포함. D는 2단계 실행(같은 test calls·noise)을 재사용하고, 수준마다 train 절감률이 가장 가까운 δ를 골랐습니다: "
                     + ", ".join(f"{n} = {c['delta_cfg']} (train {c['train_saved'] * 100:.1f}%, test {c['saved'] * 100:.1f}%)" for n, c in b.get("D_choice", {}).items()) + ".")
        else:
            L.append("마지막 값 < 0.6 → online δ(D)는 평가하지 않음.")
        L.append(f"- 그림: `{b['fig']}`. 표 원본: `results/ladder/report_B.json`.")
    else:
        L.append("(A 다음 실행 예정)")
    L += ["", "### 성공률 재확인 (C)"]
    sr = D / "sr_report.json"
    sel = HERE / "configs_ladder/selection.json"
    if sel.exists():
        s = json.loads(sel.read_text())
        L.append(f"선택: {s['rule']} → {s['order']}")
        if s.get("same_as"):
            L.append("이미 폐루프로 잰 맵과 test 출력이 같아 다시 돌리지 않음(그 결과를 씀): " + ", ".join(f"{a} = {b}" for a, b in s["same_as"].items()))
    if sr.exists():
        d = json.loads(sr.read_text())
        L += [f"조건: {d['conditions']}. 10-step {d['base10']['success']}/{d['base10']['n']}.", "",
              "| config | 단계 | GPU | 명목 절감 | 성공 | 10-step 대비 | base성공→실패 / base실패→성공 | McNemar p | Holm p | 통과(원 p) | 통과(Holm) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in d["runs"]:
            if "mcnemar_p" not in r:
                L.append(f"| {r['name']} | {r['source']} | {r.get('gpu', '')} | | {r['status']} | | | | | | |")
                continue
            sv = "-" if r.get("saved_nominal") is None else f"{r['saved_nominal'] * 100:.0f}%"
            L.append(f"| {r['name']} | {r['source']} | {r.get('gpu', 1)} | {sv} | {r['success']}/{r['n']} | {-r['drop_pp']:+.1f}%p | {r['base_ok_cfg_fail']} / {r['base_fail_cfg_ok']} | "
                     f"{r['mcnemar_p']:.3g} | {r['p_holm']:.3g} | {'예' if r['pass'] else '아니오'} | {'예' if r['pass_holm'] else '아니오'} |")
        for r in d["runs"]:
            v = r.get("vs_base10_gpu0")
            if v:
                L.append(f"\n{r['name']} (GPU0) 같은 GPU의 10-step과 짝지은 비교 (Holm 제외): {r['success']}/{r['n']} vs {v['base_success']}/{r['n']}, "
                         f"base성공→실패 {v['base_ok_cfg_fail']} / base실패→성공 {v['base_fail_cfg_ok']}, McNemar p {v['mcnemar_p']:.3g}.")
        g = d.get("gpu_check_base10_gpu0")
        if g and "mcnemar_p" in g:
            L.append(f"\nGPU 확인 (Holm 제외): 10-step을 GPU0(다른 사용자 작업과 공유)에서 다시 돌림 → {g['success']}/{g['n']} "
                     f"(GPU1 {d['base10']['success']}/{d['base10']['n']}), 같은 결과 {g['same_outcome']}/{g['n']} episode, "
                     f"GPU1성공→GPU0실패 {g['gpu1_ok_gpu0_fail']} / 반대 {g['gpu1_fail_gpu0_ok']}, McNemar p {g['mcnemar_p']:.3g}. "
                     "GPU0에서 돈 config의 10-step 대비 차이는 이 GPU 차이를 포함합니다.")
        elif g:
            L.append(f"\nGPU 확인: 10-step GPU0 재실행 {g['status']}")
    elif sel.exists():
        L.append("(폐루프 평가 진행 중)")
    tl = HERE / "thor/maps/thor_list.txt"
    if tl.exists() and "P_40" in tl.read_text():
        L += ["", "### Thor (D)", "`thor/maps/P_40.json`, `P_60.json`을 `thor_list.txt`에 추가했습니다. `run_all.sh` 기본값은 모든 config(10-step 기준선 포함)에 adaRMS 상수화(const_time)를 켜고 잽니다."]
    return L


def main():
    status =(HERE / "STATUS").read_text().splitlines()[-1] if (HERE / "STATUS").exists() else ""
    L = ["# exp2: π0.5 action expert 모듈 출력 재사용 vs step 축소", "",
         f"갱신: {dt.datetime.now():%Y-%m-%d %H:%M} KST. 마지막 STATUS: `{status}`", "",
         "모든 수치는 lerobot/pi05_libero_finetuned(bf16), GPU1 RTX PRO 5000 기준입니다. 측정 조건은 각 표에 적었습니다. FLOPs는 action token 기준 계산값입니다(`00_recon.md` §3).", "",
         "## 0단계 정찰", "`00_recon.md`: 코드 구조, 모듈별 FLOPs, 계획 수정점(재사용 칸 = attn branch / MLP, 가드 상한 59.6%, A 상한 24.7%, batch 수치 잡음).", "",
         "## 1단계 기준선 + 관측", "A / B8 / C9 기준선(Spatial 2 task × 10 init, eager): 모두 20/20. expert ms A 184.4 → B8 148.9(−19%) → C9 161.2(−13%). `../results/SUMMARY.md` 참고.", ""]
    L += stage1() + [""]
    L += ["## 2단계 오프라인 분석", "### Q1 시간 분해"] + stage1_timing() + ["", "### Q2–Q4"]
    s2, _ = stage2()
    L += s2 + ["", "## 3단계 폐루프 SR (Spatial 10 task × init 0–9, libero_10 task 0/8/9 × init 0–19, config 간 같은 seed·noise, GPU1, mode는 표에 표기)"]
    sel = HERE / "configs_stage3/selection.json"
    if sel.exists():
        sj = json.loads(sel.read_text())
        L += [f"선택 규칙: {sj['rule']}. " + "; ".join(f"{c['name']} ({c['why']})" for c in sj["configs"]), ""]
    ck = RES / "thor_wrapper_check.json"
    if ck.exists() and "compile" in json.loads(ck.read_text()):
        c = json.loads(ck.read_text())["compile"]
        L += [f"compile 확인(고정 map wrapper, max-autotune): {'성공' if c.get('ok') else '실패 → eager'}"
              + (f", eager 대비 max|Δ| {c['max_abs_vs_eager']:.2e}, MSE {c['mse_vs_eager']:.2e}, compile {c['compile_s']:.0f} s" if c.get("ok") else f" ({c.get('error', '')[:200]})"), ""]
    L += stage3()
    if (HERE / "figs/stage3_sr.png").exists():
        L += ["", "그림: `figs/stage3_sr.png` (config별 성공률과 Wilson 95% CI; 오른쪽은 task 8, 재현 init 포함)"]
    if (RES / "stage3_rep").exists():
        L += ["", "### 3단계 재현: 평가에 안 쓴 초기 상태 (libero_10 task 8, init 20–49, eager, 같은 seed 규칙)",
              "M_40이 task 8에서 base10보다 높게 나온 것(18/20 대 14/20)이 우연인지 확인하는 추가 실험입니다."] + stage3(RES / "stage3_rep")
    L += ["", "## 4단계 Thor 전달물", "`thor/`: `pi05_reuse_map.py`(map 적용 wrapper, 함수형·compile 대응), `measure_latency.py`(VLM/expert/전체 ms), `run_all.sh` + `table.py`(Thor sweep), `check_wrapper.py`, `README.md`, `maps/`(Q4 map 전부), `sample_obs.pt`.",
          "Hinton 확인: 빈 map = lerobot 원본과 비트 단위 동일, map 적용 = 분석 hook과 비트 단위 동일(eager)."]
    fm = RES / "final_map.json"
    if fm.exists():
        f = json.loads(fm.read_text())
        per = {k: sum(len(v) for v in ls.values()) for k, ls in sorted(f["map"].items(), key=lambda kv: int(kv[0]))}
        L.append(f"- 최종 고정 map: `results/final_map.json` = `thor/maps/final_map.json` ({f['name']}, 명목 expert FLOPs 절감 {f['saved_nominal'] * 100:.1f}%, "
                 f"재사용 칸 {sum(per.values())}개, step별 {per}). 선정 근거: {f.get('selected_because', '-')}")
    v1 = RES / "thor_wrapper_check.json"
    if v1.exists() and "compile" in json.loads(v1.read_text()):
        L.append(f"- compile 1차 확인(3단계 시작 시): {'성공' if json.loads(v1.read_text())['compile'].get('ok') else '실패(CUDA graph 출력 덮어쓰기: prefix 출력이 다음 compile 함수로 넘어감) → 3단계는 eager'}.")
    v2 = RES / "thor_wrapper_check_v2.json"
    if v2.exists():
        for mode, v in json.loads(v2.read_text()).get("compile_modes", {}).items():
            L.append(f"- compile 2차 확인(wrapper 수정: 호출마다 cudagraph step 표시 + 출력 복사), {mode}: " + (
                f"성공, eager 대비 max|Δ| {v['max_abs_vs_eager']:.1e}, MSE {v['mse_vs_eager']:.1e}, 반복 호출 동일 {v['repeat_calls_identical']}, "
                f"sample_actions {v['sample_actions_ms_median_10']:.1f} ms({'다른 프로세스 없음' if v['latency_valid'] else '경합 있음, 참고값'})" if v["ok"] else f"실패 ({v['error'][:150]})"))
    else:
        L.append("- compile 2차 확인(wrapper 수정 후): 3단계가 끝난 뒤 GPU1에서 실행 예정.")
    ex = RES / "exact_opts_check.json"
    if ex.exists():
        e = json.loads(ex.read_text())
        nm = e["no_map"]
        L.append(f"- 정확한 최적화 옵션 확인(`thor/check_exact_opts.py`, test {nm['const_time']['n']}호출, eager): const_time(adaRMS·time 상수화) "
                 f"비트 동일 {nm['const_time']['bit_equal_count']}/{nm['const_time']['n']}; drop_empty_cams MSE 중앙값 {nm['drop_empty_cams']['mse_median']:.1e}, "
                 f"최대 {nm['drop_empty_cams']['mse_max']:.1e}(경계 상태 1호출); trim_lang 중앙값 {nm['trim_lang']['mse_median']:.1e}, 최대 {nm['trim_lang']['mse_max']:.1e}. "
                 "범위가 action expert로 정해져 Thor 기본은 const_time만 켭니다.")
    L += ["", "## 5단계 threshold sweep (사용자 요청 12-04: 가드를 풀고 생략을 늘려 정확도 최적점 찾기)"] + stage5()
    L += ["", "## 6단계 2차원 DSE (step 수 N × N-step 안 재사용, 사용자 요청 12-04)"] + stage6()
    L += ["", "## 7단계 추가 비교: 세분화 사다리 + 선택 규칙 ablation (사용자 계획 12-04)"] + stage7()
    s8 = RES / "stage8/report.md"  # written by `stage8.py report`
    if s8.exists():
        L += ["", s8.read_text().rstrip()]
    s9 = RES / "stage9/report.md"  # written by `stage9.py report`
    if s9.exists():
        L += ["", s9.read_text().rstrip()]
    extra = HERE / "SUMMARY_notes.md"
    if extra.exists():
        L += ["", extra.read_text()]
    (HERE / "SUMMARY.md").write_text("\n".join(L) + "\n")
    parent_block()
    print("\n".join(L))


if __name__ == "__main__":
    main()
