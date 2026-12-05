"""exp4 report from results/{exact,mac,pad_check,sim,sens}.json|npz -> results/report_v1.md (Korean).  python3 v_report.py"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
L = []
mac = json.loads((R / "mac.json").read_text())
G = 1e9
tot = mac["total"]
lay = mac["vlm_layer"]
L += ["## exp4 V1/V2: VLM(PaliGemma prefix) 호출 간 재사용 — 1차 결과", "",
      "### 호출 1회당 연산량 (batch 1, 계산값)", "",
      "| 부분 | GMAC | 비율 |", "|---|---|---|",
      f"| VLM (Gemma-2B 18층, token {mac['T']}) | {mac['vlm'] / G:.0f} | {mac['vlm'] / tot * 100:.0f}% |",
      f"| SigLIP (카메라 slot {mac['n_img']}개) | {mac['siglip'] / G:.0f} | {mac['siglip'] / tot * 100:.0f}% |",
      f"| action expert (10 step) | {mac['expert'] / G:.0f} | {mac['expert'] / tot * 100:.0f}% |",
      f"| 합계 | {tot / G:.0f} | 100% |", "",
      f"VLM 층 하나: attn {lay['attn'] / G:.1f} GMAC (q {lay['q'] / G:.1f}, k/v {lay['kv'] / G:.1f}, core {lay['core'] / G:.1f}, "
      f"o {lay['o'] / G:.1f}), MLP {lay['mlp'] / G:.1f} GMAC. MLP 칸 하나 = 전체의 {lay['mlp'] / tot * 100:.1f}%, attn 칸 하나 = "
      f"{lay['attn'] / tot * 100:.2f}%.", ""]
ex = json.loads((R / "exact.json").read_text())
L += ["### 정확성", "",
      f"- hook(재사용 없음) vs 원본 sample_actions: 최대 차이 {ex['hooked_vs_original_maxabs']} (비트 단위 동일)",
      f"- 마지막 VLM 층의 attn 출력·MLP를 다른 호출 값으로 바꿔도(k/v는 새로 계산) action 최대 차이 {ex['last_layer_dead_fresh_kv_maxabs']}: "
      "마지막 층은 k/v projection만 쓰이고 나머지는 버려지는 연산입니다.", ""]
pc = R / "pad_check.json"
if pc.exists():
    s = json.loads(pc.read_text())["summary"]
    L += [f"- padding token 제거(빈 3번째 카메라 + 언어 padding, 평균 {s['T_valid_mean']:.0f}/968 token만 계산): action MSE 중앙값 "
          f"{s['pad_mse_median']:.1e} (최대 {s['pad_mse_max']:.1e}); 같은 호출을 batch 1 vs batch 8로 계산한 수치 차이 중앙값 "
          f"{s['batch_floor_mse_median']:.1e} (최대 {s['batch_floor_mse_max']:.1e}), {s['n_calls']} call.",
          f"- 무료 절감 합계(계산값): VLM {s['mac_full_GMAC']['vlm']:.0f} → {s['mac_valid_minus_dead_last_layer_vlm_GMAC']:.0f} GMAC, "
          f"SigLIP {s['mac_full_GMAC']['siglip']:.0f} → {s['mac_valid_GMAC']['siglip']:.0f} GMAC.", ""]
sim = R / "sim.npz"
if sim.exists():
    d = np.load(sim)
    S, mods, groups = d["S"], list(d["mods"]), list(d["groups"])
    gl = {"img0": "main cam", "img1": "wrist cam", "lang": "언어+state"}
    L += ["### 연속 호출(10 env step 간격) 사이 변화량: 상대 L1 중앙값, 직전 호출 기준", "",
          "| 층 | " + " | ".join(f"{m} {gl[g]}" for m in ("attn", "mlp", "k") for g in ("img0", "img1", "lang")) + " |",
          "|---|" + "---|" * 9]
    for l in range(S.shape[1]):
        row = []
        for m in ("attn", "mlp", "k"):
            for g in ("img0", "img1", "lang"):
                row.append(f"{np.nanmedian(S[:, l, mods.index(m), groups.index(g), 0]):.2f}")
        L.append(f"| {l} | " + " | ".join(row) + " |")
    E = d["EMB"]
    L += ["", "입력 embedding 변화(상대 L1 중앙값, c-1 / c-2): " + ", ".join(
        f"{gl[g]} {np.nanmedian(E[:, groups.index(g), 0]):.2f} / {np.nanmedian(E[:, groups.index(g), 1]):.2f}" for g in ("img0", "img1", "lang")), ""]
    L += ["### 기준선: 호출 통째 생략", "", "| 방법 | 실행 10 action MSE 중앙값 / 평균 | chunk 50 MSE 중앙값 |", "|---|---|---|"]
    names = {"vlm_all_stale_c1": "VLM 전체를 직전 호출 값으로(KV 포함)", "vlm_all_fresh_c1": "VLM 전체 직전 호출 값, k/v만 새로",
             "vlm_all_stale_c2": "VLM 전체를 2호출 전 값으로", "chunk_ext_c1": "호출 생략: 직전 chunk의 10–19번째 action 실행 (n_action_steps 20)",
             "chunk_ext_c2": "2호출 생략: 2호출 전 chunk의 20–29번째"}
    for k, nm in names.items():
        ex_ = d[f"exec_{k}"]
        er = d[f"err_{k}"]
        L.append(f"| {nm} | {np.nanmedian(ex_):.1e} / {np.nanmean(ex_):.1e} | {np.nanmedian(er):.1e} |" if not np.all(np.isnan(er))
                 else f"| {nm} | {np.nanmedian(ex_):.1e} / {np.nanmean(ex_):.1e} | — |")
    L.append("")
sens = R / "sens.npz"
if sens.exists():
    d = np.load(sens)
    ERR, EXE, cells = d["ERR"], d["EXE"], [c for c in d["cells"]]
    L += ["### 단일 칸 민감도 (칸 하나만 이전 호출 값으로): chunk 50 MSE 중앙값, c-1 / c-2", "",
          "| 층 | attn (KV도 이전 값) | attn (k/v 새로) | MLP |", "|---|---|---|---|"]
    for l in range(18):
        row = []
        for suf in ("attn:stale", "attn:fresh", "mlp:-"):
            i = cells.index(f"{l}:{suf}")
            row.append(f"{np.nanmedian(ERR[:, i, 0]):.1e} / {np.nanmedian(ERR[:, i, 1]):.1e}")
        L.append(f"| {l} | " + " | ".join(row) + " |")
    L.append("")
(R / "report_v1.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# ------------------------------------------------------------------ token-level, maps, SR (appended 12-05 23:05)
L2 = []
tk = R / "tok.npz"
if tk.exists():
    d = np.load(tk)
    ML = {"lowchange": "변화 작은 이미지 token", "random": "무작위 token(대조)", "lowchange_main_only": "변화 작은 token, main cam만"}
    L2 += ["### token 단위 재사용 (train 120 call, 모든 층에서 고른 이미지 token의 출력·K/V를 직전 호출 값으로)", "",
           "| 선택 | " + " | ".join(f"q={q:g}" for q in d["qs"]) + " |", "|---|" + "---|" * len(d["qs"])]
    for mi, m in enumerate(d["modes"]):
        L2.append(f"| {ML[str(m)]} | " + " | ".join(
            f"VLM {np.nanmean(d['SAV'][:, mi, qi]) * 100:.0f}%: {np.nanmedian(d['ERR'][:, mi, qi]):.1e}" for qi in range(len(d["qs"]))) + " |")
    L2 += ["", "(칸 = pad 제거 VLM 대비 절감 : chunk 50 MSE 중앙값)", ""]
mp = R / "maps.json"
if mp.exists():
    d = json.loads(mp.read_text())
    NM = {"VA_c1": "VLM 16층 attn+MLP, 직전 호출 값", "VA_c2": "VLM 16층, 2호출 전 값", "VB_c1": "VA + 14·15층 MLP, 직전 호출",
          "VB_c2": "VB, 2호출 전", "VC_c1": "VB + 14·15층 attn, 직전", "VC_c2": "VC, 2호출 전", "VD_c1": "VC + 2층 attn·MLP, 직전",
          "VD_c2": "VD, 2호출 전", "M_20": "expert 재사용 M_20 (exp2)", "M_40": "expert 재사용 M_40 (exp2)",
          "S8": "expert step 10→8", "S6": "expert step 10→6", "VA_c1+M_40": "VA + M_40", "skip_call": "호출 생략 (직전 chunk 10–19번째 실행)"}
    L2 += [f"### test {len(d['keys'])} call: 호출 1회당 전체 연산 절감 vs action 오차", "",
           "| 방법 | 재사용 호출 1회당 절감(전체 call 대비) | chunk 50 MSE 중앙값 / 평균 | 실행 10 action MSE 중앙값 |", "|---|---|---|---|"]
    for k, v in d["summary"].items():
        em = "—" if v["err_median"] is None else f"{v['err_median']:.1e} / {v['err_mean']:.1e}"
        L2.append(f"| {NM.get(k, k)} | {v['saved_total'] * 100:.1f}% | {em} | {v['exec_median']:.1e} |")
    e = d["err"]
    L2 += ["", f"짝 비교: VA_c1 오차 < M_40 오차인 call {np.mean(np.array(e['VA_c1']) < np.array(e['M_40'])) * 100:.0f}%, "
           f"< S6 {np.mean(np.array(e['VA_c1']) < np.array(e['S6'])) * 100:.0f}%.", ""]
(R / "report_v1.md").write_text("\n".join(L + L2) + "\n")
print("\n".join(L2))
