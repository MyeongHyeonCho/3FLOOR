"""Check the DiTPA cells of the counterpart's Threshold comparison figure against the Hinton DiTPA-tau results
(user request 12-11: put the fill values and the checks on git and the team doc).

Inputs
- results/<pair>/tau/... via results/<pair>/tau/closed_loop/summary.csv (our DiTPA-tau main-condition closed loop) and
  results/<pair>/tau/eval_plan.json (map name and reused steps)
- external/threshold_09587cd/: the counterpart's figure table (points.csv) and Thor DiTPA latency summaries
  (Threshold_based/ditpa_eval at commit 09587cd, see SOURCE.txt)
Output: results/ditpa_comparison_check.csv (one row per pair).

  /usr/bin/python3 comparison_check.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE / "external" / "threshold_09587cd"
PAIRS = ("pi-libero", "gr00t-libero", "gr00t-robocasa", "xiaomi-robocasa")
STEPS = {"pi-libero": 10, "gr00t-libero": 4, "gr00t-robocasa": 4, "xiaomi-robocasa": 5}
THOR = {"pi-libero": "ditpa_eval_summary.csv", "gr00t-libero": "ditpa_eval_summary.csv",
        "gr00t-robocasa": "ditpa_eval_gr00t-robocasa_summary.csv", "xiaomi-robocasa": "ditpa_eval_xiaomi-robocasa_summary.csv"}


def rows(p: Path):
    with p.open() as f:
        return list(csv.DictReader(f))


def main():
    pts = {(r["pair"], r["method"]): r for r in rows(EXT / "points.csv")}
    out = []
    for pair in PAIRS:
        plan = json.loads((HERE / "results" / pair / "tau" / "eval_plan.json").read_text())
        main_map = next(m for m in plan["maps"] if m["label"] in ("main", "주 조건"))
        cl = {r["condition"]: r for r in rows(HERE / "results" / pair / "tau" / "closed_loop" / "summary.csv")}
        r, dn = cl[main_map["map"]], cl["dense"]
        thor = {x["condition"]: x for x in rows(EXT / THOR[pair]) if x["pair"] == pair}
        td, tt = thor["dense"], thor["ditpa"]
        reused = int(tt.get("reused_step_count") or 0)
        denoise = int(tt.get("denoising_steps") or tt["native_steps"])
        n_main = len(main_map["steps"])
        if reused == n_main and denoise == STEPS[pair]:
            how, match = f"{STEPS[pair]} step 중 {reused} step 재사용(연속)", "재사용 step 수 같음"
        else:
            how, match = f"step 수 {STEPS[pair]} → {denoise}(재사용 없음)", "실행 방식 다름 (성공률 = 재사용 / latency = step 축소)"
        fig_d, fig_n, fig_o = pts[(pair, "DiTPA")], pts[(pair, "Naive")], pts[(pair, "Ours")]
        lat = float(tt["e2e_p50_ms"])
        out.append({
            "pair": pair,
            "tau_main_map": main_map["map"], "reuse_steps": " ".join(map(str, main_map["steps"])),
            "native_steps": STEPS[pair],
            "hinton_success": r["success"], "hinton_episodes": r["episodes"],
            "hinton_success_pct": round(100 * int(r["success"]) / int(r["episodes"]), 2),
            "paired_dense_success": dn["success"], "gained": r["gained"], "lost": r["lost"],
            "mcnemar_exact_p": round(float(r["mcnemar_exact_p"]), 3),
            "figure_ditpa_success_pct": fig_d["success_rate_pct"],
            "figure_naive_success": f"{fig_n['success_count']}/{fig_n['success_episodes']} ({fig_n['success_hardware']})",
            "figure_ours_success": f"{fig_o['success_count']}/{fig_o['success_episodes']} ({fig_o['success_hardware']})",
            "thor_ditpa_condition": how, "thor_vs_success_map": match,
            "thor_ditpa_p50_ms": round(lat, 2), "thor_same_run_dense_p50_ms": round(float(td["e2e_p50_ms"]), 2),
            "figure_naive_p50_ms": round(float(fig_n["e2e_p50_ms"]), 2),
            "figure_norm_latency": round(float(fig_d["e2e_p50_vs_naive"]), 3),
            "same_run_norm_latency": round(lat / float(td["e2e_p50_ms"]), 3),
            "figure_ours_norm_latency": round(float(fig_o["e2e_p50_vs_naive"]), 3),
        })
    dst = HERE / "results" / "ditpa_comparison_check.csv"
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for x in out:
        print(x)


if __name__ == "__main__":
    main()
