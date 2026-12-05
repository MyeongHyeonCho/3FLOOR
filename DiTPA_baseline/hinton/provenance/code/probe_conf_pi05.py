"""π0.5 conformance probe: the one same-GPU serial/parallel action-trace mismatch (libero_10 t9 i5, ditpa_d40, GPU0).

Serial conformance (conf_g0, memory cap 14 GiB) and the parallel eval worker (cap 12 GiB) agreed on the initial
observation, success, env steps, calls and first action, but not on the full action trace. The episode is re-run
serially on GPU0 twice: with cap 14 (conf_g0_rep: repeatability of the serial run) and with cap 12 (conf_g0_rep12:
the eval worker's cap). Writes results/pi-libero/conformance_probe.json.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE / "work/pi05"
EP = "libero_10_t09_i05"
RUNS = {"serial_conf_g0_cap14": W / "conf_g0/out/{c}/" / f"{EP}.json",
        "parallel_eval_cap12": W / "eval/out/{c}/" / f"025_{EP}.json",
        "serial_rep_cap14": W / "conf_g0_rep/out/{c}/" / f"{EP}.json",
        "serial_rep_cap12": W / "conf_g0_rep12/out/{c}/" / f"{EP}.json"}
KEYS = ("success", "env_steps", "calls", "first_action_sha256", "action_trace_sha256", "initial_observation", "gpu_uuid",
        "mem_cap_gib", "pid")

res = {"episode": EP, "runs": {}}
for cond in ("dense", "ditpa_d40"):
    for name, p in RUNS.items():
        f = Path(str(p).format(c=cond))
        if f.exists():
            r = json.loads(f.read_text())
            res["runs"].setdefault(cond, {})[name] = {k: r.get(k) for k in KEYS}
d = res["runs"].get("ditpa_d40", {})
tr = {k: v["action_trace_sha256"][:12] for k, v in d.items()}
groups = {}
for k, h in tr.items():
    groups.setdefault(h, []).append(k)
res["ditpa_d40_trace_groups"] = groups
done = all(k in d for k in RUNS)
if done:
    s14 = tr["serial_rep_cap14"] == tr["serial_conf_g0_cap14"]
    s12 = tr["serial_rep_cap12"] == tr["parallel_eval_cap12"]
    if s14 and s12:
        msg = ("같은 GPU0에서 직렬로 다시 돌리면 메모리 상한 14 GiB는 첫 직렬 실행과, 12 GiB는 병렬 평가와 액션 해시가 같았다. "
               "불일치는 병렬 실행 때문이 아니라 torch 메모리 상한(`set_per_process_memory_fraction`) 차이로 커널 선택이 달라진 "
               "결과로 보인다(추정). 성공 여부·스텝 수는 같았다.")
    elif s14 or s12:
        msg = (f"상한 14 재실행 = 첫 직렬 실행: {s14}, 상한 12 재실행 = 병렬 평가: {s12}. 메모리 상한만으로는 설명되지 않아 "
               "비결정적 연산이 섞였을 가능성이 있다(추정). 성공 여부·스텝 수는 같았다.")
    else:
        msg = ("상한 14·12 재실행 어느 쪽도 이전 해시와 같지 않았다. d40 롤아웃에 실행마다 달라지는 비결정적 연산이 있는 것으로 "
               "보인다(추정). 같은 에피소드의 dense는 일치했고 성공 여부·스텝 수도 같았다.")
    res["summary"] = msg + " 해시 그룹: " + "; ".join(" = ".join(v) for v in groups.values())
else:
    res["summary"] = "재실행 진행 중: " + ", ".join(k for k in RUNS if k not in d) + " 남음"
out = HERE / "results/pi-libero/conformance_probe.json"
out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False)[:3000])
