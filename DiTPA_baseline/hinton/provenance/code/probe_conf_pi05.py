"""π0.5 conformance probe: the one same-GPU serial/parallel action-trace mismatch (libero_10 t9 i5, ditpa_d40, GPU0).

Serial conformance (conf_g0, memory cap 14 GiB) and the parallel eval worker (cap 12 GiB) agreed on the initial
observation, success, env steps, calls and first action, but not on the full action trace. The episode was re-run
serially on GPU0: cap 14 (conf_g0_rep), cap 12 (conf_g0_rep12), and three more times with per-call observation/action
hashes (conf_g0_rep_a/b/c, probe_conf_pi05.sh). Writes results/pi-libero/conformance_probe.json.
"""
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE / "work/pi05"
EP = "libero_10_t09_i05"
RUNS = {"serial_conf_g0_cap14": W / "conf_g0/out/{c}" / f"{EP}.json",
        "parallel_eval_cap12": W / "eval/out/{c}" / f"025_{EP}.json",
        "serial_rep_cap14": W / "conf_g0_rep/out/{c}" / f"{EP}.json",
        "serial_rep_cap12": W / "conf_g0_rep12/out/{c}" / f"{EP}.json",
        **{f"serial_rep_{r}_cap14": W / f"conf_g0_rep_{r}/out/{{c}}" / f"{EP}.json" for r in "abc"}}
KEYS = ("success", "env_steps", "calls", "first_action_sha256", "action_trace_sha256", "initial_state",
        "initial_observation", "gpu_uuid", "mem_cap_gib", "pid")

res = {"episode": EP, "runs": {}, "trace_groups": {}, "per_call_divergence": {}}
for cond in ("dense", "ditpa_d40"):
    recs = {}
    for name, p in RUNS.items():
        f = Path(str(p).format(c=cond))
        if f.exists():
            recs[name] = json.loads(f.read_text())
    res["runs"][cond] = {k: {x: r.get(x) for x in KEYS} for k, r in recs.items()}
    groups = {}
    for k, r in recs.items():
        groups.setdefault(r["action_trace_sha256"][:12], []).append(k)
    res["trace_groups"][cond] = groups
    # per-call: first call where two runs differ, and whether the observation or the action differs first
    traced = {k: r for k, r in recs.items() if "call_obs_sha16" in r}
    for a, b in itertools.combinations(sorted(traced), 2):
        oa, ob = traced[a]["call_obs_sha16"], traced[b]["call_obs_sha16"]
        aa, ab = traced[a]["call_action_sha16"], traced[b]["call_action_sha16"]
        first = None
        for i in range(min(len(oa), len(ob))):
            if oa[i] != ob[i]:
                first = {"call": i, "differs_first": "observation (actions of earlier calls identical)"}
                break
            if aa[i] != ab[i]:
                first = {"call": i, "differs_first": "action for an identical observation"}
                break
        res["per_call_divergence"].setdefault(cond, {})[f"{a} vs {b}"] = first or {"call": None, "differs_first": "none"}

d40 = res["runs"]["ditpa_d40"]
dense = res["runs"]["dense"]
pix = [k for k, v in {**{f"dense/{k}": v for k, v in dense.items()}, **{f"d40/{k}": v for k, v in d40.items()}}.items()
       if v["initial_state"] == d40["serial_conf_g0_cap14"]["initial_state"]
       and v["initial_observation"] != d40["serial_conf_g0_cap14"]["initial_observation"]]
res["reset_pixel_mismatch_with_equal_state"] = pix
parts = [f"d40 액션 해시 {len(res['trace_groups']['ditpa_d40'])}종 / {len(d40)}회, dense {len(res['trace_groups']['dense'])}종 / "
         f"{len(dense)}회(같은 GPU0, 직렬 재실행 포함). 성공 여부는 모두 같다"
         if len({v['success'] for v in list(d40.values()) + list(dense.values())}) == 1 else "성공 여부가 다른 실행이 있다"]
if pix:
    parts.append(f"리셋 직후 물리 상태 해시는 같은데 렌더링 이미지 해시가 다른 실행 {len(pix)}회({', '.join(pix)})")
div = [v for c in res["per_call_divergence"].values() for v in c.values() if v["call"] is not None]
if div:
    obs_first = sum(v["differs_first"].startswith("observation") for v in div)
    calls = sorted({v["call"] for v in div})
    parts.append(f"호출별 해시를 남긴 실행끼리 비교한 {len(div)}쌍 중 {obs_first}쌍은 환경 관측(이미지·상태)이 먼저, "
                 f"{len(div) - obs_first}쌍은 같은 관측에서 액션이 먼저 달라졌다. 처음 달라진 호출 번호: "
                 f"{', '.join(map(str, calls))}(0부터, 그 이전 호출의 관측·액션은 모두 같음)")
done = all(f"serial_rep_{r}_cap14" in d40 for r in "abc")
parts.append("결론(추정): 직렬·병렬 차이가 아니라 같은 실행 조건에서도 생기는 실행 간 비결정성이다"
             if done else "호출별 해시 재실행 진행 중")
res["summary"] = ". ".join(parts) + "."
out = HERE / "results/pi-libero/conformance_probe.json"
out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(res["summary"])
print(json.dumps(res["per_call_divergence"], indent=1, ensure_ascii=False))
