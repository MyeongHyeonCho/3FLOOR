import json, os
from pathlib import Path
root = Path(os.environ["TH_OUT"])
plan = json.loads((root / "plan.json").read_text())
expected = json.loads((root / "expected_eval.json").read_text())
assert set(plan) == set(expected)
for pair, jobs in expected.items():
    assert plan[pair]["eval"] == jobs and len(jobs) == 13
    assert len(plan[pair]["thresholds"]) == 11
    assert len({(job["suite"], job["task"]) for job in jobs}) == 13
    assert {job["init"] for job in jobs} == {0}
assert sum(len(plan[p]["eval"]) * (1 + len(plan[p]["thresholds"])) for p in plan) == 312
print("2 models, 12 conditions, 13 task IDs each, 312 rollouts")
