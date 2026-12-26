"""Check inherited CSV data and emit the four newly evaluated conditions."""
import csv
import json
import os
from pathlib import Path

out = Path(os.environ["TH_OUT"])
baseline = Path((out / "provenance/baseline-run.txt").read_text().strip())
arms = json.loads((out / "round2-schedule.json").read_text())
round2 = {(row["pair"], row["condition"]) for row in arms}

def read_csv(root, name):
    with (root / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))

for name, count, added_count in (
    ("summary.csv", 22, 4),
    ("paired_task_latency.csv", 528, 96),
    ("component_by_step.csv", 100, 18),
):
    rows = read_csv(out, name)
    inherited, added = [], []
    for row in rows:
        target = added if (row["pair"], row["condition"]) in round2 else inherited
        target.append(row)
    if len(rows) != count or len(added) != added_count or inherited != read_csv(baseline, name):
        raise RuntimeError(f"Baseline rows or round2 counts differ in {name}")
    if name == "summary.csv":
        target = out / "summary_round2.csv"
        temporary = target.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(added[0]))
            writer.writeheader()
            writer.writerows(added)
        temporary.replace(target)
print("Verified unchanged baseline CSV rows and 96 new matched samples per stage.")
