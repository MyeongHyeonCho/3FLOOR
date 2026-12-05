import csv
import itertools
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
official=json.loads((ROOT/'upstream/eval_robocasa/eval_logs/merged_results.json').read_text())
tasks=[r['task_name'] for r in official['individual_results']]
modes=('S5','S3','M40_N5','S10','S6','M40_N10')
records={}
for mode in modes:
    for path in (ROOT/'runs/eval'/mode).glob('*.json'):
        d=json.loads(path.read_text())
        if d['task'] not in tasks or d['seed'] != 0 or d['mode']!=mode:
            raise ValueError(path)
        records[mode,d['task']]=d

def mean(xs):
    return sum(xs)/len(xs) if xs else None

out={'measurements':{},'paired':{},'official':official['summary']}
for mode in modes:
    rows=[records[mode,t] for t in tasks if (mode,t) in records]
    out['measurements'][mode]={
        'successes':sum(d['success'] for d in rows),'episodes':len(rows),
        'mean_success':mean([d['success'] for d in rows]),
        'total_steps':sum(d['steps'] for d in rows),'total_calls':sum(d['calls'] for d in rows)}
for b, vs in [('S5',('S3','M40_N5')),('S10',('S6','M40_N10'))]:
    for v in vs:
        both=[t for t in tasks if (b,t) in records and (v,t) in records]
        diffs=[]
        mismatches=[]
        for t in both:
            r, alt=records[b,t],records[v,t]
            for k in ('initial_state_sha256','initial_rgb_state_sha256','instruction'):
                if r[k]!=alt[k]:
                    mismatches.append([t,k])
            diffs.append(int(alt['success'])-int(r['success']))
        out['paired'][v]={'base':b,'paired_tasks':len(both),'mean_change':mean(diffs),
                          'gains':diffs.count(1),'losses':diffs.count(-1),
                          'gained_tasks':[t for t,d in zip(both,diffs) if d==1],
                          'lost_tasks':[t for t,d in zip(both,diffs) if d==-1],
                          'initial_mismatches':mismatches}
summary=ROOT/'results'
summary.mkdir(exist_ok=True)
(summary/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
with (summary/'paired_24tasks.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['task','seed', *modes])
    for t in tasks:
        w.writerow([t,0,*[int(records[m,t]['success']) if (m,t) in records else '' for m in modes]])
print({m:(v['successes'],v['episodes']) for m,v in out['measurements'].items()})
print({m:v['initial_mismatches'] for m,v in out['paired'].items() if v['initial_mismatches']})
