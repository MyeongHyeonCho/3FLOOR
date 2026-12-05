import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parent
for n in (5,10):
    spec=json.loads((root/'maps'/f'M40_N{n}.json').read_text())
    cells=set(map(tuple,spec['cells']))
    with (root/'maps'/f'M40_N{n}_steps_layers.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step_zero_indexed','layer_zero_indexed','reuse_attention','reuse_mlp'])
        for step in range(n):
            for layer in range(36):
                writer.writerow([step,layer,int((step,layer*2) in cells),int((step,layer*2+1) in cells)])
    counts={s:[sum((s,b) in cells for b in range(i,72,2)) for i in [0,1]] for s in range(n)}
    print(n,counts)
