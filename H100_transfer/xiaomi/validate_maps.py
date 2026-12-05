"""Validate maps on calibration-trajectory frames held out of selection, with paired fixed noise."""
import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent


def predict(c, mode, example):
    c.send((mode, example))
    (shape, buf), latency = c.recv()
    actions = np.frombuffer(buf, np.float32).reshape(shape)
    return actions[..., :7], latency


def main():
    defs=[json.loads((ROOT/'maps'/f'M40_N{n}.json').read_text()) for n in [5,10]]
    for spec in defs:
        cs=spec['cells']
        assert len(cs)==len(set(map(tuple,cs)))
        assert all(1<=k<spec['steps']-1 and 0<=b<72 for k,b in cs)
        assert all(not set([(k,b),(k+1,b),(k+2,b)]).issubset(set(map(tuple,cs)))
                   for k,b in cs)
    fit={name for d in defs for name in d['calibration_calls']}
    files=[p for p in sorted((ROOT/'runs/calibration_inputs').glob('*.pt')) if p.name not in fit]
    assert len(files)>=5
    cases=[]
    with Client(str(ROOT/'run_socket/model'), family='AF_UNIX') as c:
        for p in files:
            data=torch.load(p,weights_only=True,map_location='cpu')
            values={k:(v.float().numpy() if v.is_floating_point() else v.numpy())
                    if isinstance(v,torch.Tensor) else v for k,v in data.items()}
            record={'file':p.name}
            for n, step_control in ((5,3),(10,6)):
                y, _ = predict(c,f'S{n}',values)
                y_again,_ = predict(c,f'S{n}',values)
                assert np.array_equal(y,y_again)
                for mode in (f'S{step_control}', f'M40_N{n}'):
                    candidate, latency=predict(c,mode,values)
                    record[mode]=float(np.mean((candidate-y)**2))
            cases.append(record)
    result={'heldout':'excluded fifth query for each of five seed-100 calibration trajectories',
            'normalized_action_coordinates':7,'cases':cases,
            'mean_mse':{k:sum(r[k] for r in cases)/len(cases) for k in cases[0] if k!='file'}}
    (ROOT/'maps/heldout_replay.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['mean_mse'])


if __name__=='__main__':
    main()
