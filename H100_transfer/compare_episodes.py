"""Compare conditions only on matching completed episode IDs, with exact paired tests."""
import csv
import json
import math
from pathlib import Path
from progress import ROOT,L,R,X,TASKS,LIB_EP,LIB,CASA,XR,lines,read

def exact(n1,n2):
    n=n1+n2
    if not n:return 1.0
    return min(1.0,2*sum(math.comb(n,k) for k in range(min(n1,n2)+1))/2**n)

def pair(a,b):
    common=sorted(set(a)&set(b))
    lost=sum(a[k] and not b[k] for k in common)
    gained=sum(b[k] and not a[k] for k in common)
    return (len(common),sum(a[k] for k in common),sum(b[k] for k in common),lost,gained,exact(lost,gained) if common else None)

def records():
    sets={'groot-libero':{k:{} for k in LIB},'groot-kitchen':{k:{} for k in CASA},'xiaomi-kitchen':{k:{} for k in XR}}
    for name in LIB:
        for path in (L/'results/libero'/name).glob('*/episodes.jsonl'):
            for row in lines(path):
                key=(row['suite'],row['task'],row['init'])
                assert row['config']==name and key in LIB_EP and key not in sets['groot-libero'][name]
                assert row['seed']==(1000 if key[0]=='libero_spatial' else 5000)+100*key[1]+key[2]
                sets['groot-libero'][name][key]=row['success']
    for family in ('groot-kitchen','xiaomi-kitchen'):
        hashes={}
        rows=lines(R/'results/episodes.jsonl') if family=='groot-kitchen' else (read(p) for m in XR for p in (X/'runs/eval'/m).glob('*.json'))
        for row in rows:
            name=row['condition'] if family.startswith('groot') else row['mode']
            key=(row['task'],row['seed'])
            assert row['task'] in TASKS and key not in sets[family][name]
            initial=row['initial_state_sha256']
            assert hashes.setdefault(key,initial)==initial
            sets[family][name][key]=row['success']
    return sets

def main():
    sets=records()
    specs={'groot-libero':{'base10':['M_40','S6','U_r4','M_60','S4'],'S6':['M_40']},
           'groot-kitchen':{'base10':['S6','M_40'],'S6':['M_40'],'native4':['S2','N4_native_M_40'],'S2':['N4_native_M_40']},
           'xiaomi-kitchen':{'S10':['S6','M40_N10'],'S6':['M40_N10'],'S5':['S3','M40_N5'],'S3':['M40_N5']}}
    with (ROOT/'paired_results.csv').open('w',newline='') as fh:
        writer=csv.writer(fh)
        writer.writerow(['benchmark','reference','condition','paired_episodes','reference_success','condition_success','lost','gained','mcnemar_exact_p'])
        for name, comparisons in specs.items():
            for ref, cases in comparisons.items():
                for case in cases:
                    writer.writerow((name,ref,case,*pair(sets[name][ref],sets[name][case])))
if __name__=='__main__':
    main()
