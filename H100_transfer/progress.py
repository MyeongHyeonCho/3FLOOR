#!/usr/bin/env python3
"""Read-only live view. Run with --watch to refresh until all scheduled work finishes."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parent
L=ROOT/'groot/n16'
R=ROOT/'groot16-robocasa'
X=ROOT/'xiaomi'
FIG=ROOT/'figures'
LIB=('base10','M_40','S6','S4','U_r4','M_60')
CASA=('base10','S6','M_40','native4','S2','N4_native_M_40')
XR=('S10','S6','M40_N10','S5','S3','M40_N5')
TASKS=set(json.loads((ROOT/'robocasa24.json').read_text())['task_horizons_Xiaomi'])
LIB_EP={(s,t,i) for s,tasks,n in [('libero_spatial',range(10),10),('libero_10',(0,8,9),20)] for t in tasks for i in range(n)}

def read(p,default=None):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return default

def lines(p):
    try:data=p.read_bytes()
    except FileNotFoundError:return
    for line in data.splitlines(keepends=True):
        if not line.endswith(b'\n'):continue
        yield json.loads(line)

def state(p):
    try:return p.read_text().strip().replace('\n',' ') or '대기'
    except FileNotFoundError:return '대기'

def sensor(p,steps):
    # A persisted intervention on a batch contributes one completed cell per observation.
    count=0
    for f in (p/'sensitivity').glob(f'N{steps}_*.json'):
        obj=read(f,{})
        count+=sum(len(v) for v in obj.get('rows',{}).values())
    return count

def rollouts(names, counts, denom):
    return '  '.join(f'{name} {len(counts.get(name,()))}/{denom}' for name in names)

def unit(name):
    r=subprocess.run(['systemctl','--user','show','--property=ActiveState,Result','--value',name],capture_output=True,text=True)
    return '/'.join(r.stdout.split()) or 'unavailable'

def ratio(n,d):return f'{n:,}/{d:,} ({100*n/d:.1f}%)'

def brief_counts():
    completed=[]
    for root,modes,n_tasks in ((L,LIB,13),(R,CASA,24),(X,XR,24)):
        data=read(root/'results/latency_brief.json',{}).get('conditions',{})
        count=0
        for name in modes:
            samples=data.get(name,{}).get('samples',[])
            per_task=Counter(s['task'] for s in samples)
            if len(per_task)==n_tasks and set(per_task.values())=={2}:
                count+=1
        completed.append(count)
    return completed

def show(primary_only=False):
    l={m:{} for m in LIB};r={m:{} for m in CASA};x={m:{} for m in XR}
    for name in LIB:
        for f in (L/'results/libero'/name).glob('*/episodes.jsonl'):
            for row in lines(f):
                key=(row['suite'],row['task'],row['init'])
                if key in LIB_EP and row['config']==name and type(row['success']) is bool:l[name][key]=row['success']
    for row in lines(R/'results/episodes.jsonl'):
        if row['condition'] in r and row['task'] in TASKS and row['seed']==0 and type(row['success']) is bool:r[row['condition']][row['task']]=row['success']
    for name in XR:
        for f in (X/'runs/eval'/name).glob('*.json'):
            row=read(f,{})
            if row.get('task') in TASKS and row.get('seed')==0 and row.get('mode')==name and type(row.get('success')) is bool:x[name][row['task']]=row['success']
    counts=sum(len(s) for s in [*l.values(),*r.values(),*x.values()])
    total=len(LIB)*160+(len(CASA)+len(XR))*24
    print(datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S KST'), ' |  폐루프 완료', ratio(counts,total))
    print('계획 6×160 LIBERO + 6×24 GR00T Kitchen + 6×24 Xiaomi Kitchen. 종료된 성공·실패 모두 집계.')
    def pair(p):return 'PNG+PDF' if all(p.with_suffix(ext).is_file() for ext in ('.png','.pdf')) else '대기'
    print('\nGR00T N1.6 · LIBERO')
    print('  수집',len(list((L/'observations').glob('*/complete.json'))),'/ 35    N10 민감도',ratio(sensor(L/'results/calibration',10),20*9*32*2),'   M40 그림',pair(FIG/'groot16_libero_M40'))
    print(' ',rollouts(LIB,l,160))
    print(' ',state(L/'results/queue_state'))
    print('\nGR00T N1.6 · RoboCasa Kitchen')
    print('  보정/검증 관측',len(list((R/'observations/calibration').glob('*.npz'))),'/20,',len(list((R/'observations/heldout').glob('*.npz'))),'/24    N10 민감도',ratio(sensor(R/'results/calibration',10),20*9*32*2),'   M40 그림',pair(FIG/'groot16_robocasa_M40'))
    print(' ',rollouts(CASA,r,24))
    print(' ',state(R/'results/queue_state'))
    print('\nXiaomi-Robotics-1 · RoboCasa Kitchen')
    print('  N10 민감도',ratio(min(len(list((X/'maps/units').glob('10_*.npz'))),20)*8*36*2,20*8*36*2),'   M40 그림',pair(FIG/'xiaomi_robocasa_M40'))
    print(' ',rollouts(XR,x,24))
    offline=L/'results/calibration/offline_test_summary.json'
    metrics=read(offline,{})
    offline_ready=metrics.get('N4_native_M_40',{}).get('calls')==140 and (L/'results/calibration/maps/N4_native_M_40.json').is_file()
    held=read(R/'results/heldout.json',[])
    held_done=len({(z['task'],z['condition']) for z in held if z['task'] in TASKS and z['condition'] in CASA})
    xr_held=read(X/'maps/heldout_replay.json',{}).get('cases',[])
    xr_held_done=sum(all(k in row for k in ('S6','M40_N10','S3','M40_N5')) for row in xr_held)
    print('\n후속 검증  |  LIBERO offline', '완료' if offline_ready else '진행 전/진행 중', ' |  GR00T Kitchen held-out',str(held_done)+'/144', ' |  Xiaomi held-out',str(xr_held_done)+'/5')
    print('기본 step 민감도  |  GR00T LIBERO',ratio(sensor(L/'results/calibration',4),20*3*32*2),' |  GR00T Kitchen',ratio(sensor(R/'results/calibration',4),20*3*32*2))
    names=['threefloor-groot16-libero-calibration','threefloor-groot16-libero-sweep','threefloor-groot16-libero-offline','threefloor-groot16-robocasa']
    services=[unit(n) for n in names]
    print('서비스 [LIBERO 보정/롤아웃/오프라인, Kitchen]  ', '  '.join(services))
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True,timeout=5)
        print('GPU',gpu.strip())
    except (OSError,subprocess.SubprocessError):pass
    failed=any('failed' in s or 'exit-code' in s for s in services)
    if failed:print('오류가 기록된 서비스가 있습니다. 로그를 확인하세요.')
    done=counts==total and offline_ready and held_done==144 and xr_held_done==5 and all(pair(FIG/f)=='PNG+PDF' for f in ('groot16_libero_M40','groot16_robocasa_M40','xiaomi_robocasa_M40'))
    timed_lib,timed_casa,timed_xr=brief_counts()
    print(f'전용 GPU 지연시간 (태스크·조건당 추론 2회)  |  LIBERO {timed_lib}/6  |  GR00T Kitchen {timed_casa}/6  |  Xiaomi Kitchen {timed_xr}/6')
    if not primary_only: done=done and (timed_lib,timed_casa,timed_xr)==(6,6,6)
    if done: print('완료 · 예정된 실험 결과를 확인했습니다.')
    return done

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--interval',type=int,default=10)
    p.add_argument('--check-primary',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.check_primary: sys.exit(0 if show(primary_only=True) else 1)
    try:
        while True:
            if args.watch and sys.stdout.isatty():print('\033[2J\033[H',end='')
            done=show()
            if done or not args.watch:break
            sys.stdout.flush()
            time.sleep(max(1,args.interval))
    except KeyboardInterrupt:pass
