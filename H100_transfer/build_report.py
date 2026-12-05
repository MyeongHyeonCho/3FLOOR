#!/usr/bin/env python3
"""Build a point-in-time, atomically replaced Korean report from experiment records."""
import fcntl
import json
import math
import os
from datetime import datetime
from pathlib import Path
import statistics
import tempfile
from zoneinfo import ZoneInfo

from compare_episodes import pair, records
from progress import CASA, FIG, L, LIB, LIB_EP, R, ROOT, TASKS, X, XR, lines

EXPERIMENTS = {
    'groot-libero': ('GR00T N1.6 · LIBERO', LIB, len(LIB_EP), L, 'groot16_libero_M40'),
    'groot-kitchen': ('GR00T N1.6 · Kitchen', CASA, len(TASKS), R, 'groot16_robocasa_M40'),
    'xiaomi-kitchen': ('Xiaomi-Robotics-1 · Kitchen', XR, len(TASKS), X, 'xiaomi_robocasa_M40'),
}
PAIRS = {
    'groot-libero': [('base10', v) for v in ('M_40','S6','S4','U_r4','M_60')] + [('S6','M_40')],
    'groot-kitchen': [('base10','M_40'),('base10','S6'),('S6','M_40'),
                      ('native4','N4_native_M_40'),('native4','S2'),('S2','N4_native_M_40')],
    'xiaomi-kitchen': [('S10','M40_N10'),('S10','S6'),('S6','M40_N10'),
                       ('S5','M40_N5'),('S5','S3'),('S3','M40_N5')],
}
PI = ROOT/'source/3FLOOR'


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def link(path, label):
    return f'[{label}]({path.relative_to(ROOT).as_posix()})'


def rate(n, d):
    return f'{n}/{d} ({100*n/d:.2f}%)' if d else '대기'


def pct(frac):
    return f'{frac*100:.2f}%'


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(map(str,row)) + ' |' for row in rows]]


def pi_episodes(mode):
    return {(r['suite'],r['task'],r['init']):r['success']
            for r in lines(PI/'results/stage3'/mode/'episodes.jsonl')}


def figure_links(stem):
    p=FIG/stem
    return ' · '.join(link(p.with_suffix(ext), name) for ext,name in
                      [('.png','그림'),('.pdf','PDF'),('.csv','셀 CSV')] if p.with_suffix(ext).is_file()) or '생성 중'


def map_data(root, mode):
    return read(root/'maps'/f'{mode}.json') if root==X else read(root/'results/calibration/maps'/f'{mode}.json')


def describe_map(d):
    n=int(d['steps'])
    if 'cells' in d:
        cells=[(k,b//2,b%2) for k,b in d['cells']]
        costs=[d['mean_branch_mac'] for _ in range(36)]
        mac=d['mean_step_mac']
        frac=d['saved_expert_mac']
    else:
        cells=[(k,l,{'attn':0,'mlp':1}[name]) for k,l,name in d['plan']]
        costs=d['mean_branch_macs']
        mac=d['mean_dense_step_macs']
        frac=d['saved_within_schedule']
    if len(cells)!=len(set(cells)) or any(not (0<k<n-1 and 0<=l<len(costs)) for k,l,b in cells):
        raise ValueError(f'Invalid M40 coordinates for N={n}')
    measured=sum(costs[l][b] for k,l,b in cells)/(n*mac)
    if not math.isclose(measured,frac,rel_tol=1e-7,abs_tol=1e-9):
        raise ValueError(f'M40 cell MAC sum disagrees with reported denominator for N={n}')
    n_attn=sum(b==0 for _,_,b in cells)
    return mac,frac,n_attn,len(cells)-n_attn


def records_status(sets):
    for family,cond in sets.items():
        for name, data in cond.items():
            if any(type(v) is not bool for v in data.values()):
                raise ValueError(f'Invalid success flag in {family}/{name}')
            if family.endswith('-kitchen') and any(seed!=0 for _,seed in data):
                raise ValueError(f'Unexpected kitchen seed in {family}/{name}')


def maps_section():
    arr=['## 스텝·층별 M40 재사용 맵','',
         '이번 이식은 eager 실행에서 action expert 분기 출력의 재사용과 Euler step 축소를 비교한다. π0.5의 Thor용 time-conditioning 사전 계산, 빈 카메라 제거, 언어 padding 축소, torch.compile은 이번 세 모델·벤치마크 조합의 측정 설정에 포함되지 않았다.', '',
         '한 셀은 한 denoising 스텝의 한 층에서 attention 또는 MLP 하나를 가리킨다. 색칠한 셀에서는 그 분기가 마지막으로 계산한 출력을 사용한다. 모델·벤치마크별 고정 관측에서 단일 셀을 치환하고 최종 정규화 액션의 MSE를 측정한 뒤, 목표 expert MAC 절감률과 첫·끝 스텝 계산, 최대 2회 연속 재사용 조건을 적용했다.',
         '']
    orig=read(PI/'configs_stage3/M_40.json')
    flags=[branch for _,_,branch in orig['plan']]
    rows=[('π0.5 · LIBERO (원본)',10,18,flags.count('attn'),flags.count('mlp'),'약 19.4',
           pct(orig['saved_nominal']),figure_links('pi05_reference_M40'))]
    for _,(title,_,_,root,figure) in EXPERIMENTS.items():
        for mode,n,stem in ([('M40_N10',10,figure),('M40_N5',5,'xiaomi_robocasa_native_M40')]
                            if root==X else [('M_40',10,figure),('N4_native_M_40',4,figure.replace('_M40','_native_M40'))]):
            data=map_data(root,mode)
            if data is None:
                rows.append((title,n,36 if root==X else 32,'—','—','—','산출 대기',figure_links(stem)))
            else:
                mac,frac,na,nm=describe_map(data)
                rows.append((title,n,36 if root==X else 32,na,nm,f'{mac/1e9:.3f}',pct(frac),figure_links(stem)))
    arr+=table(['대상','기준 스텝','층','생략 attention 셀','생략 MLP 셀','전체 expert 1스텝 (G MAC)','같은 스텝 수 대비 감소','파일'],rows)
    arr+=['','MAC은 모델 구조·입력 길이에 따른 예상 곱셈-누산 수다. 표의 분모는 해당 모델의 같은 스텝 수에서 재사용 없이 계산한 expert 전체다. VLM과 시뮬레이터는 제외한다. 고정 입력·노이즈로 피팅한 맵과 스텝 수만 줄인 조건을 폐루프에서 각각 시험했다. [원본 π0.5 분석](reference.ko.md)']
    branch_notes=[]
    for family,(title,_,_,root,_) in EXPERIMENTS.items():
        d=map_data(root,'M40_N10' if root==X else 'M_40')
        if d is None:
            continue
        if root==X:
            attn,mlp=d['mean_branch_mac']
            details=f'attention {attn/1e9:.4f}, MLP {mlp/1e9:.4f}'
        else:
            pairs=d['mean_branch_macs']
            attns=[row[0]/1e9 for row in pairs]
            mlps=[row[1]/1e9 for row in pairs]
            details=f'attention {min(attns):.4f}~{max(attns):.4f}, MLP {min(mlps):.4f}'
        branch_notes.append(f'{title} ({details})')
    if branch_notes:
        arr+=['','보정 입력 평균에서 한 층의 1회 분기 비용(G MAC)은 다음과 같다. ' + ', '.join(branch_notes) + '.']
    if (FIG/'M40_maps.pdf').is_file(): arr+=['','[10스텝 M40 맵 모음 PDF](figures/M40_maps.pdf)']
    return arr


def closed_loop(sets):
    arr=['## 폐루프 태스크 성공률','',
         '성공·실패가 확정된 에피소드만 분모에 넣었다. 진행 중인 조건의 현재 성공률은 완료된 태스크의 구성에 따라 달라진다. LIBERO는 Spatial 10태스크×10개 초기 상태와 LIBERO-10의 태스크 0·8·9×20개 초기 상태를 쓴다. Kitchen은 24태스크마다 시드 0을 한 번 실행한다.','']
    rows=[]
    for fam,(title,names,target,root,_) in EXPERIMENTS.items():
        for name in names:
            rs=sets[fam][name]
            suites=[]
            if fam=='groot-libero':
                for suite in ['libero_spatial','libero_10']:
                    vals=[v for key,v in rs.items() if key[0]==suite]
                    suites.append(f'{sum(vals)}/{len(vals)}')
            rows.append((title,name,f'{len(rs)}/{target}',rate(sum(rs.values()),len(rs)),
                         ' · '.join(suites) if suites else '—'))
    arr+=table(['모델·환경','조건','완료/계획','성공/완료 (성공률)','Spatial · LIBERO-10 성공/완료'],rows)
    arr+=['','### 동일 에피소드에서 바뀐 결과','',
          '비교할 두 조건에서 모두 끝난 에피소드만 짝지었다. 성공 전환은 기준 실패→비교 성공, 실패 전환은 기준 성공→비교 실패다. p는 불일치 쌍의 양측 exact McNemar 원값이다. 예정 에피소드를 모두 마친 비교에서만 p를 표시하며 이 표의 다중 비교에는 보정하지 않았다.','']
    rows=[]
    for fam,(title,_,target,_,_) in EXPERIMENTS.items():
        for base,mode in PAIRS[fam]:
            n,a,b,lost,gain,p=pair(sets[fam][base],sets[fam][mode])
            if not n:
                continue
            rows.append((title,f'{base} → {mode}',f'{n}/{target}',f'{a} → {b}',f'{100*(b-a)/n:+.2f}',
                         gain,lost,f'{p:.4g}' if n==target else '진행 중'))
    arr+=table(['대상','기준 → 비교','쌍/계획','성공 건수','차이 (%p)','성공 전환','실패 전환','p'],rows)
    x_summary=read(X/'results/summary.json')
    if x_summary and all(v.get('paired_tasks')==24 for v in x_summary['paired'].values()):
        mismatches=[k for rec in x_summary['paired'].values() for _,k in rec['initial_mismatches']]
        arr+=['',f"Xiaomi의 기준·변형 96쌍에서 물리 초기 상태 불일치 {mismatches.count('initial_state_sha256')}건, 지시문 불일치 {mismatches.count('instruction')}건, 원시 RGB·proprio 결합 해시 불일치 {mismatches.count('initial_rgb_state_sha256')}건이었다. OpenSingleDoor 재설정 감사에서 물리 상태와 scene XML이 같아도 렌더링의 일부 8비트 채널 값이 최대 1만큼 달랐다. [재설정 감사](xiaomi/reset_audit/summary.json)"]
    gr_audit=read(R/'results/audit.json')
    if gr_audit:
        mismatched=gr_audit['rgb_mismatch_tasks_vs_denoising_baseline']['M_40']
        arr+=['',f"GR00T Kitchen의 6개 조건에서 초기 물리 상태 해시와 지시문은 태스크별로 일치했다. base10과 M40은 {24-len(mismatched)}/24개 태스크에서 초기 RGB 해시까지 일치했다. 나머지 {len(mismatched)}개 태스크에서는 초기 렌더링 바이트에 차이가 있었다. [에피소드·재사용 횟수 검증](groot16-robocasa/results/audit.json)"]
    kitchen_base={r['task']:r for r in lines(R/'results/episodes.jsonl') if r['condition']=='base10' and r['seed']==0}
    xr_base={r['task']:r for p in (X/'runs/eval/S10').glob('*.json') if (r:=read(p)) and r['seed']==0}
    both=set(kitchen_base)&set(xr_base)
    if both:
        physical=sum(kitchen_base[t]['initial_state_sha256']==xr_base[t]['initial_state_sha256'] for t in both)
        lang=sum(kitchen_base[t]['instruction']==xr_base[t]['instruction'] for t in both)
        arr+=['',f'두 Kitchen 모델의 10스텝 기준선이 끝난 공통 태스크 {len(both)}개 중 초기 물리 상태 해시 일치 {physical}개, 언어 지시 일치 {lang}개다. GR00T는 추론당 최대 8개 액션을 실행하고 호출별 고정 노이즈를 사용한다. Xiaomi는 최대 10개 액션과 모델 노이즈 시드 42를 사용한다. 동일 태스크에서 정책별 관측 표현과 행동 주기가 다르므로 최적화 효과를 판단할 때 모델 내부의 짝 비교를 우선한다. [GR00T Kitchen 실행](groot16-robocasa/run.py) · [Xiaomi Kitchen 실행](xiaomi/run_sim.py)']
    arr+=['','[짝 비교 코드](compare_episodes.py) · [GR00T LIBERO 에피소드](groot/n16/results/libero/) · [GR00T Kitchen 에피소드](groot16-robocasa/results/episodes.jsonl) · [Xiaomi 태스크별 결과](xiaomi/results/paired_24tasks.csv)']
    return arr


def offline_section():
    arr=['## 고정 관측에서의 액션 오차','',
         '같은 모델·관측·노이즈에서 변형과 기준의 최종 정규화 액션 청크를 비교했다. GR00T LIBERO는 16×7, GR00T Kitchen은 16×12, Xiaomi Kitchen은 10×7 좌표다. 단위와 샘플 구성이 달라 모델 간 MSE의 절댓값은 직접 비교하기 어렵다.','']
    rows=[]
    ldata=read(L/'results/calibration/offline_test_summary.json') or {}
    for mode,ref,which in [('S6','base10','mean'),('M_40','base10','mean'),('S4','base10','mean'),
                            ('U_r4','base10','mean'),('M_60','base10','mean'),('S2','native4','vs_native_mean'),
                            ('N4_native_M_40','native4','vs_native_mean')]:
        row=ldata.get(mode)
        if row:
            other='median' if which=='mean' else 'vs_native_median'
            rows.append(('GR00T · LIBERO',ref,mode,row['calls'],f"{row[which]:.6g}",f"{row[other]:.6g}"))
    if not ldata: rows.append(('GR00T · LIBERO','base10 / native4','집계 중','—','—','—'))
    raw=read(R/'results/heldout.json') or []
    if len({(r['task'],r['condition']) for r in raw})!=len(raw) or any(r['task'] not in TASKS for r in raw):
        raise ValueError('Duplicate or unknown GR00T Kitchen held-out observation')
    for mode,ref,key in [('S6','base10','mse_vs_10'),('M_40','base10','mse_vs_10'),
                         ('S2','native4','mse_vs_native4'),('N4_native_M_40','native4','mse_vs_native4')]:
        vals={row['task']:row[key] for row in raw if row['condition']==mode}
        rows.append(('GR00T · Kitchen',ref,mode,len(vals),f'{statistics.mean(vals.values()):.6g}' if vals else '—',
                     f'{statistics.median(vals.values()):.6g}' if vals else '—'))
    xr=read(X/'maps/heldout_replay.json') or {'cases':[]}
    for mode,ref in [('S6','S10'),('M40_N10','S10'),('S3','S5'),('M40_N5','S5')]:
        vals=[r[mode] for r in xr['cases'] if mode in r]
        rows.append(('Xiaomi · Kitchen',ref,mode,len(vals),f'{statistics.mean(vals):.6g}' if vals else '—',
                     f'{statistics.median(vals):.6g}' if vals else '—'))
    arr+=table(['대상','기준','비교','검증 관측 수','평균 MSE','중앙값 MSE'],rows)
    m40=ldata.get('M_40')
    if m40 and m40.get('reference')=='S6':
        lower=round(m40['fraction_lower']*m40['calls'])
        arr+=['',f"GR00T LIBERO의 M40은 {m40['calls']}개 검증 호출 중 {lower}개에서 S6보다 기준 액션에 가까웠다. M40 오차 합계의 {100*m40['top5pct_share']:.1f}%가 상위 5% 호출에 집중돼 평균 MSE는 S6보다 컸다. [호출별 결과 집계](groot/n16/results/calibration/offline_test_summary.json)"]
    arr+=['','- GR00T LIBERO는 기준 롤아웃 35개에서 train/test 호출을 나눈다. 맵은 suite별 10개씩 총 20개 train 호출로 피팅하고, test 140개 호출을 따로 집계한다. 같은 에피소드의 서로 다른 시점이 양쪽에 들어갈 수 있다. [호출 목록](groot/n16/results/calibration/split.json)',
          '- GR00T Kitchen은 시드 100의 20개 태스크 초기 관측으로 피팅하고 시드 101의 24개 태스크 초기 관측으로 검증한다. [샘플러](groot16-robocasa/sim_worker.py) · [검증 원자료](groot16-robocasa/results/heldout.json)',
          '- Xiaomi Kitchen은 시드 100의 5개 태스크 롤아웃에서 4개 호출씩 피팅하고, 같은 궤적에서 제외한 호출 하나씩을 검증에 사용했다. 검증 분모는 5개 프레임이다. [검증 원자료](xiaomi/maps/heldout_replay.json)']
    return arr


def latency_section():
    arr=['## RTX 5090 지연 시간','',
         '실제 저장 관측을 사용해 태스크·비교 조건당 두 번씩 추론했다. 측정을 위해 시뮬레이터를 다시 돌린 횟수는 0회다. 매 측정은 배치 1에서 GPU 동기화로 끝냈다. 표는 한 조건의 모든 태스크 호출을 합친 중앙값이다.','']
    rows=[]
    for title,modes,denominator,root,_ in EXPERIMENTS.values():
        path=root/'results/latency_brief.json'
        data=(read(path) or {}).get('conditions',{})
        medians={}
        for mode in modes:
            samples=data.get(mode,{}).get('samples',[])
            tasks={}
            for row in samples:
                tasks[row['task']]=tasks.get(row['task'],0)+1
            n_tasks=13 if root==L else denominator
            if len(tasks)!=n_tasks or set(tasks.values())!={2}:
                continue
            wall=statistics.median(row['policy_ms'] for row in samples)
            experts=[row.get('expert_ms') for row in samples]
            expert=statistics.median(experts) if all(v is not None for v in experts) else None
            medians[mode]=(expert,wall,len(samples))
        for mode,(expert,wall,n) in medians.items():
            ref='S10' if root==X else 'base10'
            if root==X and mode in ('S5','S3','M40_N5'):
                ref='S5'
            if root==R and mode in ('native4','S2','N4_native_M_40'):
                ref='native4'
            base=medians.get(ref)
            speed=f'{base[1]/wall:.2f}×' if base else '대기'
            rows.append((title,mode,n,f'{expert:.2f}' if expert is not None else '—',f'{wall:.2f}',ref,speed))
    if rows:
        arr+=table(['모델·벤치마크','조건','측정 호출 수','expert 중앙값 (ms)','모델 호출 중앙값 (ms)','시간 기준','모델 호출 배속'],rows)
    if len(rows)<18:
        arr+=['',f'지연 시간 측정은 {len(rows)}/18개 비교 조건까지 집계됐다.']
    arr+=['','LIBERO 13태스크는 조건당 26회, Kitchen 24태스크는 모델·조건당 48회다. 워밍업은 조건당 한 번이며 집계에서 뺐다. GR00T는 관측 입력부터 액션 반환까지, Xiaomi는 카메라 crop·processor·장치 전송·모델·액션 디코딩까지 측정했다. expert는 같은 호출 안에서 GPU 이벤트로 측정했다. 속도 변화는 같은 모델·벤치마크 안에서 비교했다.',
          '','[GR00T LIBERO 원자료](groot/n16/results/latency_brief.json) · [GR00T Kitchen 원자료](groot16-robocasa/results/latency_brief.json) · [Xiaomi Kitchen 원자료](xiaomi/results/latency_brief.json)']
    return arr


def build():
    sets=records()
    records_status(sets)
    now=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S KST')
    total=sum(n*len(names) for _,names,n,_,_ in EXPERIMENTS.values())
    done=sum(len(x) for s in sets.values() for x in s.values())
    arr=['# 3FLOOR M40 재사용 맵과 로봇 정책 평가','',
         f'**{now} 집계.** 새로 실행한 폐루프 에피소드 {done:,}/{total:,}개가 끝났다. 각 성공률의 분모는 해당 조건에서 완료한 에피소드 수다. GR00T는 사용자가 최종 선택한 N1.6을 사용했다. [체크포인트와 버전별 검토](checkpoint-sources.ko.md)',
         '','| 10스텝 M40 비교 | 기준 성공 | M40 성공 | 완료된 공통 에피소드 | Δ 성공 (%p) |',
         '|---|---:|---:|---:|---:|']
    pbase,pmap=pi_episodes('base10'),pi_episodes('M_40')
    n,a,b,*_=pair(pbase,pmap)
    arr.append(f'| π0.5 · LIBERO (원본 로그) | {rate(a,n)} | {rate(b,n)} | {n}/160 | {100*(b-a)/n:+.2f} |')
    for fam,(title,_,denom,*_) in EXPERIMENTS.items():
        base,mode=('S10','M40_N10') if fam=='xiaomi-kitchen' else ('base10','M_40')
        n,a,b,*_=pair(sets[fam][base],sets[fam][mode])
        delta=f'{100*(b-a)/n:+.2f}' if n else '—'
        arr.append(f'| {title} (이번 실행) | {rate(a,n)} | {rate(b,n)} | {n}/{denom} | {delta} |')
    for fam,(title,_,denom,root,_) in EXPERIMENTS.items():
        base='S10' if root==X else 'base10'
        opt='M40_N10' if root==X else 'M_40'
        shared=set(sets[fam][base])&set(sets[fam]['S6'])&set(sets[fam][opt])
        if len(shared)==denom:
            a,b,c=[sum(sets[fam][cond][key] for key in shared) for cond in (base,'S6',opt)]
            arr+=['',f'**{title}**의 같은 {denom}개 에피소드에서 성공 건수는 {base} {a}회, S6 {b}회, M40 {c}회였다. M40의 성공률 차이는 {base} 대비 {100*(c-a)/denom:+.2f}%p, S6 대비 {100*(c-b)/denom:+.2f}%p다.']
    arr+=['','원본 π0.5 기록에서는 M40의 nominal expert MAC이 40.05% 줄었다. Thor 지연 시간 결과는 원본 커밋에 없다. 원본의 성공률 변화는 160개 짝에서 8개 성공 전환과 1개 실패 전환이었고, 15개 비교를 Holm 보정한 p는 0.54688이었다. [원본 파일 검증·분석](reference.ko.md) · [원본 커밋](https://github.com/MyeongHyeonCho/3FLOOR/tree/a7c4c4a1ca42c7b293cebc50acc07dbcefba9186)',
          '','GR00T LIBERO는 원본의 태스크·초기 상태·시드·horizon·10-action 재계획을 맞췄다. 3FLOOR가 참조하는 과거 `run_rollouts.py`는 배포본에 없어 고정 LeRobot 래퍼와 GR00T용 관측·액션 변환을 사용했다. GR00T Kitchen에는 NVIDIA 기본 체크포인트, Xiaomi Kitchen에는 공식 RoboCasa 전용 체크포인트를 사용했다. GR00T LIBERO에만 커뮤니티 파인튜닝 가중치를 사용했다. [LIBERO 구현·검증 범위](groot/n16/README.md) · [24개 Kitchen 태스크](robocasa24.json)',
          '','한 시드씩 검사한 Kitchen 성공률은 이 24가지 초기 조건의 관측값이다. NVIDIA가 공개한 GR00T N1.6 Kitchen 평균 66.22%와 Xiaomi가 공개한 1,781/2,400 (74.21%)는 게시자의 별도 평가다. [NVIDIA 공식 평가](https://github.com/NVIDIA/Isaac-GR00T/blob/n1d6/examples/robocasa/README.md) · [Xiaomi 공식 로그](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/eval_robocasa/eval_logs/merged_results.json)']
    for section in (maps_section(),closed_loop(sets),offline_section(),latency_section()):
        arr+=['',*section]
    arr+=['','## 재현 자료','',
          '- 원본 아카이브의 376개 파일, 배포 스크립트, Thor 설정 및 누락된 의존성은 별도 보고서에 기록했다. [다운로드 원본](original/) · [압축 해제본](source/3FLOOR/) · [원본 분석](reference.ko.md)',
          '- 최신 폐루프 완료 건수는 진행 스크립트로 확인할 수 있다. 이 보고서는 저장된 원자료를 다시 읽어 원자적으로 교체한다. [진행 확인](progress.py) · [보고서 갱신](build_report.py) · [Xiaomi 상세 보고](xiaomi/report.ko.md)']
    return '\n'.join(arr)+'\n'


def replace_report(destination, content):
    tmp=None
    try:
        with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=ROOT,prefix='.report-',delete=False) as f:
            tmp=Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        tmp.chmod(0o644)
        os.replace(tmp,destination)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def main():
    destination=ROOT/'report.ko.md'
    directory=os.open(ROOT,os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory,fcntl.LOCK_EX)
        replace_report(destination,build())
        os.fsync(directory)
    finally:
        os.close(directory)
    print(destination)


if __name__=='__main__':
    main()
