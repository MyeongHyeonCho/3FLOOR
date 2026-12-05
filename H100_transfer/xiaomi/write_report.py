from pathlib import Path
import json

root=Path(__file__).resolve().parent
summ=json.loads((root/'results/summary.json').read_text())
assert all(v['episodes']==24 for v in summ['measurements'].values())
replay=json.loads((root/'maps/heldout_replay.json').read_text())
official=summ['official']
sections=[
'# Xiaomi-Robotics-1 · RoboCasa 24',
'',
'이 실험은 RoboCasa v0.2의 24개 kitchen task를 평가했다. 각 조건에서 각 태스크의 시드 0을 한 번 실행했다. 24개 태스크를 동등하게 반영하며, 다른 시드에 대한 성공 확률 추정에는 추가 반복이 필요하다.',
'',
'| 조건 | Euler 스텝 | 성공/24 | 성공률 | 대조군 대비 성공으로 전환 | 실패로 전환 |',
'|---|---:|---:|---:|---:|---:|',
]
for mode in ['S5','S3','M40_N5','S10','S6','M40_N10']:
    data=summ['measurements'][mode]
    pair=summ['paired'].get(mode,{})
    steps=mode.split('_N')[1] if mode.startswith('M') else mode[1:]
    sections.append(f"| {mode} | {steps} | {data['successes']}/24 | {100*data['mean_success']:.1f}% | {pair.get('gains','—')} | {pair.get('losses','—')} |")
sections.append('')
for mode in ['S3','M40_N5','S6','M40_N10']:
    pair=summ['paired'][mode]
    sections.append(f"- {mode}의 성공 전환 태스크는 {', '.join(pair['gained_tasks']) or '없음'}, 실패 전환 태스크는 {', '.join(pair['lost_tasks']) or '없음'}.")
sections += [
'',
'S5는 체크포인트 기본값이다. S10은 3FLOOR 논문의 10스텝 실험과 비교하려고 추가한 기준이다. 각 M40은 같은 스텝 수의 S 조건과 비교했다. S3과 S6은 각각 S5와 S10에서 Euler 스텝 수를 40% 줄인 조건이다.',
'',
'## 재사용 맵',
'',
'캘리브레이션은 시드 100에서 S5 정책을 실제로 실행해 수집했다. PnPCounterToSink, PnPSinkToCounter, OpenDoubleDoor, TurnOnStove, CoffeeSetupMug에서 각각 첫 추론 이후 1~4번째 호출을 사용했다. 관측을 고정하고 각 N에 대해 해당 N의 전체 연산을 다시 수행했다. 내부 스텝마다 각 층의 attention 출력(출력 투영 포함) 또는 MLP 출력을 하나씩만 전 단계의 출력으로 치환하고 최종 정규화 action의 7개 좌표 MSE를 측정했다. 배치 12개 행의 각 개입을 같은 배치 크기의 대조군과 비교했고, 배치 1의 원본 denoising 경로와 재실행 경로가 정확히 같은지도 확인했다.',
'',
'목표 함수는 3FLOOR의 MAC 가중 Lagrange 승수 방식을 따른다. 각 층·분기에서 모든 허용 스텝 부분집합을 열거해 목적 함수를 정확히 최소화했다. 첫·마지막 스텝을 계산하며, 같은 분기의 연속 재사용을 두 번까지 허용한다. 적용 시 가장 최근에 실제 계산한 같은 분기의 출력을 재사용하고 현재 스텝의 gate와 residual을 적용한다.',
'',
'| 맵 | 층 수 | 개입 MSE 개수 | 생략 attention 셀 | 생략 MLP 셀 | action expert 예상 MAC 감소 |',
'|---|---:|---:|---:|---:|---:|',
]
for n in (5,10):
    d=json.loads((root/'maps'/f'M40_N{n}.json').read_text())
    cells=d['cells']
    sections.append(f"| M40_N{n} | 36 | {(n-2)*72*20:,} | {sum(b%2==0 for k,b in cells)} | {sum(b%2 for k,b in cells)} | {100*d['saved_expert_mac']:.3f}% |")
d=json.loads((root/'maps/M40_N10.json').read_text())
sections += [
'',
f"캘리브레이션 입력 평균에서 각 층 attention은 {d['mean_branch_mac'][0]:,.0f} MAC, MLP는 {d['mean_branch_mac'][1]:,.0f} MAC이었다. 전체 expert 한 스텝의 분모는 {d['mean_step_mac']:,.0f} MAC이다. Q/K/V 및 output projection, QK 및 AV 행렬곱, MLP의 세 선형층, action 입출력 및 시간 projection을 반영했다. VLM prefill과 시뮬레이터는 이 분모에서 제외했다. N=5에서는 제약상 가능한 최대 감소량이 39.841%다.",
'',
'맵의 JSON은 각 셀을 [0부터 시작하는 스텝, 2×층 번호+분기]로 표현한다. 분기는 attention이 0, MLP가 1이다. CSV는 스텝·층당 두 분기 플래그를 분리해 제공한다.',
'',
'## 별도 관측의 정규화 action 오차',
'',
'피팅에서 제외한 5개 태스크의 5번째 호출을 사용했다. 같은 롤아웃의 다른 시점에서 추출한 관측이다. 테스트한 다섯 관측 모두 동일 조건의 기준 추론을 반복했을 때 bitwise 일치했다.',
'',
'| 기준 | 스텝 축소 MSE | M40 MSE |',
'|---|---:|---:|',
f"| S5 | {replay['mean_mse']['S3']:.8f} | {replay['mean_mse']['M40_N5']:.8f} |",
f"| S10 | {replay['mean_mse']['S6']:.8f} | {replay['mean_mse']['M40_N10']:.8f} |",
'',
'## 재현 조건',
'',
'RTX 5090 32 GB, bf16, FlashAttention 2.8.3, PyTorch 2.8.0+cu128, transformers 4.57.1을 서버에 사용했다. VLM은 Flash Attention 2로 로드하고 DiT attention은 체크포인트에 구현된 PyTorch SDPA 경로를 사용했다. 시뮬레이터는 RoboCasa v0.2(756598a5), robosuite(5ce6643f), MuJoCo 3.2.6, NumPy 1.23.5다. 로컬에 보관돼 있던 RoboCasa 키친 에셋을 연결했다. 원본 평가기의 PandaOmron, split B, 다섯 layout/style 쌍, 256×256 3개 카메라, 중앙 95% crop, 고정 모델 noise seed 42, 10-action 실행, 태스크별 horizon 및 매 step의 성공 판정을 사용했다. 동영상 생성을 생략했다.',
'',
f"공식 배포 로그는 24태스크×100시드 중 {official['total_success_rollouts']:,}/{official['total_rollouts']:,} 성공({100*official['overall_success_rate']:.2f}%)이다. 위 표의 로컬 실험과 표본 수가 다르다. [공식 로그](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/eval_robocasa/eval_logs/merged_results.json) · [체크포인트](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa/tree/82b7c2210c1a39fca4a87e681cffbbed134ccde0)",
'',
f"같은 태스크의 기준 조건과 비교한 96쌍 중 물리 초기 상태 해시 불일치 {sum(x[1]=='initial_state_sha256' for d in summ['paired'].values() for x in d['initial_mismatches'])}건, 언어 지시 불일치 {sum(x[1]=='instruction' for d in summ['paired'].values() for x in d['initial_mismatches'])}건, 원시 RGB·proprio 결합 해시 불일치 {sum(x[1]=='initial_rgb_state_sha256' for d in summ['paired'].values() for x in d['initial_mismatches'])}건이었다. 별도로 OpenSingleDoor를 세 프로세스에서 같은 seed로 재설정했을 때 scene XML·에피소드 메타데이터·물리 상태·proprio는 동일했다. 첫 프로세스와 비교해 두 프로세스에서 RGB 전체 589,824개 채널 중 각각 3개와 105개가 달랐으며, 최댓값 차이는 8비트 픽셀값 1이었다. 감사 결과는 `reset_audit/summary.json`에 있다.",
'',
'태스크별 결과는 `results/paired_24tasks.csv`, 판단에 사용한 에피소드 원자료는 `runs/eval/`, 알고리즘 개입 기록은 `maps/units/`, 20개 입력의 정확한 식별자와 각 MAC 분모는 `maps/M40_N5.json` 및 `maps/M40_N10.json`에 있다.',
]
latency_file=root/'results/latency.json'
brief_file=root/'results/latency_brief.json'
if brief_file.is_file():
    from statistics import median
    import math
    results=json.loads(brief_file.read_text())
    if len(results['conditions'])!=6: raise ValueError('Brief timing is still running')
    sections+=['','## 태스크별 2회 추론 지연 시간','',
               'RTX 5090을 단독 사용해 시드 101의 24개 RoboCasa 태스크 관측마다 조건별 2회, 총 288회 측정했다. 각 조건의 워밍업 1회는 제외했다. 각 태스크의 두 반복은 같은 이미지와 로봇 상태, 정책 노이즈 시드 42를 사용했다. GR00T Kitchen에 저장된 양쪽 외부 카메라와 손목 카메라의 256×256 관측, 일곱 관절 위치, 첫 그리퍼 관절 위치를 Xiaomi의 공식 입력 처리기에 넘겼다. 추가 롤아웃은 0회다.',
               '',
               '| 조건 | 태스크 × 반복 | 정책 중앙값 (ms) | 정책 p90 (ms) | expert 중앙값 (ms) | expert p90 (ms) |',
               '|---|---:|---:|---:|---:|---:|']
    def p90(vals):
        ordered=sorted(vals); i=(len(ordered)-1)*.9; a=math.floor(i)
        return ordered[a]*(1-(i-a))+ordered[math.ceil(i)]*(i-a)
    for mode in ('S10','S6','M40_N10','S5','S3','M40_N5'):
        records=results['conditions'][mode]['samples']
        assert len(records)==48 and len({(r['task'],r['repeat']) for r in records})==48
        wall=[r['policy_ms'] for r in records]; expert=[r['expert_ms'] for r in records]
        sections.append(f"| {mode} | 24 × 2 | {median(wall):.2f} | {p90(wall):.2f} | {median(expert):.2f} | {p90(expert):.2f} |")
    sections+=['','정책 시간은 이미지 crop, 텍스트·상태 처리, GPU 전송, VLM, expert, CPU 전송, 액션 decode까지 측정한 동기화 wall time이다. Expert 시간은 같은 호출에서 첫 denoising 함수 진입과 마지막 Euler 업데이트 완료 사이의 CUDA event 시간이다. 시뮬레이터와 소켓, 디스크 읽기는 측정 범위에서 제외했다. [288개 호출 원자료](results/latency_brief.json) · [측정 코드](measure_brief.py)',
               '', '이전에는 별도 입력 5개로 조건당 40회 반복해 전처리된 GPU 입력부터의 시간을 측정했다. 입력과 시간 구간이 다른 이전 자료를 따로 보존했다. [이전 측정](results/latency.json)']
elif latency_file.is_file():
    lin=json.loads(latency_file.read_text())
    sections += ['','## 추론 지연 시간','',
                 f"RTX 5090에서 모델을 메모리에 올린 뒤, 배치 1의 고정 관측 5개로 조건마다 {lin['warmup_runs_per_mode']}회 워밍업 후 {lin['runs_per_mode']}회 측정했다. 매 회 CUDA 동기화 전후의 wall time을 사용했다. 측정 중 관측한 다른 GPU 연산 프로세스 수는 {len(lin['other_compute_pids_observed'])}개였다.",
                 '','| 조건 | 전체 모델 중앙값(ms) | 전체 모델 p90(ms) | expert 중앙값(ms) | expert p90(ms) |','|---|---:|---:|---:|---:|']
    for mode in ('S5','S3','M40_N5','S10','S6','M40_N10'):
        full=lin['results']['full_policy'][mode]
        expert=lin['results']['expert_only'][mode]
        sections.append(f"| {mode} | {full['median_ms']:.2f} | {full['p90_ms']:.2f} | {expert['median_ms']:.2f} | {expert['p90_ms']:.2f} |")
    sections+=['','전체 모델은 전처리가 끝난 GPU 입력부터 액션 텐서까지 측정했다. Expert는 같은 VLM 캐시·초기 노이즈·관측을 유지한 denoising 구간으로 입력 전송, 시뮬레이션 및 Action decode 시간을 제외했다.']
(root/'report.ko.md').write_text('\n'.join(sections)+'\n')
