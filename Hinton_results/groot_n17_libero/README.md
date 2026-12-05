# GR00T N1.7 · LIBERO-10: step 생략 vs 연산 생략

π0.5에서 쓴 칸 단위 재사용(attention 출력·FF 출력을 직전 step 값으로 대체)을 GR00T N1.7 action head(4-step flow, DiT 32층)에 학습 없이 적용했다. 같은 절감에서 step 수를 줄이는 방법(S)과 비교했다. 가드(step 0과 마지막 step은 계산) 때문에 재사용 절감 상한은 49.4%다.

## 폐루프 성공률 (config당 160 episode)

LIBERO-10 10 task × seed 3000–3015, 모든 config가 같은 (task, seed) 목록이다. max 720 step, action 8 step 실행, GPU1, eager, bf16. 모델 하나를 모든 config가 공유하고, 서버 시작 때 offline 분석 경로와 비트 단위로 같음을 확인했다. [표 원본](results/sr_report.md) · [episode 기록](results/sr/)

| config | 방법 | 절감 | 성공 | 95% CI | 4-step 대비 McNemar p |
| --- | --- | ---: | ---: | --- | ---: |
| base4 | 4-step 기준 | 0% | 147/160 | 87–95% | — |
| S3 | step 생략 | 25.0% | 144/160 | 84–94% | 0.65 |
| P_1 | step 1 통째 재사용 | 24.7% | 147/160 | 87–95% | 1 |
| M_P1 | 칸 단위 재사용 | 25.0% | 145/160 | 85–94% | 0.82 |
| S2 | step 생략 | 50.0% | 151/160 | 90–97% | 0.48 |
| P_2 | 재사용 상한 | 49.4% | 146/160 | 86–95% | 1 |

같은 절감끼리 비교해도 차이가 없다(S3 vs M_P1 p = 1, S2 vs P_2 p = 0.36). config마다 기준과 결과가 갈린 episode가 16–21개이므로, 160 episode로는 약 6%p보다 작은 차이를 구분하지 못한다(추정).

## offline action 오차 (test 103 call)

[보고서](results/report.md) · [config별 call 오차](results/eval.json) · [칸별 민감도](results/sens.npz)

- 25% 절감: 연산 생략 M_P1의 오차 중앙값 4.5e-6, step 생략 S3는 1.17e-4다(약 26배 차이). M_P1이 call의 98%에서 오차가 작다.
- 50% 절감: P_2 1.25e-4, S2 3.58e-4다(약 3배 차이). 다만 P_2의 평균이 S2의 3.1배로 꼬리가 무겁다.
- 같은 LIBERO-10에서 π0.5는 20–30% 절감에서 약 5배 차이였다. step이 4개뿐인 모델이라 step 하나를 빼는 손해가 커서 연산 생략의 이점이 더 큰 것으로 본다(추정).

## 코드

`code/groot_reuse.py`(hook, 민감도, 맵, offline 평가), `code/sr_server.py`(config별 PolicyServer, call별 고정 noise), `code/sr_report.py`(Wilson CI, exact McNemar). 실행 스크립트는 `code/run_*.sh`다. 주의: `_encode_features`가 backbone 출력을 제자리에서 바꾸므로, 기준 경로에서는 `BatchFeature`를 얕게 복사해서 넘겨야 한다.
