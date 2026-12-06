# ditpa_eval · Jetson Thor

## LIBERO-Long

DiTPA의 denoising iteration reuse를 π0.5와 GR00T N1.6의 LIBERO 정책에 적용해 같은 입력의 Dense 대비 E2E 지연을 측정했다.

| 모델 | 재사용 스텝 (0부터 시작) | Dense E2E P50 | DiTPA E2E P50 | P50 배속 |
|---|---|---:|---:|---:|
| π0.5 | 1–4 (4/10) | 361.92 ms | 302.11 ms | 1.20× |
| GR00T N1.6 | 1–2 (2/4) | 194.79 ms | 144.57 ms | 1.35× |

## 적용과 측정

0번 스텝에서 계산한 각 레이어의 attention·MLP 출력을 바로 다음 연속 스텝에 재사용한다. π0.5는 1–4번, GR00T는 1–2번에 적용했다. 각 스텝의 현재 residual, 모델별 정규화·게이트와 10-step·4-step 스케줄러 업데이트를 유지했다. [DiTPA 원본 레이어 구현](https://github.com/fengbintu/ISCA2026-DiTPA/blob/7be831e7aeb170c992a330ea995e8e0761966418/scripts/modeling_llama.py#L789-L842) · [원본 스케줄러](https://github.com/fengbintu/ISCA2026-DiTPA/blob/7be831e7aeb170c992a330ea995e8e0761966418/scripts/action_planner_modeling.py#L355-L390)

LIBERO-Long 태스크 **0·1·2·8·9**의 init 0 첫 관측을 사용했다. 태스크·조건당 동일 관측·노이즈 시드로 3회 추론했고, 조건 순서는 교차했다. 조건당 워밍업 3회는 제외했다. **60호출**을 측정했으며 시뮬레이터는 관측 캡처에서 액션 없이 종료했다. E2E는 관측 전처리부터 CPU 액션 반환과 CUDA 동기화까지다.

120W 모드에서 GPU 1,386 MHz, EMC 4,266 MHz, CPU 2,601 MHz를 고정했다. 태스크 0·8·9는 양쪽 모델에서 이전 Dense 관측·노이즈·액션 해시와 대조했다. 다섯 태스크 모두 각 조건 안에서 반복 액션 해시가 일치했다. [검증 기록](verification.json)

## DiTPA-τ 주 조건 성공률

제공된 LIBERO 폐루프 평가 그림에서 주황색 **주 조건** 두 점을 판독했다. π0.5는 40% 재사용 지점에서 **약 95.4%**, GR00T N1.6은 50% 재사용 지점에서 **약 96.9%**다. 그림의 모델당 130회 기준으로 각각 124회, 126회 성공에 해당하는 위치다. 위 지연 표는 연속 스텝 재사용 조건을 Thor에서 실측한 결과다. [판독값 CSV](success_rate.csv)

[![DiTPA-τ 주 조건 성공률](figures/success_rate.png)](figures/success_rate.pdf)

## GR00T N1.6 · RoboCasa24

RoboCasa24의 seed 0 관측 5개를 Dense와 연속 스텝 재사용으로 각 3회 재생했다. 4회 스케줄러 업데이트 중 스텝 0과 3에서 attention·MLP를 계산하고 스텝 1과 2는 스텝 0 결과를 재사용했다. [결과와 검증](gr00t-robocasa/) · [슬라이드 비교](../summary/ditpa_comparison/)

## Xiaomi-Robotics-1 · RoboCasa24

RoboCasa24의 seed 0 관측 5개를 임의 추출해 기본 5회와 4회 디노이징 조건으로 각 3회 재생했다. 4회 조건은 Xiaomi의 스텝 수 설정을 바꿔 매 스텝을 계산했다. [결과와 검증](xiaomi-robocasa/) · [슬라이드 비교](../summary/ditpa_comparison/)

## 산출물

- π0.5 · [CoCo PNG](figures/pi-libero/03_policy_latency.png) · [PDF](figures/pi-libero/03_policy_latency.pdf) · [호출 원자료](pi-libero/replay.json)
- GR00T N1.6 · [CoCo PNG](figures/gr00t-libero/03_policy_latency.png) · [PDF](figures/gr00t-libero/03_policy_latency.pdf) · [호출 원자료](gr00t-libero/replay.json)
- [조건 요약 CSV](summary.csv) · [태스크별 대응 지연 CSV](paired_task_latency.csv) · [CoCo 검증](figures/coco-validation.json)
- [관측·시드·SHA-256](provenance/input-manifest.json) · [환경 로그](environment/) · [재현 코드](reproduction/) · [공개 파일 체크섬](SHA256SUMS)

공개 파일에는 관측 해시를 제공하고 NPZ는 Thor에 보관한다. 호스트명, GPU 식별자와 로컬 홈 경로는 공개용으로 치환했다.
