# 3FLOOR 원본 분석과 π0.5 평가 기준

배포용으로 선택한 `M_40`은 π0.5 action expert의 **계산량을 40.05% 줄이는 정적 맵**이다. 원본 LIBERO 로그에서 기준선은 147/160, 이 맵은 154/160이었다. 오프라인 140회 추론에서 같은 예산의 6-step 모델보다 전형적인 행동 오차가 작았지만, 큰 오차 몇 건 때문에 평균은 오히려 컸다. **40.05%는 expert MAC 감소율이며 Thor 지연시간은 저장소에서 측정되지 않았다.** 아래 성공률과 오차는 공개 파일을 재집계한 π0.5 실험 결과다.

## 원본과 검증 범위

- 고정 커밋은 `a7c4c4a1ca42c7b293cebc50acc07dbcefba9186`이다. Git 트리 전체에 아카이브 1개(3,253,024바이트, SHA-256 `8b992ba842cfc0757d983a01cc03719d199f3b0710f2e33418abdeb6a78beff5`)와 팀 공유용 PDF 1개(739,302바이트, SHA-256 `bf7e774a00f7c16956078fb7592a380d4a42febe3ec87184e97420252cb75017`)가 있다. PDF의 “DSE 진행 예정”은 작성 당시의 상태다. 아카이브에는 그 이후의 결과가 있다. [Git 원본](https://github.com/MyeongHyeonCho/3FLOOR/tree/a7c4c4a1ca42c7b293cebc50acc07dbcefba9186) · [로컬 원본](source_archive.md)
- 압축을 풀면 `source/3FLOOR/` 아래에 파일 376개, 11,383,861바이트가 있다. Python 24개는 문법 트리로, 셸 24개는 `bash -n`으로, JSON 282개와 JSONL 22개는 파서로 검사했다. PNG 11개의 청크 CRC, `thor/sample_obs.pt` 안 파일들의 ZIP CRC도 확인했다. 나머지는 Markdown 6개, 완료 표시 4개, 설정 목록 1개, `.gitignore`다. [압축 해제본](source_archive.md)
- JSONL 전체 2,812행은 160회 평가 17세트, 30회 재평가 3세트, 1회 dry run 2세트다. 160회짜리 모든 파일에서 에피소드 키 중복·누락, suite별 최대 스텝, seed 식, 정책 호출 수 `ceil(env_steps/10)`를 확인했다. 2,812행은 여러 설정으로 같은 에피소드를 반복한 개수다. [에피소드 파일](source_archive.md) (`3FLOOR/results`)

## 최적화가 적용되는 위치

π0.5는 호출당 고정 이미지·언어 prefix를 1회 계산하고, 그 KV를 보면서 18층 expert가 50개 action token을 10번 업데이트한다. 입력 노이즈 shape은 (1, 50, 32), 비교하는 출력은 실사용하는 정규화 행동 7차원이다. prefix 968토큰(카메라 슬롯 3개 × 256, 언어 슬롯 200) 중 한 카메라 슬롯은 마스크된 빈 영상이다. 기준 코드의 step당 약 19.4 G MAC에는 expert의 정규화·projection 등이 포함된다. 각 층에서 재사용할 수 있는 attention branch는 약 0.444 G MAC, MLP는 약 0.629 G MAC이다. [구조 및 MAC 식](source_archive.md) (`3FLOOR/x2core.py`) · [모델 분석](source_archive.md) (`3FLOOR/00_recon.md`)

| 방법 | 실제 실행 동작 |
|---|---|
| S_N | Euler 적분 간격을 −1/N으로 바꾸고 N번 평가한다. 제거한 step의 모든 expert 계산이 사라진다. |
| M | (step, 층, attention/MLP) 셀별 고정 맵을 호출마다 적용한다. attention은 Q/K/V부터 output projection까지, MLP는 gate/up/down 연산의 출력을 캐싱한다. 캐시는 그 호출 안의 같은 층·같은 모듈에서 마지막으로 **계산한** 출력을 보관한다. 현재 step의 gate와 residual을 적용하고 새 정책 호출에서 캐시를 초기화한다. |
| 맵 선택 | 두 suite에서 10개씩 뽑은 train 20호출에서 단일 셀만 직전 step 결과로 대체하고 해당 step부터 끝까지 다시 계산한다. 고정 노이즈의 원래 최종 행동 대비 MSE를 평균 내어 민감도를 구한다. λ에 대해 셀 비용을 민감도 − λ × MAC으로 놓고 층·모듈별 동적 계획법으로 적법한 step 집합을 고른다. λ를 조정해 목표 예산을 맞춘다. |
| 가드와 확장 | M은 첫·마지막 step을 새로 계산하고 같은 셀의 연속 재사용을 2회까지 허용한다. 이 조건의 최대 절감은 59.62%다. Mg/Mx sweep은 마지막 step도 후보에 넣을 수 있으며, Mg는 목표 달성에 필요한 연속 제한을 선택하고 Mx는 횟수 제한을 푼다. 첫 step은 항상 새로 계산한다. |
| DSE | N=2…9 각각에서 같은 train 20호출로 N-step 자체를 기준으로 민감도를 다시 잰다. N=10 맵과 각 step-only 기준선도 비교한다. 모든 후보의 최종 행동은 10-step 출력과 비교한다. 140 train 호출의 중앙값으로 후보를 선택하고 140 test 호출 결과를 기록한다. 총 절감률은 1 − (N × step MAC − 재사용 MAC)/(10 × step MAC)이다. |
| 다른 비교군 | U는 주기적으로, A는 attention만 재사용한다. D는 변조된 입력 변화에 따라 온라인으로 결정한다. P는 step 전체, L은 층 전체를 재사용하며 Euler 업데이트는 수행한다. M-cos는 출력 cosine, M-rule은 수작성 순위, MD는 단일 셀 오차 중앙값을 사용한다. 모델의 모든 레이어를 통째로 건너뛰는 하나의 방법으로 취급하면 이 차이가 사라진다. |

배포한 `final_map`은 10-step의 360개 셀 중 attention 62개와 MLP 80개, 총 142개를 재사용한다. step 1…8에서 각각 36, 31, 2, 28, 22, 3, 13, 7개다. 결과 폴더와 Thor 폴더의 최종 맵이 일치한다. [최종 맵](source_archive.md) (`3FLOOR/results/final_map.json`) · [민감도 계산](source_archive.md) (`3FLOOR/analyze.py`) · [DSE](source_archive.md) (`3FLOOR/dse.py`)

## 같은 방식으로 LIBERO를 평가하기 위한 조건

| 항목 | 원본에서 확인한 값 |
|---|---|
| 폐루프 에피소드 | `libero_spatial` task 0–9, 각 init 0–9 = 100회. `libero_10` task 0·8·9, 각 init 0–19 = 60회. 원문 표의 합계는 에피소드 160개의 성공 비율이다. |
| seed 및 초기 상태 | Spatial의 seed는 1000 + 100×task + init, LIBERO-10은 5000 + 100×task + init. reset 시 지정 init과 이 seed를 사용한다. Torch·NumPy seed도 설정한다. 정책 호출 번호 c를 0부터 세어 CPU Torch Generator에 seed×1000+c를 넣고 노이즈를 만든다. 설정을 바꿔도 같은 ID와 호출 번호의 노이즈를 사용한다. |
| 행동 | batch 1, 한 번에 50개 행동 예측, 앞 10개 실행 후 재추론. 원본 정책·환경 전후처리기를 거쳐 env.step 한다. 가중치와 정규화, 카메라·state 의미, gripper 방향 및 실행 행동 순서가 맞아야 성공률을 비교할 수 있다. 다른 모델에는 해당 모델의 학습 입력과 행동 표현으로의 변환이 필요하다. |
| 종료·성공 | 실제 로그의 환경 horizon은 Spatial 280, LIBERO-10 520. `terminated` 또는 `truncated`에서 종료하고 Gym 벡터 환경의 `final_info.is_success` 또는 `info.is_success`를 읽는다. 원본은 성공 신호를 마지막으로 관측한 값으로 기록한다. |
| 측정·판정 | 폐루프는 eager. 설정 간 결과가 다른 에피소드 쌍으로 양측 exact McNemar를 계산했다. 역사적 sweep은 처음 SR 하락이 5%p를 넘거나 통계적으로 유의하게 낮아진 지점 직전의 예산을 고른다. 후속 분석은 미리 정한 15개 비교의 Holm 보정 p도 기록했다. |
| 오프라인 입력 | 기준선으로 Spatial 10 tasks × init 0–1, LIBERO-10 3 tasks × init 0–4의 35 에피소드를 수집했다. 파일 색인 기준 208+485=693 호출. `random.Random(0)`으로 suite별 셔플 후 140개씩 추출해 train/test에 각각 suite별 70개를 넣는다. 오프라인 원 실험은 suite별 batch 10이고 측정량은 50×7 전체의 정규화 action MSE다. |

`results/split.json`에 있는 (에피소드, call) 쌍은 train/test 사이에 겹치는 값이 0개였다. 에피소드 ID는 **35개 전부 양쪽에 등장**하며, 35개 모두 원 폐루프 160회 안에 속한다. 따라서 원본 방식의 test 결과는 이미 나온 궤적에서 따로 뽑은 호출에 대한 결과다. 8단계의 별도 140호출 pool은 test와 겹치지 않는 16개 에피소드에서 뽑았다. [롤아웃 코드](source_archive.md) (`3FLOOR/rollout_eval.py`) · [관측 수집](source_archive.md) (`3FLOOR/collect_obs.py`) · [원본 split](source_archive.md) (`3FLOOR/results/split.json`) · [후속 pool](source_archive.md) (`3FLOOR/results/stage8/pool_split.json`)

## 원본 성공률 재집계

표는 각 변형의 JSONL에서 센 값이다. Spatial은 100개, LIBERO-10은 60개가 분모다. 절감률은 저장된 설정에 있는 expert MAC 기준이다.

| 설정 | expert MAC 절감 | Spatial 성공 | LIBERO-10 성공 | 전체 성공 / 160 |
|---|---:|---:|---:|---:|
| `base10` | 0.00% | 97 | 50 | 147 |
| `S6` | 40.00% | 97 | 50 | 147 |
| `S4` | 60.00% | 96 | 52 | 148 |
| `S3` | 70.00% | 97 | 54 | 151 |
| `S2` | 80.00% | 98 | 53 | 151 |
| `S1` | 90.00% | 97 | 50 | 147 |
| `U_r4` | 39.75% | 99 | 52 | 151 |
| `M_40` | 40.05% | 98 | 56 | 154 |
| `M_60` | 59.62% | 98 | 53 | 151 |
| `Mg_70` | 69.56% | 96 | 51 | 147 |
| `Mx_80` | 80.18% | 97 | 56 | 153 |
| `Mx_90` | 89.44% | 77 | 29 | 106 |
| `N7_s600` | 60.19% | 98 | 55 | 153 |
| `N7_s700` | 70.30% | 97 | 55 | 152 |
| `L_40` | 40.30% | 98 | 53 | 151 |
| `P_40` | 39.75% | 98 | 53 | 151 |
| `base10_gpu0` | 0.00% | 100 | 50 | 150 |

- **세 가지 선택이 서로 다른 질문에 답한다.** 배포 맵은 `M_40`, 원본 성공률 기준을 통과한 재사용 최대점은 `Mx_80`, step 축소 최대점은 `S1`이다. `Mx_90`은 기준선보다 25.625%p 떨어졌고 불일치 쌍은 기준선만 성공 45개, 변형만 성공 4개였다. 양측 exact p=8.23×10⁻¹⁰, 15개 비교 Holm p=1.23×10⁻⁸이다. `S1`은 기준선과 성공 건수가 같아도 각각만 성공한 에피소드가 9개씩 있었다. 이 실험의 통과 규칙으로 통계적 동등성까지 입증할 수는 없다. [sweep 결과](source_archive.md) (`3FLOOR/results/sweep/sr_report.json`) · [보정 통계](source_archive.md) (`3FLOOR/results/ladder/sr_report.json`)
- **M_40의 성공률 향상은 불확실하다.** 154/160(96.25%) 대 147/160(91.88%), 차이 +4.375%p다. 불일치 쌍은 1 대 8, 양측 원 p=0.03906, Holm p=0.54688이다. LIBERO-10 task 8의 새 init 20–49에서는 M_40 26/30, S6 25/30, 기준선 23/30으로 M_40 대 기준선 p=0.375였다. [재평가 로그](source_archive.md) (`3FLOOR/results/stage3_rep`) · [폐루프 원자료](source_archive.md) (`3FLOOR/results/stage3`)
- **같은 GPU끼리 비교해야 한다.** 대부분의 폐루프는 GPU1 RTX PRO 5000에서 실행했다. `P_40`과 `N7_s700`은 GPU0 RTX PRO 6000 Max-Q에서 실행했고 GPU0 기준선은 150/160이었다. GPU0와 GPU1 기준선은 동일 에피소드 160개 중 149개에서 일치했다. GPU0 기준선과 비교한 `P_40`의 p=1.000, `N7_s700`의 p=0.754였다. [하드웨어별 분석](source_archive.md) (`3FLOOR/results/ladder/sr_report.json`)

## 행동 오차와 후속 실험에서 달라진 결론

1. 사전에 정한 2단계의 평균 MSE 기준은 실패했다. 40% 예산에서 M_40의 중앙값 MSE 5.09×10⁻⁵는 S6의 2.09×10⁻⁴보다 낮았고 약 89%의 짝 호출에서 더 정확했다. 평균은 M_40 5.16×10⁻⁴, S6 2.82×10⁻⁴였다. 상위 5% 호출이 오차 합계에서 차지한 비율은 M_40 약 82%, S6 약 29%였다. 초기 sweep에서는 10–50%의 절감에서 Mg의 중앙값이 S보다 낮고, 60%에서 비슷해졌으며, 70%부터 S가 낮아졌다. [2단계 수치](source_archive.md) (`3FLOOR/results/stage2.json`) · [sweep 오프라인 결과](source_archive.md) (`3FLOOR/results/sweep/offline_report.json`)
2. 2차원 DSE에는 169개 후보 결과 행과 32개 예산별 선택 결과가 있다. `N7_s600`은 60.19% 절감, test 중앙값 3.33×10⁻⁴(순수 4-step 6.53×10⁻⁴), `N7_s700`은 70.30% 절감, 중앙값 7.46×10⁻⁴(순수 3-step 1.22×10⁻³)였다. 두 혼합 방식 모두 해당 순수 step 방식보다 평균 MSE는 컸다. 단일 단계 축소와의 절감률이 정확히 같지 않은 2.5% 간격 중간 행에서는 다음으로 큰 절감률의 순수 step이 표에 사용되므로 같은 예산의 직접 비교에는 10% 간격 행이 적합하다. [DSE 결과](source_archive.md) (`3FLOOR/results/dse/report.json`)
3. 7–8단계에서는 P가 M보다 test 호출 단위 오차가 작은 비율이 10% 예산에서 70%, 20%에서 74%였다. 40%에서는 34%로 M에 유리했다. 따라서 세분화나 단일 셀 민감도 합이 모든 예산의 최선이라는 결론은 지원되지 않는다. 상위 꼬리에 맞춰 선택한 맵은 특정 pool 호출 하나에 민감했다. 9단계의 MD_40은 M_40과 중앙값이 비슷했지만 평균은 1.98배, p90은 4.5배였다. [8단계](source_archive.md) (`3FLOOR/results/stage8/report.md`) · [9단계](source_archive.md) (`3FLOOR/results/stage9/report.md`)
4. 9단계 보고서와 작업 상태는 시점이 다르다. `greedy_state.json`의 마지막 저장은 103라운드, 28.38% 절감, `done=false`이고 10%, 20% 맵이 있다. 3·5·9 중 top-3 모듈을 선택한 M-BU는 이미 14개 batch의 test 기록이 있다. 같은 batch에서 다시 계산한 M과 대조하면 M-BU의 중앙값은 10%, 50%에서 같았고 20%, 30%, 40%에서는 더 컸다. 예컨대 40%에서 7.18×10⁻⁵ 대 5.44×10⁻⁵였다. 이 수치는 요약의 “대기 중” 문구 대신 저장된 호출별 값으로 재집계했다. [greedy 상태](source_archive.md) (`3FLOOR/results/stage9/greedy_state.json`) · [M-BU 선택](source_archive.md) (`3FLOOR/results/stage9/bu_select.json`) · [호출별 기록](source_archive.md) (`3FLOOR/results/units`)

## Thor 설치와 재현 한계

- `thor/setup_thor.sh`는 LeRobot을 `cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29`, transformers 포크를 `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`에 고정한다. `lerobot/pi05_libero_finetuned` 다운로드에는 별도 모델 revision 고정이 없다. Torch는 사전 설치를 전제하고, 소스에는 Hinton 실험의 별도 π0.5 legacy checkout도 기록되어 있다. gated PaliGemma tokenizer는 Thor 계정·캐시에 따라 접근 확인이 필요하다. 설정 스크립트는 참고글에 나온 `HF_HUB_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`을 export하지 않는다. 원본 저장 형식상 clone 뒤 압축을 풀어야 `thor/setup_thor.sh`가 보인다. [설치 스크립트](source_archive.md) (`3FLOOR/thor/setup_thor.sh`) · [Thor 문서](source_archive.md) (`3FLOOR/thor/README.md`)
- Thor 기본 exact 옵션은 기준선과 변형 양쪽의 `const_time`이다. 고정 timestep에서만 정해지는 time MLP와 adaRMS 변조를 미리 계산하며 원본 eager 20/20에서 bit-equal이었다. 빈 카메라 제거와 언어 padding 축소는 기본 off다. 빈 카메라 제거는 BF16 shape 변화 등으로 저장된 사례 한 건에서 action MSE가 약 1.2×10⁻²까지 올랐다. [exact 검사](source_archive.md) (`3FLOOR/results/exact_opts_check.json`) · [실행 옵션](source_archive.md) (`3FLOOR/thor/run_all.sh`)
- Thor 지연시간 러너는 실관측 3세트를 순환한다. 기본 warm-up 5회, 측정 50회, batch 1, 매 호출 CUDA event 및 synchronize로 VLM·expert·합계를 측정하며 평균·중앙값·p90을 저장한다. VLM은 GPU 이미지 전처리와 prefix, expert는 노이즈부터 chunk까지다. CPU tokenizer·정규화, 시뮬레이터는 제외한다. Q1 엄격 측정 파일은 `measured=false`이며 이 커밋에는 Thor 실행 결과 JSON이 없다. Hinton 공유 GPU의 과거 속도 참고값으로 Thor 속도를 추정할 수 없다. [시간 측정](source_archive.md) (`3FLOOR/thor/measure_latency.py`) · [Q1 기록](source_archive.md) (`3FLOOR/results/q1_timing_strict_not_measured.json`)
- `rollout_eval.py`와 `collect_obs.py`가 가져오는 이전 프로젝트의 `../src/run_rollouts.py`는 배포 아카이브에 없다. 원본 실험과 정확히 같은 환경·전처리를 주장하려면 해당 함수의 구현 또는 관측/행동 변환의 동일성 검증이 필요하다. `obs/`, `obs_pool/`, 단일 셀 계측 등의 NPZ, 실패 GIF·액션 덤프, 실행 로그도 배포에서 빠졌다. 3개 예시 관측과 집계 JSON·에피소드 JSONL은 들어 있다. 새 모델에는 자신의 action expert 구조, 조건부 입력, MAC, 출력 차원에 맞춰 민감도·맵·기준선부터 다시 측정해야 한다. [원본 의존성 설명](source_archive.md) (`3FLOOR/00_recon.md`) · [제외 규칙](source_archive.md) (`3FLOOR/.gitignore`)
