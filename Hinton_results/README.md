# Hinton 서버 실험 결과 (2026-12-05 ~ 12-06)

[π0.5 원본 자료](../H100_transfer/source_archive.md)(`3FLOOR.tar.gz`, 12-05 19:44 스냅숏) 이후에 Hinton에서 끝낸 실험을 모았다. 모두 학습 없이(training-free) 측정했다. 지연시간은 재지 않았다. 아래 절감률은 모두 MAC 계산값이며, 실제 시간은 Thor에서 [Thor 패키지](thor_package/)로 잰다.

| 폴더 | 내용 | 핵심 결과 |
| --- | --- | --- |
| [thor_package](thor_package/README.md) | Thor 지연시간 측정 패키지: 재사용 맵 32개(P/M/MD/G/MBU/L/DSE), 측정·표 스크립트, 저장 관측 1개 | `bash run_all.sh`로 전체 맵의 E2E 지연시간 표를 만든다 |
| [pi05_final_stage9](pi05_final_stage9/report.md) | π0.5 9단계(마지막 개선 라운드) 최종 보고서 | 오차 중앙값 기준으로 greedy(G)가 step 통째 재사용(P)보다 20%·40% 절감에서 낫다(test call의 74%·69%). 30%는 경계이고, 10%·50%는 P와 비슷하다 |
| [pi05_offline_tables](pi05_offline_tables/README.md) | π0.5 offline 결과 원자료(CSV): DSE(S·재사용만·혼합), threshold sweep, 9단계 표, 맵 32개의 칸 목록 | 논문 그림용 정확한 값. 기존 결과 파일에서 뽑기만 했고 새로 실행하지 않았다 |
| [groot_n17_libero](groot_n17_libero/README.md) | GR00T N1.7 LIBERO-10: step 생략 vs 연산 생략, offline 오차 + 폐루프 성공률 160 episode | 성공률은 모든 config가 91–94%로 같다. offline 오차는 연산 생략이 25% 절감에서 약 26배, 50%에서 약 3배 작다 |
| [pi05_vlm](pi05_vlm/README.md) | π0.5 VLM(PaliGemma prefix)으로 확장: 호출 간 재사용, 정확한 절감, 성공률 160 episode | VLM이 호출 연산의 79%다. padding 제거와 마지막 층 생략만으로 호출 연산이 33% 준다(정확). 호출 간 층 재사용은 마지막 층 근처에서만 된다 |

## 호출 1회 연산량 (π0.5, batch 1, 계산값)

| 부분 | GMAC | 비중 |
| --- | ---: | ---: |
| VLM (Gemma-2B 18층, token 968) | 1987 | 79% |
| SigLIP (카메라 slot 3개) | 330 | 13% |
| action expert (10 step) | 194 | 8% |
| 합계 | 2512 | 100% |

action expert 연산 기준 절감률 s%는 호출 전체로 약 0.077 × s%다. 예를 들어 expert 60% 절감은 호출 전체로 4.6%다.

## 재현

- 코드 폴더의 스크립트는 Hinton에서 실행한 파일의 복사본이다. 공개 저장소용으로 절대 경로만 `${ENV_ROOT}`(π0.5·GR00T 환경 복사본)와 `${PROJECT_ROOT}`(실험 디렉터리)로 바꿨다.
- GR00T·VLM 코드는 원본 아카이브의 `x2core.py`, `analyze.py`, `rollout_eval.py`, `gpu_gate.py`(exp2)를 불러 쓴다.
- 환경: π0.5는 lerobot 0.4.5 + pi05 legacy 소스(adaRMS), 체크포인트 `lerobot/pi05_libero_finetuned`. GR00T는 Isaac-GR00T + N1.7 LIBERO-10 체크포인트. GPU는 RTX PRO 5000(GPU1) / RTX PRO 6000 Max-Q(GPU0), eager, bf16이고, 실행 중에 다른 사용자 작업과 GPU를 공유했다. 메모리 상한은 10–18 GiB였다.
