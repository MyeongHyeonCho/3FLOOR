# Thor의 π0.5·GR00T 실험과 배포 자료

아래 경로는 실험 당시 작업 폴더를 기준으로 한다. 2026년 12월 5일의 민감도 기반 맵과 12월 6일의 임계값 기반 맵은 모델 버전과 실험 설계가 다르다.

## 2026년 12월 5일 · `3FLOOR`

- `3FLOOR.tar.gz`는 이 저장소의 최초 아카이브 커밋 `39127df4eadc2eb05492c9d9f9ee9b6ef189abb8`에서 가져왔다. 압축을 푼 `3FLOOR/` 아래에 분석 코드, Hinton에서 수집한 폐루프 평가 기록, `SUMMARY.md`, Thor용 실행기와 고정 맵이 있다. `3floor-thor/source/3FLOOR/`의 소스도 이 아카이브와 일치한다.
- `thor-e2e-20261205/benchmark.py`는 `3FLOOR/thor/sample_obs.pt`의 LIBERO-Spatial 관측 3건을 복원해 π0.5에서 원본, 시간 조건 사전 계산, M_40 재사용, 병합 설정을 교차 실행했다. 설정별 워밍업 12회 이후 60회를 기록했다. `latency.json`과 `latency-expert.json`은 각각 첫 측정과 expert 계측을 추가한 측정이다. `plot_latency*.py`로 지연 그림을 생성했다. `success-rate/`는 Hinton의 저장된 평가 기록을 집계한 결과다.
- `gr00t-n17-thor-20261205/`는 `inputs/`에 초기 관측 NPZ와 태스크·시드 JSON을 저장했다. `benchmark.py`는 동일 입력·노이즈에서 한 칸만 재사용했을 때의 최종 action MSE와 절감 MAC으로 맵을 정했다. `reuse.py`가 이를 실행하며 `results/*.json`에 후보별 점수와 선택 맵, 호출별 지연이 있다. `closed_loop.py`는 고정 맵의 폐루프 파일럿을 실행했다. LIBERO-Spatial 10쌍, Long 3쌍, RoboCasa 4쌍이다. RoboCasa BC2는 초기 관측 3건으로 맵을 정하고 24개 태스크의 별도 초기 관측을 지연 측정에 썼다. 폐루프 태스크는 BC2 학습 범위인 4·5·15·19다.

## 2026년 12월 6일 · `3floor-thor`

| `runs/` 아래 실행 | 입력과 생성 과정 | 확인할 파일 |
|---|---|---|
| `thor-libero-init0-20261206-121913` | π0.5와 GR00T N1.6에서 Spatial 0–9 및 Long 0·8·9의 init 0을 Dense와 임계값 11종으로 평가했다. 312개 롤아웃에서 모델별 Dense 첫 관측 13개를 저장하고 E2E·action 패스별로 312회씩 재생했다. | `plan.json`, `runner.py`, `scripts/`, `map-index.json`, `verification.json`, `provenance/` |
| `thor-libero-fixed-recheck-20261206-205003` | 같은 관측과 22개 고정 맵을 재사용했다. 클록을 고정하고 조건 순서를 교차해 입력당 3회, 설정당 39회를 측정했다. E2E와 구간 계측 패스는 각각 936호출이다. | `README.md`, `verification-latency.json`, `clock-verification.json`, `summary.csv`, 별도 `libero-fixed-recheck/` |
| `ditpa-libero-long-20261206-212519` | Long 0·1·2·8·9의 init 0을 캡처했다. Dense와 연속 스텝 재사용의 지연을 모델·태스크·조건당 3회씩 총 60회 측정했다. | `input-manifest.json`, `latency_inputs/`, `verification.json`, `summary.csv`, 별도 `ditpa-eval-prep/` |

`cosine-pilot/`, `cosine_pilot.py`, `groot/n16/`에는 모델별 실행 코드와 환경이 있다. `publish-thor-libero/`는 원 실행에서 배포용으로 선별한 표·압축 원자료·그림이다. 배포 당시에는 Dense 첫 관측 NPZ 26건에 대해 해시만 배포했다. 재생 입력 자체는 원 실행의 `pi-libero/latency_inputs/`와 `gr00t-libero/latency_inputs/`에서 찾을 수 있다.

## 소스와 모델 복원

1. 12월 6일 LIBERO 원 실행의 `provenance/source-revisions.json`과 `provenance/README.plan.md`를 기준으로 소스와 환경을 맞춘다. 3FLOOR 참조 리비전은 `f1ddc401a98c5bc8b90855e26cd4b1218d836bce`, LIBERO는 `8f1084e3132a39270c3a13ebe37270a43ece2a01`, NVIDIA Isaac-GR00T N1.6은 `ead52833afbbf4243f8cd5e7664f48a94de03b19`이다. 해당 Isaac-GR00T 트리에 `provenance/Isaac-GR00T.patch`를 한 번 적용한다. `paired-noise.published.patch`는 같은 변경이다.
2. π0.5는 LeRobot `cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29`와 transformers `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`를 사용했다. [Big Vision의 PaliGemma tokenizer](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model)를 `3floor-thor/cache/tokenizer/paligemma.model`에 준비한다. 원 실행의 `scripts/fetch_checkpoints.py`에 프로젝트 루트와 검증 로그 파일명을 전달하면 [π0.5 LIBERO](https://huggingface.co/lerobot/pi05_libero_finetuned/tree/7152f13e34c6c115d808aea0e5d08aca74eac14b)와 [GR00T N1.6 LIBERO](https://huggingface.co/0xAnkitSingh/GR00T-N1.6-LIBERO/tree/d690a226ad06e81736786f56cf879d2ed1dd3f0f)를 고정 버전으로 받아 해시를 검사한다. 12월 5일의 `assets/checkpoint/model.safetensors`와 12월 6일의 π0.5 가중치는 같은 파일을 하드링크했다.
3. GR00T N1.7은 [NVIDIA의 LIBERO 리비전](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO/tree/658540327860f93dd2cb9c1ed3e3b10fb792a0eb)의 `libero_spatial` 및 `libero_10`을 각각 `checkpoints/`에 둔다. RoboCasa는 `checkpoints/fetch_robocasa_24.sh`로 [BC2 원본](https://huggingface.co/RLobot-jun/gr00t-n1.7-robocasa-bc2-30k/tree/f072a0da13692fe4b80ead524d742e142cafcdd6)을 받고 `checkpoints/prepare_robocasa_runtime.py`에 원본 폴더, 새 출력 경로 및 `deeplearning_cse/final_project/checkpoints/cosmos_reason2_processor/config.json`을 전달한다. 이 코드는 기존 shard를 하드링크하고 입력 임베딩에서 tied LM head용 shard를 생성한다. 생성 결과는 `runtime_compatibility.json`의 텐서 해시로 검증할 수 있다.
4. 12월 5일 N1.7 실험은 `deeplearning_cse/final_project/src/groot_adapter.py`를 불러온다. 관측을 재수집할 때는 `inputs/run_libero_sim.sh`와 `inputs/run_robocasa_sim.sh`의 외부 시뮬레이터·태스크 목록 경로도 맞춘다. RoboCasa 포크는 `d89d481ce9c76da7f179466981676e268aa842e5`이고 원래 모델 에셋 상당수는 별도 `cosmos-policy-runtime`의 파일에 연결돼 있었다. 12월 6일 LIBERO 실행의 `scripts/env.sh`와 `publish-thor-libero/thor_latency_libero/environment/software/`에는 Python 환경별 패키지와 네이티브 라이브러리 기록이 있다. 다운로드가 끝나면 `HF_HUB_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`을 적용한다.

## 배포본의 출처

`3floor-thor-publication/stage.py`는 LIBERO 및 RoboCasa 원 실행의 지연·맵·검증 자료를 모델별로 모았다. `verify_stage.py`는 배포 자료를 확인하고 `write_threshold_summary.py`는 고정 클록 및 성공률 결과를 정리했다. 당시 작업 트리의 마지막 커밋은 [09587cd](https://github.com/MyeongHyeonCho/3FLOOR/tree/09587cd17415623507a98c9e6cd182706b3137da/Threshold_based)다. `Threshold_based/summary/`에서 LIBERO 대표 성공률은 RTX 5090, RoboCasa24 대표 성공률은 H100, 고정 클록 지연은 Thor 측정값이다. DiTPA의 LIBERO 성공률은 제공된 그림의 판독값이며 RoboCasa 비교 슬라이드의 성공률 두 값은 사용자 지정값이다.
