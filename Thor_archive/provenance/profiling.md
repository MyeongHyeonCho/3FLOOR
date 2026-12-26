# Thor 기본 모델 프로파일링

원래 위치는 `deeplearning_cse/final_project`다. 아래 경로는 이 디렉토리를 기준으로 한다. 2026년 10월 25일에 완료한 독립 프로파일링으로, 이후 GR00T 실험은 `src/groot_adapter.py`와 `vendor/Isaac-GR00T`를 참조한다. 모델별 초기 지연 시간과 세부 동작을 조사한 자료다.

## 측정과 산출물

Thor에서 고정 시드로 생성한 RGB 입력을 사용해 CPU 관측부터 CPU 액션 출력까지 측정했다. π0.5는 openpi의 `pi05_base`와 DROID 변환, GR00T는 `GR00T-N1.7-3B`와 G1 입력을 사용했다. 실측 지연 시간의 중앙값은 다음과 같다.

| 모델 | 기본 denoising 횟수 | 워밍업 10회 후 50회 | 설정 변경 실험 후 재측정 20회 |
|---|---:|---:|---:|
| π0.5 | 10 | 243.97 ms | 299.55 ms |
| GR00T N1.7 | 4 | 124.24 ms | 143.94 ms |

입력 구조와 출력 크기가 모델별로 다르고 측정 시점에 따라 값도 달라졌다. 이 표에서 두 모델 간 최적화 배율이나 LIBERO·RoboCasa 성공률을 추론할 수 없다.

- `scripts/run_all.py`가 GPU 대기, 모델별 smoke/full 측정, 검증과 보고서 생성을 관리했다. `scripts/profile_model.py`와 `src/`가 기준선, CUDA event 계층, 별도 torch profiler trace 및 조건별 반복 실험을 기록했다.
- `results/{pi05,groot_n17}.json`에 원시 측정과 통계가 있다. 각 모델의 동명 하위 폴더에는 이벤트, 계층 CSV, 연산과 커널, 파라미터, tegrastats 및 압축 trace가 있다. 계층 상세 계측은 기준선과 별도 실행이다.
- `reports/index.html`은 오프라인 통합 보고서다. `plots/`에는 PNG·SVG·PDF로 만든 30종의 그림이 있다. `research/`에 구조 분석과 체크포인트 출처, `environment/`에는 패키지 버전과 완료 상태, `logs/`에는 실행 기록이 있다.
- 보존된 측정값은 가중치 없이도 `python scripts/validate_results.py`로 확인할 수 있다. 보관 전 원본으로 검사했을 때 두 모델 모두 통과했다. 상세 계층은 각각 863개와 1,223개 노드, 설정별 실험은 11건과 13건이다.

## 실험 환경 복원

기존 경로를 쓰는 코드와 `.pth` 파일이 있어 다른 위치에 복원하면 경로를 맞춰야 한다. 원본에는 두 소스 저장소의 초기화되지 않은 하위 모듈이 있었다. 아래 버전은 원래 작업 트리를 기준으로 한다.

| 복원 대상 | 출처와 검증 기준 |
|---|---|
| `vendor/openpi` | [Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) |
| `vendor/Isaac-GR00T` | [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/944fe70c4fd54e3fcb80a7d7258a328f9c061176) |
| `checkpoints/pi05_base` | `gs://openpi-assets/checkpoints/pi05_base`의 객체 29개, 총 12,441,749,581바이트. `checkpoints/pi05_base/gcs_manifest.json`에 각 객체의 generation과 CRC32C가 있다. |
| `checkpoints/paligemma_tokenizer.model` | [Google Big Vision 모델 파일](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model). SHA-256은 `research/pi05_source_provenance.json`에 있다. |
| `checkpoints/groot_n17` | [NVIDIA GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B/tree/2fc962b973bccdd5d8ce4f67cc63b264d6886495). 두 가중치 파일의 SHA-256은 `research/groot_source_provenance.json`에 있다. |
| `checkpoints/cosmos_reason2_processor` | [NVIDIA Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B/tree/9ce19a195e423419c349abfc86fd07178b230561)의 설정, 토크나이저, 전처리 파일만 사용했다. |

보관 시점에 원본 URL을 HEAD 요청으로 점검했다. π0.5 객체 29개, PaliGemma 토크나이저 및 GR00T 체크포인트 관련 14개 파일은 서버가 반환한 크기와 로컬 크기가 일치했다. Cosmos 처리기 파일 9개는 인증된 계정으로 다시 다운로드해 원본과 바이트 단위로 일치함을 확인했다. 원본에서 다시 받으려면 해당 리비전을 읽을 권한이 있는 Hugging Face 계정이 필요하다.

Python 3.10과 Torch 2.10.0+cu130이 설치된 호환 환경에서 `scripts/recreate_pi05_env.sh`와 `environment/groot_environment.md`에 따라 각 환경을 구성한다. 두 개의 `*_requirements.freeze.txt`는 외부 공통 런타임에 추가한 패키지를 기록한다. π0.5 재구성 스크립트는 openpi의 Git 커밋을 직접 확인한다. 원래의 `scripts/download_pi05.py`는 GCS에서 현재 목록을 다시 받아 manifest를 갱신하므로, 보관 시점의 객체를 받으려면 기존 manifest의 각 항목에 스크립트의 `download(item)` 함수를 사용한다. GR00T는 `scripts/verify_groot_provenance.py`로 가중치 출처를 확인한다. 재측정은 별도 복사본에서 `scripts/run_pi05.sh --wait`와 `scripts/run_groot.sh --wait`로 진행한다.
