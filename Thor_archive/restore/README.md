# 보관 범위와 복원

`snapshot/`은 원본 작업 폴더들의 공통 상위 경로를 그대로 재현한다. 코드, 보정·평가 입력, 원시 결과, 텔레메트리, 요약, 그림, 보고서가 들어 있다. 실험 당시의 상대 경로가 유지되도록 복원한다. 실행 스크립트에 기록된 절대 경로와 외부 런타임은 새 시스템에 맞춰야 한다.

## 결과 확인

Python 3.10 이상에서 저장소 루트를 기준으로 실행한다. 첫 명령은 Git에 보관된 3,725개 경로를 SHA-256으로 검사한다. 두 번째 명령은 전용 작업 폴더에 복사하고 다시 검사한다. 파일 내용이 다른 기존 경로를 만나면 중단한다.

```bash
python3 Thor_archive/restore/restore.py
python3 Thor_archive/restore/restore.py --target "$HOME/thor-restored"
```

## 소스와 모델 복원

아래 단계는 각각 재실행할 수 있다. `--sources`는 Git으로 16개 체크아웃을 고정 리비전에서 복원하고 GR00T N1.6의 paired-noise 변경을 두 작업 트리에 적용한다. 이 저장소의 과거 참조본은 당시 sparse-checkout 규칙을 따른다. 최초 3FLOOR 압축본과 이를 푼 파일은 결과 복사 단계에 이미 포함된다.

```bash
python3 Thor_archive/restore/restore.py --target "$HOME/thor-restored" --sources
```

`--models`는 Python의 `requests`와 Cosmos-Reason2-2B에 접근할 수 있는 Hugging Face 로그인이 필요하다. `HF_TOKEN` 또는 Hugging Face의 로컬 토큰 파일을 읽는다. 모델별 경로와 다운로드 URL은 [models.json](models.json)에 있다. 동일 SHA-256의 파일은 하드링크로 공유한다. 모델 원본, 외부 소스와 새 환경까지 복원할 때는 약 100 GB 이상의 여유 공간을 권장한다.

```bash
python3 Thor_archive/restore/restore.py --target "$HOME/thor-restored" --models
python3 Thor_archive/restore/restore.py --target "$HOME/thor-restored" --sources --models --verify-only
```

BC2 런타임은 원본에서 입력 임베딩을 읽고 tied LM head용 shard를 생성한다. 생성한 인덱스와 모델 파일을 원본 SHA-256으로 검사한다. `runtime_compatibility.json`은 당시 파일 경로를 기록한 원본이다. [생성 코드](../snapshot/3FLOOR/gr00t-n17-thor-20261205/checkpoints/prepare_robocasa_runtime.py) · [생성 당시 메타데이터](bc2-metadata/)

시뮬레이터를 재실행하려면 [RoboCasa Kitchen 에셋 목록](../snapshot/3floor-thor-robocasa/runs/robocasa-extended-seed0-20261206-135116/provenance/prior-robocasa-public-asset-archives.json)의 압축 파일을 검증해 풀고, 아래의 `--assets`에 해당 시스템의 `robocasa/models/assets` 디렉터리를 지정한다. 기존 파일을 덮어쓰지 않고 957개 경로를 공용 에셋에 연결한다.

```bash
python3 Thor_archive/restore/restore.py --target "$HOME/thor-restored" --sources \
  --assets "$HOME/cosmos-policy-runtime/robocasa-runtime/robocasa/models/assets"
```

[Python 환경 8개](environments/)는 패키지 417개 설치 기록, 로컬 패치와 경로 설정을 기준으로 ARM64에서 별도 구성한다. 기존 Thor 베이스 환경의 Torch, CUDA 및 장치 드라이버가 필요한 작업이 있다. 원본 결과 검증은 GPU 없이 가능하다.

## 파일별 보관 방식

[전체 목록](inventory.tsv.gz)은 gzip으로 압축한 UTF-8 TSV이다. Git 내부 관리 파일을 제외한 작업 트리 파일과 링크 149,713개를 기록했다. 각 행은 그룹, SHA-256, 바이트 수, 권한, 원래 상대 경로, 심볼릭 링크 목적지 순서다. 링크의 해시는 링크 문자열 기준이다. 하드링크와 중복 경로 때문에 논리 바이트 합계는 디스크 사용량과 다르다. [집계 JSON](inventory.json) · [빈 디렉터리 기록](empty-directories.json)

| 그룹 | 경로 수 | 보관 방식 |
|---|---:|---|
| `snapshot` | 3,725 | [원본 실험과 작업 자료](../snapshot/), 상대 링크 포함 |
| `source` | 11,284 | [Git URL·커밋·패치](sources.json)와 파일별 해시 |
| `download` | 131 | [체크포인트·전처리 파일·토크나이저](models.json)의 고정 출처와 검증값 |
| `generated` | 12 | BC2 런타임 생성 스크립트, 구성 파일과 검증값 |
| `asset-link` | 957 | 기존 공용 RoboCasa 에셋에 대한 연결 정보 |
| `environment` | 129,492 | 인터프리터, 패키지별 설치 출처·버전, 로컬 변경 파일, 경로와 해시 |
| `build-cache`, `download-cache` | 4,112 | Python 바이트코드, 빌드·다운로드 캐시와 잠금 파일 등의 목록. 환경 구성과 실행 중 다시 생성된다. |

## 2026년 12월 26일 검증 기록

- 별도 디렉터리에 원본 자료를 복사하고 16개 소스 트리를 원격에서 받아 복원했다. 패치를 적용한 파일을 포함해 총 15,009개 경로의 SHA-256이 일치했다.
- Hugging Face의 고정 리비전에서 원본 파일의 Git 객체 ID 또는 LFS SHA-256을 확인했다. GCS의 π0.5 객체 29개는 generation과 CRC32C를 검증했다. Cosmos 처리기 9개는 인증 후 다시 받아 비교했다. 대용량 가중치에는 로컬 전체 해시와 원격 메타데이터를 사용했다.
- BC2의 원본 shard와 처리기 설정으로 런타임 12개 경로를 재생성해 확인했다. 공용 에셋 링크 957개를 복원했다.
- LIBERO와 RoboCasa의 기존 결과 목록 6개에서 총 1,833개 항목을 대조했다. 이 수는 중복을 포함하는 파일 검증 건수다. 새 Python 환경에서의 GPU 재실행은 이 보관 작업의 검증 범위에 포함되지 않는다.
