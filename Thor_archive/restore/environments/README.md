# Thor Python 환경 8개 복원 기록

2026년 12월 26일 Linux aarch64에서 직접 확인한 CPython 버전과 환경별 로컬 설치 패키지 417건이다. 같은 패키지를 여러 환경에서 썼으면 각 환경에 한 번씩 집계했다. 디렉터리마다 `snapshot.json`에 인터프리터, 패키지 버전과 설치 기록 해시, 외부 링크, `.pth`의 내용과 설치 경로를 수록했다. `${WORKSPACE}`는 복원한 프로젝트들의 상위 디렉터리를 뜻한다.

| 환경 | 원래 위치 | Python | 패키지 수 |
|---|---|---|---:|
| [pi05-replay](pi05-replay/snapshot.json) | `3FLOOR/thor-e2e-20261205/.venv` | 3.10.21 | 24 |
| [gr00t-n16](gr00t-n16/snapshot.json) | `3floor-thor/groot/n16/upstream/.venv` | 3.12.3 | 101 |
| [libero-sim](libero-sim/snapshot.json) | `3floor-thor/env-sim` | 3.12.3 | 110 |
| [robocasa-sim](robocasa-sim/snapshot.json) | `3floor-thor-robocasa/env-robocasa` | 3.10.21 | 62 |
| [xiaomi](xiaomi/snapshot.json) | `3floor-thor-robocasa/env-xr` | 3.12.3 | 43 |
| [robocasa-plot](robocasa-plot/snapshot.json) | `3floor-thor-robocasa/env-plot` | 3.12.3 | 11 |
| [cse-gr00t](cse-gr00t/snapshot.json) | `deeplearning_cse/final_project/environment/groot` | 3.10.21 | 9 |
| [cse-pi05](cse-pi05/snapshot.json) | `deeplearning_cse/final_project/environment/pi05` | 3.10.21 | 57 |

## 복원 순서

1. 실험별 소스와 호환되는 ARM64 CUDA 라이브러리를 준비한다. 같은 Python 버전으로 새 환경을 만든 뒤 해당 `requirements.txt`를 `uv pip install --python <환경>/bin/python --no-deps -r <목록>`으로 설치한다. 원래 환경은 uv 0.12.5로 만들었다. 설치 기록에 남은 공개 wheel URL은 목록에 직접 고정했다. 로컬 NVIDIA wheel은 패키지 버전으로 표기했고 JSON에 원래 파일명과 SHA-256을 보존했다. 이 목록은 외부 환경에서 불러온 의존성과 기기 드라이버를 별도로 필요로 한다.
2. `pi05-replay`의 LeRobot과 Transformers는 `packages`에서 `editable`로 표시한 두 소스를 각각 `--no-deps -e`로 설치한다. 원본의 `thor_base.pth`, `base_runtime.pth`, `readonly_base.pth`를 해당 환경에 맞게 복원한다. `${WORKSPACE}`는 실제 절대 경로로 치환한다. 특히 `cse-pi05`와 `cse-gr00t`는 외부 Torch 환경을 공유한다. 설정별 경로와 순서는 `pth_files`에 있다. 일반 패키지가 설치하는 나머지 `.pth`는 비교용이다.
3. `external_links`에 명시한 LIBERO 에셋과 Xiaomi 네이티브 라이브러리의 연결을 복원한다. `site_packages_overrides`에 열거한 파일을 새 환경의 `site-packages` 아래 해당 경로에 독립 파일로 복사하고 해시를 확인한다. 공유 캐시가 하드링크로 연결될 수 있으므로 기존 대상은 먼저 연결을 해제한다. `cse-pi05`의 Transformers 변경 5개는 고정 OpenPI 소스의 `transformers_replace`와 바이트 단위로 일치했고, 원 프로젝트 `scripts/recreate_pi05_env.sh`에 적용 과정이 있다.
4. `libero-sim`의 로거는 `TH_OUT/logs/`를 사용한다. 실행 전에 해당 경로와 환경변수를 설정한다. `egl_probe`는 보관한 CMake 설정으로 대상 장비에 맞게 다시 빌드한다. `hf_libero-0.1.3.egg-info`는 원래 실험에서 `provenance/simulator-hf-libero-embedded.egg-info`로 이동한 기록을 따른다.

## 검증 범위

설치된 패키지의 RECORD에 해시가 적힌 실제 파일 122,703건을 검사했다. 수정된 소스와 추가 파일은 위 복원 절차 및 각 환경의 JSON에서 확인할 수 있다. `egl_probe/build`에서 차이가 난 26건은 CMake 생성물과 실행 바이너리다. 나머지 환경의 패키지 밖 추가 항목은 uv 활성화 파일, Python 및 Numba 캐시와 위에서 설명한 경로 설정이다. RECORD 해시는 설치된 파일 목록의 해시로, 배포 wheel 전체의 해시와 용도가 다르다. 원격 wheel의 현재 가용성 및 새 환경에서의 추론 실행은 이번 기록 수집의 검증 범위 밖이다.
