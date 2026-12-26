# π0.5 · GR00T N1.7 latency profiling

작업 경로: `/home/myeonghyeon_cho/deeplearning_cse/final_project`.

이 프로젝트는 NVIDIA Thor에서 공식 공개 가중치의 실제 PyTorch 추론을 측정한다. 다른 사용자의 GPU 작업이 종료될 때까지 CUDA 초기화와 모델의 GPU 로딩을 금지한다. 준비 상태와 측정 완료 상태를 구분하며, 실측 전에는 latency 수치를 만들지 않는다.

## 실행

```bash
cd /home/myeonghyeon_cho/deeplearning_cse/final_project
# 읽기 전용: 기존 GPU 작업을 확인한다. 점유 중이면 종료 코드 75.
python scripts/wait_for_gpu.py --once

# 대기→두 모델 smoke/full 측정→데이터·브라우저 검증→보고서 생성 전체 실행
python -u scripts/run_all.py

# 다른 작업 종료를 확인한 후, 모델을 한 번에 하나씩 실행한다.
bash scripts/run_pi05.sh --wait --smoke
bash scripts/run_groot.sh --wait --smoke
bash scripts/run_pi05.sh --wait
bash scripts/run_groot.sh --wait

# 결과 검증 및 CPU 보고서 생성
python scripts/validate_results.py
python scripts/build_report.py
```

`--wait`는 GPU 이용률이 아닌 GPU 작업 프로세스의 종료를 확인한다. Xorg/gnome-shell의 기본 데스크톱 표시만 예외다. 처음 관측한 작업은 GPU 컨텍스트를 잠시 해제하더라도 같은 PID/starttime이 살아 있으면 계속 대기한다. 타인의 작업을 중단하거나 전력·클럭 설정을 바꾸지 않는다. 프로젝트 내부의 GPU 실행도 파일 잠금으로 직렬화한다. 추론 중 외부 GPU 작업이 새로 관측되면 측정을 중단하고 불완전 상태를 기록한다.

## 측정의 의미

| 수준 | 계측 | 의미와 한계 |
|---|---|---|
| 기준 지연 | 워밍업 10회, 측정 50회, 요청 전후 동기화 | CPU 관측 입력→전처리→모델→CPU 액션 출력. 모델 로딩, 카메라 취득, 네트워크, 제어기 실행 제외 |
| 단계 분해 | 의미 있는 함수에만 CUDA event, 3회 | 전처리·비전·언어·액션 등. CUDA stream 시간 구간으로 CPU launch gap도 포함 |
| 상세 분해 | 함수 + 실제 실행된 nn.Module에 재귀적 CUDA event, 3회 | 레이어·attention projection·MLP·norm 등의 포함/자체 구간. 계측 overhead 별도 표시 |
| 연산/커널 | 별도 `torch.profiler` CUPTI trace 1회 | CPU 연산별 GPU 시간 귀속과 실제 커널·복사 구간. 상세 event pass와 같은 실행이 아님 |
| 설정 변화 | NFE 1/2/4/8/10 각 20회, 배치·카메라·이력 각 15회 | 하나의 설정만 바꾸며 각 경우 워밍업 3회. NFE 순서 4/1/10/2/8 고정 |
| 안정성 | 모든 sweep 뒤 기준 설정 20회 재측정 | 초기 기준과의 drift를 확인. 단일 실행의 bootstrap CI는 실행 간 불확실성을 대변하지 않음 |

CUDA event의 구간은 **GPU가 커널을 실제 실행한 시간만을 뜻하지 않는다**. CPU가 다음 연산을 제출하기까지 비어 있는 시간도 포함한다. 이벤트를 삽입하는 상세 계측은 실행 자체를 느리게 만들 수 있으므로 기준 지연과 상세 분해의 분모를 섞지 않는다. 부모의 inclusive 시간은 자식 inclusive 합 + 부모 exclusive 잔여로 분해하며, inclusive 값들을 모든 깊이에서 합산하지 않는다. 잔여에는 함수형 연산, CPU 제출 지연, 계측 비용 등이 포함된다.

원본의 `cpu_inclusive_ms`와 `cpu_exclusive_ms`는 `perf_counter`로 잰 **host wall interval**이다. GPU 동기화 대기 등을 포함하며 CPU가 실제로 실행된 시간만을 뜻하지 않는다.

## 모델과 입력

- **π0.5**: Physical Intelligence `openpi`의 `pi05_base` 공식 GCS 가중치를 공식 변환 함수로 메모리에서 PyTorch로 변환한다. DROID 정규화·입출력 변환을 사용한다. 실제 카메라 2개와 패딩 슬롯 1개를 모두 SigLIP에 통과시키는 공식 코드 경로다. 이미지 슬롯당 224×224, 256 visual tokens; 언어/상태 입력은 200 slots; prefix 총 968 slots. 액션 horizon 50, 내부 dimension 32, DROID 출력 dimension 8, 기본 NFE 10. 공개 openpi는 flow matching head를 제공하며 별도의 고수준 언어 subtask 생성은 이 측정에 없다.
- **GR00T N1.7**: `nvidia/GR00T-N1.7-3B` 실제 checkpoint config 기준이다. G1 카메라 1개 × 이력 2프레임, 기본 NFE 4, horizon 40, 내부 dimension 132. 현재 README의 기본 layer 수와 checkpoint의 layer 수가 달라, 실제 checkpoint의 **language 16 / DiT 32 / VL adapter 4 / vision 24**를 사용한다. backbone는 Cosmos-Reason2/Qwen3-VL이다.
- 입력 RGB는 고정 seed의 synthetic 데이터이고, 텍스트·state 전처리는 실제 코드로 실행한다. pretrained 가중치의 추론 latency 실험이며 로봇 성공률 측정은 아니다.
- 두 모델은 입력과 출력 크기, 정밀도 정책, attention backend가 다르다. 네이티브 조건 비교를 통제된 architecture speedup으로 해석하지 않는다. GR00T의 SDPA 선택은 명시적인 실행 backend 변경이며 TensorRT 성능 수치가 아니다.

## 결과물

- `reports/index.html`: 필요한 데이터·그래프·CSS·JS를 포함하는 오프라인 단일 파일 보고서. 같은 문서에서 모델을 선택하며 JS가 차단되어도 native details와 비례 막대로 계층을 펼칠 수 있다.
- `plots/`: 실측에서 생성한 PNG/SVG/PDF 그래프.
- `results/<model>.json`: 원본 반복 시간, 설정, 통계, 계층, sweep, 검증 결과.
- `results/<model>/*_events.json.gz`: 각 함수/모듈 호출의 부모 관계와 구간 원본.
- `results/<model>/*_hierarchy.csv`: 계층별 inclusive/exclusive 및 CPU 제출 시간.
- `results/<model>/torch_trace.json.gz`: Chrome trace / Perfetto에 가져올 상세 trace.
- `results/<model>/parameters.json`, `operators.json`, `kernels.json`: 가중치, 연산, 커널 데이터.
- `research/`: 공식 소스 revision, checkpoint 설정, CPU 검증, 구조 분석.
- `environment/`: 격리된 Python overlay, 의존성 기록, GPU 대기 상태.
- `logs/gpu_admission.jsonl`: GPU 사용 전후 검사 증거.

큰 가중치를 복제하지 않기 위해 환경은 기존 Thor 호환 Torch 설치를 읽기 전용으로 재사용한다. 모델별 Transformers는 프로젝트 내부에 따로 설치하며 기존 환경을 수정하지 않는다. 환경 이식 시 `environment/*requirements.freeze.txt`와 `.pth`에 기록된 base 경로를 확인한다.

현재 실행의 상태는 `environment/workflow_status.json`, 진행 기록은 `logs/workflow.log`에서 확인한다. 대기 workflow는 독립 세션으로 실행되어 채팅 연결과 별도로 유지된다. 성공 시 `phase=complete`로 기록하고, 실행 오류가 있으면 `phase=failed`와 해당 로그 위치를 기록한다. `waiting_gpu` 또는 `failed`를 측정 완료로 해석하지 않는다. 오류 수정 후 `python -u scripts/run_all.py`를 실행하면 이미 검증된 모델 결과는 유지하고 나머지를 진행한다.

## 공식 근거

- [Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi)
- [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)
- [GR00T N1.7 checkpoint configuration](https://huggingface.co/nvidia/GR00T-N1.7-3B/blob/main/config.json)
- [PyTorch CUDA synchronization/timing](https://docs.pytorch.org/docs/2.10/notes/cuda.html)
- [PyTorch profiler](https://docs.pytorch.org/docs/2.10/profiler.html)
