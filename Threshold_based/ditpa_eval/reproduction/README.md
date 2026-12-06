# DiTPA E2E 재현

Thor에서 [기존 LIBERO 고정 입력 실행 환경](../../Thor_latency/)을 준비한다. 아래 `source_run`에는 검증된 기존 LIBERO 출력 폴더를 지정한다. 이 폴더의 `scripts/env.sh`, `runner.py`, `time_5090.py`로 같은 모델·체크포인트와 전처리 계약을 사용한다.

```bash
source_run=/path/to/thor-libero-init0-20261206-121913
out=/path/to/new-ditpa-run
mkdir -p "$out/code" "$out/logs"
printf '%s\n' "$source_run" > "$out/source-run.txt"
cp reproduction/{capture.py,clocks.py,replay.py,run.sh} "$out/code/"
source "$source_run/scripts/env.sh"
PYTHONPATH="$TH_OUT" "$SIM_PYTHON" "$out/code/capture.py" --out "$out"
bash "$out/code/run.sh"
python3 reproduction/summarize.py --out "$out" --style reproduction/coco_style.py
```

측정은 Thor CPU·GPU·EMC 클록의 상·하한이 고정됐는지 확인하고 GPU 리플레이 잠금을 획득한 뒤 시작한다. 캡처는 시뮬레이터에서 카메라와 상태를 읽은 후 액션 없이 종료한다. CoCo 그림 생성에는 Matplotlib가 설치된 Python을 사용한다.

`Threshold_based/ditpa_eval`에서 판독 CSV를 바탕으로 DiTPA-τ 주 조건 성공률 그림을 재현한다.

```bash
python3 reproduction/plot_success.py --input success_rate.csv --out figures
```
