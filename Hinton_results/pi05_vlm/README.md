# π0.5 VLM(PaliGemma prefix)으로 확장

action expert는 호출 1회 연산의 8%뿐이고 VLM이 79%를 차지한다. VLM은 호출마다 한 번만 돌아서 denoising step 축이 없다. 그래서 연속 호출(10 env step 간격) 사이의 재사용과, 재사용 없이 정확하게 뺄 수 있는 연산을 학습 없이 시험했다. [전체 보고서](results/report_v1.md) · [성공률 표](results/sr_report.md)

## 결론

- **정확한 절감 (호출 연산 −33%):**
  - 입력 968 token 중 평균 659개만 유효하다(빈 3번째 카메라 slot, 언어 padding). 유효 token만 계산해도 action 차이(MSE 중앙값 9e-6)가 bf16 수치 잡음(같은 call을 batch 1과 batch 8로 계산한 차이, 1.5e-5)보다 작다.
  - 마지막 VLM 층은 k/v projection만 쓰인다. 나머지(q, attention, o, MLP)를 빼도 action이 비트 단위로 같다.
  - 두 가지를 합치면 2512 → 1679 GMAC다.
- **호출 간 재사용은 마지막 층 근처만 된다:**
  - 연속 호출 사이에 VLM 층 출력이 상대 L1로 40–90% 바뀐다.
  - 16층(attn + MLP)을 재사용하면 재사용 호출당 4.4% 절감에 오차 중앙값 2.6e-5다. expert 재사용 M_40(3.1% 절감, 4.8e-5)보다 오차가 작은 call이 72%다(test 126 call).
  - 14–16층으로 넓히면 12.1% 절감에서 오차가 6.5e-4로 커진다. 앞쪽 층은 칸 하나만 바꿔도 1e-3 이상이다.
  - 변화가 작은 이미지 token만 골라 재사용해도 VLM 8% 절감에서 오차가 1e-3이다. 무작위로 고르면 2.8e-2다.
- **성공률:** 네 가지 모두 같은 GPU의 10-step 기준과 차이가 없다.

| 방법 | 평균 절감 (호출 연산 대비) | 성공 | 같은 GPU 기준 | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| padding token 제거 (정확) | 30.2% | 150/160 | 150/160 | 1 |
| VLM 16층 재사용, 연속 2회까지 | 2.8% | 149/160 | 150/160 | 1 |
| VLM 14–16층 재사용, 한 번 걸러 | 5.9% | 149/160 | 147/160 | 0.75 |
| 호출 절반 (n_action_steps 20) | 48.2% | 152/160 | 150/160 | 0.79 |

성공률 조건: 원본과 같은 160 episode(Spatial 100 + LIBERO-10 60)를 같은 seed와 noise로 돌렸다. eager, batch 1이고, 같은 GPU에서 돌린 10-step 기준과 짝지어 비교했다(GPU1 147/160, GPU0 150/160). 재사용 칸은 train 120 call의 단일 칸 민감도로 정한 뒤 test 126 call에서 평가했다. 첫 호출은 항상 계산한다.

## 파일

| 파일 | 내용 |
| --- | --- |
| `results/mac.json` | 호출 1회 MAC 분해(VLM 층별 q/kv/core/o/MLP, SigLIP, expert) |
| `results/exact.json` | hook 비트 단위 일치, 마지막 층이 버려지는 연산임을 확인한 결과 |
| `results/pad_check.json` | padding 제거 오차와 batch 수치 잡음(40 call) |
| `results/sim.npz` | 연속 호출 사이 층·모듈·token 그룹별 변화량, 호출 통째 생략 기준선 |
| `results/sens.npz` | 단일 칸 민감도(18층 × attn stale/fresh, MLP × 1·2호출 전) |
| `results/tok.npz` | token 단위 재사용(변화 작은 token vs 무작위) |
| `results/maps.json` | test 126 call: VLM 맵 VA–VD, expert M_20/M_40, S8/S6, 호출 생략 |
| `results/sr/<config>/episodes.jsonl` | 성공률 episode 기록 |
| `code/` | `v4core.py`(VLM 층 hook), `v1.py`·`v1b.py`·`v2tok.py`·`v3maps.py`(offline), `sr_vlm.py`(폐루프), `sr_report.py` |
