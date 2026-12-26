# Jetson Thor · RoboCasa24 고정 클록 재측정

GR00T N1.6과 Xiaomi-Robotics-1 모두 Dense부터 최저 Th까지 E2E P50·P90와 DiT P50·P90가 단계마다 감소했다. 같은 호출의 VLM P50은 GR00T에서 51.67–51.77 ms, Xiaomi에서 109.50–109.66 ms였다.

| 모델 | 비교 | 이전 E2E P50 | 고정 클록 E2E P50 | 고정 클록의 같은 호출 DiT P50 |
|---|---|---:|---:|---:|
| GR00T N1.6 | Dense → 0.78 | 254.68 → 193.41 ms | 199.03 → 136.27 ms | 131.07 → 69.04 ms |
| GR00T N1.6 | 0.90 → 0.88 | 161.39 → 209.03 ms | 151.00 → 148.94 ms | 83.69 → 81.59 ms |
| Xiaomi-Robotics-1 | Dense → 0.72 | 347.97 → 298.91 ms | 290.86 → 221.03 ms | 166.69 → 96.41 ms |
| Xiaomi-Robotics-1 | 0.86 → 0.82 | 259.46 → 309.03 ms | 238.44 → 232.57 ms | 113.94 → 108.26 ms |
| Xiaomi-Robotics-1 | 0.76 → 0.72 | 285.31 → 298.91 ms | 225.18 → 221.03 ms | 100.96 → 96.41 ms |

최저 Th의 E2E P50 배속은 GR00T 1.46×, Xiaomi 1.32×였다. 추론별로 대응시킨 인접 Th 차이 18쌍의 E2E와 DiT는 모두 지연 감소 방향이었다. 태스크 단위 부트스트랩 95% 구간은 각 비교에서 0보다 작았다. VLM은 18쌍 중 17쌍의 95% 구간이 0과 겹쳤다. 나머지 GR00T 0.94→0.92의 VLM 대응 차이 중앙값은 +0.081 ms였다. 각 구간은 개별 비교의 구간이다.

## 측정 및 검증

이전 RoboCasa24의 모델별 Dense 관측 24개, 공개 reuse 맵, 시드를 재사용하고 모델을 메모리에 둔 채 조건 순서를 교차했다. 첫 관측으로 조건·패스당 워밍업 3회를 제외했다. 조건별로 관측 24개를 3회 재생해 계측 없는 E2E 72회를 측정했고, 별도 72회에는 동일한 정책 호출에 VLM·DiT CUDA 이벤트를 걸었다. Action DiT는 GR00T 4회와 Xiaomi 5회의 forward 이벤트 시간 합계다. 22개 조건에서 각 패스 1,584회이며 추가 시뮬레이션 롤아웃은 0회다. 모든 추론의 관측·시드·액션 해시가 기존 자료와 일치했다. 표의 E2E와 DiT 열은 각 패스의 정의를 따른다.

120W 모드에서 GPU 1,386 MHz, EMC 4,266 MHz, CPU 2,601 MHz로 설정했다. 시작·종료 상·하한과 클록 기록 4,251행에서 관측된 값이 일치했다. 3,168호출 중 3,147회에 클록 기록 구간이 겹쳤다.

이전 측정의 큰 역전은 이번과 같은 제어 조건에서 재현되지 않았다. 이전 대비 클록 정책, 조건 순서, 모델 로드 패턴, 반복 횟수가 달라졌으므로 당시 지연에 대한 각 요인의 기여도는 미확인이다.

## CoCo P50 그림

Git의 `03_policy_latency` 양식에 맞춰 왼쪽에는 지연 P50, 오른쪽에는 Dense 대비 P50 배속을 그렸다. 검은 막대와 1.0× 기준선을 사용한다.

- GR00T N1.6 · E2E [PNG](figures/gr00t-robocasa/03_policy_latency.png) · [PDF](figures/gr00t-robocasa/03_policy_latency.pdf) · Action DiT [PNG](figures/gr00t-robocasa/action_dit_latency.png) · [PDF](figures/gr00t-robocasa/action_dit_latency.pdf)
- Xiaomi-Robotics-1 · E2E [PNG](figures/xiaomi-robocasa/03_policy_latency.png) · [PDF](figures/xiaomi-robocasa/03_policy_latency.pdf) · Action DiT [PNG](figures/xiaomi-robocasa/action_dit_latency.png) · [PDF](figures/xiaomi-robocasa/action_dit_latency.pdf)
- [CoCo 그림 검증](figures/coco-validation.json) · [생성 코드](analysis/plot_coco_p50.py) · [CoCo 스타일 원본](analysis/coco-style-source.txt)
- [전체 요약](summary.csv) · [인접 Th 차이](paired_adjacent_thresholds.csv) · [태스크별 차이](paired_adjacent_by_task.csv) · [스텝별 DiT](component_by_step.csv)
- [GR00T 원자료](gr00t-robocasa/) · [Xiaomi 원자료](xiaomi-robocasa/) · [환경 및 클록 원자료](logs/)
- [호출·입력·시드·액션 검증](verification-latency.json) · [클록 검증](clock-verification.json)
