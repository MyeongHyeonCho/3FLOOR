# H100 RoboCasa Kitchen 24 third threshold extension

This release adds 960 success-only episodes on the same H100 NVL. Each new threshold uses
24 Kitchen tasks and environment seeds 0–9, giving 240 paired episodes per condition.
Execution order was GR00T Th 0.68 → Xiaomi Th 0.62 → GR00T Th 0.58 → Xiaomi Th 0.52.
The four fixed maps use the original dense profiles and the same equal-episode-weight P10 rule.

The combined tables and figures cover 6,240 episodes, including [the original 2,400 episodes](https://github.com/MyeongHyeonCho/3FLOOR/tree/f1ddc401a98c5bc8b90855e26cd4b1218d836bce/Threshold_based/H100/success_rate),
[the first extension's 1,920 episodes](https://github.com/MyeongHyeonCho/3FLOOR/tree/ed50b3e1428a627df8d71d7cfaa7c473e28d0548/Threshold_based/H100/additional_thresholds/success_rate), and
[the second extension's 960 episodes](https://github.com/MyeongHyeonCho/3FLOOR/tree/5856edde89032a9edafedc272d8c5619074f6775/Threshold_based/H100/additional_thresholds/round2/success_rate).
Each threshold condition is paired to the original dense evaluation for the same model.

- [GR00T combined success summary](gr00t-robocasa/success_summary.csv) and [per-task table](gr00t-robocasa/success_by_task.csv)
- [Xiaomi combined success summary](xiaomi-robocasa/success_summary.csv) and [per-task table](xiaomi-robocasa/success_by_task.csv)
- [CoCo Style figures](figures/) and [figure provenance](figures/figure_generation_report.json)
- [Pinned threshold maps](https://github.com/MyeongHyeonCho/3FLOOR/tree/3fcfede8341a8c01b957addd3d16bbf7876b44d2/Threshold_based/H100/additional_thresholds/step_0.10), [combined map verification](map-verification.json),
  [execution schedule](additional-schedule.json), and [run plan](plan.json)

## Verify and unpack

Run these commands from this directory after checking out the repository. The model archives contain all 960 new per-episode records.

```sh
sha256sum -c SHA256SUMS
cat raw/gr00t-robocasa.tar.gz.part-* | tar -xz
cat raw/xiaomi-robocasa.tar.gz.part-* | tar -xz
cat raw/diagnostics.tar.gz.part-* | tar -xz
sha256sum -c RAW_SHA256SUMS
```
