# H100 RoboCasa Kitchen 24 additional thresholds

This release adds 1,920 success-only episodes in eight conditions on the same H100 NVL.
Each condition uses the 24 Kitchen tasks and seeds 0–9, for 240 paired episodes.
Combined reports and figures cover all 4,320 success-only episodes. Each new condition is paired
with the original same-model dense rollouts. The original 2,400 success episodes and 96 dense
profiling episodes remain in the [pinned base release](https://github.com/MyeongHyeonCho/3FLOOR/tree/f1ddc401a98c5bc8b90855e26cd4b1218d836bce/Threshold_based/H100/success_rate).

Execution order was GR00T Th 0.92 → Xiaomi Th 0.86 → GR00T Th 0.90 → Xiaomi Th 0.84 →
GR00T Th 0.88 → Xiaomi Th 0.82 → GR00T Th 0.86 → Xiaomi Th 0.80. The new maps use the
same published dense profiles and weighted empirical P10 rule.

- [GR00T combined success summary](gr00t-robocasa/success_summary.csv)
  and [per-task table](gr00t-robocasa/success_by_task.csv)
- [Xiaomi combined success summary](xiaomi-robocasa/success_summary.csv)
  and [per-task table](xiaomi-robocasa/success_by_task.csv)
- [CoCo Style figures](figures/) and [renderer provenance](figures/figure_generation_report.json)
- [Pinned added maps](https://github.com/MyeongHyeonCho/3FLOOR/tree/e88533ba7838cc3426ce7cd52fcd6b12ebb6d432/Threshold_based/H100/additional_thresholds),
  [combined map verification](map-verification.json),
  [added map verification](additional-map-verification.json), and [run plan](plan.json)

Per-task tables contain condition, suite, task, episode count, success count, and success rate (%).

## Verify and unpack

The two model archives contain the 1,920 new per-episode success-only records.
Use these commands from this publication directory after checking out the repository.

```sh
sha256sum -c SHA256SUMS
cat raw/gr00t-robocasa.tar.gz.part-* | tar -xz
cat raw/xiaomi-robocasa.tar.gz.part-* | tar -xz
cat raw/diagnostics.tar.gz.part-* | tar -xz
sha256sum -c RAW_SHA256SUMS
```
