# H100 RoboCasa Kitchen 24 success rates

GR00T N1.6 and Xiaomi-Robotics-1 each ran the 24 Kitchen tasks with seeds 0–9 in every
dense and reuse condition. The success-rate cohort contains **2,400 episodes** across
10 conditions, with 240 episodes per condition. Outcomes are paired by task, seed, initial
simulator state, and instruction within each model.

Each of the eight frozen threshold maps was fitted to an episode-weighted empirical P10
of dense branch-output cosine similarity. The archive includes the original profile
records and samples for 48 episodes per model at seeds 100 and 101.

- [GR00T success summary](gr00t-robocasa/success_summary.csv) and [task breakdown](gr00t-robocasa/success_by_task.csv)
- [Xiaomi success summary](xiaomi-robocasa/success_summary.csv) and [task breakdown](xiaomi-robocasa/success_by_task.csv)
- [Success-rate figures](figures/), [CoCo Style metadata](figures/figure_generation_report.json), and [plot source](plot_success_rate.py)
- [Run plan](plan.json), [map verification](map-verification.json), and [profile parity](profile-parity.txt)
- [Public H100 bootstrap](../bootstrap/), [exact bootstrap provenance](bootstrap-provenance.json), [source revisions](source-revisions.txt), and [runtime versions](runtime-versions.txt)

## Verify and unpack

The archives contain all 2,400 per-episode success records and the 192 files from the
96 dense profiles. Run these commands from this directory after cloning the repository.

```sh
sha256sum -c SHA256SUMS
cat raw/gr00t-robocasa.tar.gz.part-* | tar -xz
cat raw/xiaomi-robocasa.tar.gz.part-* | tar -xz
cat raw/diagnostics.tar.gz.part-* | tar -xz
sha256sum -c RAW_SHA256SUMS
```
