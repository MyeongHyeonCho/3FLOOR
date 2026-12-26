# Thor execution environment

- `platform.txt` records the OS, kernel, Jetson Linux release, NVMe filesystem, and GPU family.
- `power-and-clocks.json` records board power mode, temperature, and clock state at the start and end of formal measurement. The clock readings come from NVIDIA SMI and Linux devfreq.
- `tegrastats.log.gz` contains the original one-second telemetry samples.
- `measurement-settings.json` records the replay settings and environment flags.
- `software/` includes the recorded package freezes, the version inventory visible to the π0.5 interpreter, and simulator build evidence. The π0.5 interpreter inherited some packages, including CUDA PyTorch, from the base environment.
- `smoke/` records CUDA, BF16 and model validation, the NVIDIA EGL simulator test, and the final validation counts.

`thor-run-host` and `thor-run-gpu` identify the same host and device throughout the public data. Paths marked `${HOME}`, `${TH_PROJECT}`, or `${TH_RUN}` refer to local paths in the original environment. The checkpoint revisions, checksums, and source patches are in [provenance](../provenance/).
