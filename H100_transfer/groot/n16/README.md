# GR00T N1.6 LIBERO

This experiment uses a single community fine-tune for both LIBERO suites. The model card documents training on all four LIBERO suites. The two model shards and their expected Hub SHA-256 values are listed in `protocol.json`. The copy of NVIDIA’s N1.6 implementation in `upstream/` supports a seeded CPU Gaussian at the normal initial-noise entry point. All subsequent model operations use the checkpoint’s existing inference path. [Checkpoint](https://huggingface.co/0xAnkitSingh/GR00T-N1.6-LIBERO/tree/d690a226ad06e81736786f56cf879d2ed1dd3f0f) · [NVIDIA source](https://github.com/NVIDIA/Isaac-GR00T/tree/ead52833afbbf4243f8cd5e7664f48a94de03b19)

The original 3FLOOR archive imports a sibling `run_rollouts.py` that its publisher omitted. This runner exercises the pinned LeRobot `LiberoEnv` with one fixed initial state per episode, ten settling actions, relative control, both 256×256 cameras, the original seed formulas and the environment’s success flag. `lerobot_libero_cbc8bfb2.py` is the unmodified upstream file. `sim_env.py` replaces its single observation type import to run in the isolated simulator environment. GR00T uses the model’s native state packing, image orientation and gripper conversion. [LeRobot wrapper](https://github.com/huggingface/lerobot/blob/cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29/src/lerobot/envs/libero.py) · [GR00T LIBERO conversion](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/gr00t/eval/sim/LIBERO/libero_env.py)

Each condition covers 100 Spatial episodes and 60 LIBERO-10 episodes. Spatial uses all ten tasks and initial states 0–9. LIBERO-10 uses tasks 0, 8 and 9 with initial states 0–19. The rollout executes ten actions per query and stops at 280 or 520 environment steps. On a successful final action it reads `is_success` from the terminal observation information. The baseline explicitly uses ten denoising evaluations to match 3FLOOR. The checkpoint default is four. Physical action decoding gives 16×7 values from a 50×128 latent tensor. The model directory above the present `n16/` contains a superseded N1.7 run and its results belong to a separate experiment.

```bash
cd /data1/myeonghyeon_cho/3floor-eval/groot/n16
source environment.sh
"$GROOT_PYTHON" checksum.py
"$GROOT_PYTHON" run_libero.py --phase calibration --configs base10
"$GROOT_PYTHON" run_libero.py --phase remainder --configs base10
"$GROOT_PYTHON" run_libero.py --configs S6 S4 U_r4
```

Calibration uses `observations/` and one `complete.json` marker for each of the 35 baseline episodes. Its derived maps are compatible with `run_libero.py --configs M_40 M_60`. The evaluation appends each completed episode under `results/libero/{condition}/{suite}/episodes.jsonl`. Rerunning the same command resumes after the last recorded episode. Use `verify_records.py` to validate coverage and paired outcomes. A partial count is available via `--partial`.

The timing array in each episode covers preprocessing inside the GR00T policy, neural inference and action decoding with synchronization. It excludes simulator rendering, interprocess transport and advance to the next action. Jobs sharing the RTX 5090 affect these timings.
