---
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
tags:
- robotics
- gr00t
- imitation-learning
---

# gr00t-n1.7-robocasa-bc2-30k

Fine-tuned GR00T N1.7 policy checkpoint. Stage: RoboCasa BC2. This stage completed 30,000 optimizer steps with seed 42. This is a policy checkpoint, without a critic head.

Batch size: 32. Tasks: CoffeeSetupMug, PnPCounterToMicrowave, PnPMicrowaveToCounter, TurnOffStove.
BC2 continues from the corresponding BC1 checkpoint; 30,000 steps refers to this second stage.

## Loading

Use the matching GR00T N1.7 training/evaluation implementation. Model weights, configuration, and available processor/normalization metadata are included. Optimizer states, intermediate checkpoints, and training logs are omitted.
