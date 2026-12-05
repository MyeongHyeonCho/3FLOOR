#!/bin/bash
# exp4 runner: GPU1 (physical index 1, use_gpu handles the CUDA/EGL order), HF offline. Usage: bash run_v.sh <v1.py args>
source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1
use_gpu 1 > /dev/null
export EXP4_GPU=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 EXP2_MEM_CAP_GIB=${EXP2_MEM_CAP_GIB:-18}  # GPU1 shared with another user since 22:35
cd ${PROJECT_ROOT}/exp4_vlm
python -u v1.py "$@"
