#!/bin/bash
# exp4 V4 SR runner: bash run_sr.sh <gpu 0|1> <cap GiB> <config...>   (use_gpu handles the CUDA/EGL order)
G=$1; CAP=$2; shift 2
source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1
use_gpu $G > /dev/null
export EXP4_GPU=$G EXP2_GPU=$G HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 EXP2_MEM_CAP_GIB=$CAP
cd ${PROJECT_ROOT}/exp4_vlm
python -u sr_vlm.py "$@"
