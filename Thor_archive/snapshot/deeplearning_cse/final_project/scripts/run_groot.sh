#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NO_ALBUMENTATIONS_UPDATE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${TASK_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd -- "$TASK_ROOT"
# profile_model.py applies the shared busy-GPU/task guard before importing torch.
exec nice -n 10 "$TASK_ROOT/environment/groot/bin/python" "$TASK_ROOT/scripts/profile_model.py" groot_n17 "$@"
