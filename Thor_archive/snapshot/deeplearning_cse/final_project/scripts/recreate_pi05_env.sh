#!/usr/bin/env bash
# Recreate the small local overlay, explicitly reusing a compatible read-only
# Torch environment. This is not a portable standalone Torch installation.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 /path/to/existing/torch2.10-cu130-python3.10-env [new-overlay-path]" >&2
    exit 2
fi
READONLY_TORCH_ENV="$(realpath "$1")"
TARGET_ENV="${2:-$PROJECT_ROOT/environment/pi05}"
if [[ -e "$TARGET_ENV" ]]; then
    echo "Target already exists; choose a new overlay path: $TARGET_ENV" >&2
    exit 2
fi
test -f "$PROJECT_ROOT/vendor/openpi/src/openpi/models_pytorch/pi0_pytorch.py"
SOURCE_REV="$(git -C "$PROJECT_ROOT/vendor/openpi" rev-parse HEAD)"
test "$SOURCE_REV" = 215abfb217dbac7d5f1273282331b9b1866c0479
export CUDA_VISIBLE_DEVICES=''
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
uv venv --python "$READONLY_TORCH_ENV/bin/python" "$TARGET_ENV"
uv pip install --python "$TARGET_ENV/bin/python" --no-deps -r "$PROJECT_ROOT/environment/pi05_requirements.freeze.txt"
export PROJECT_ROOT READONLY_TORCH_ENV TARGET_ENV
"$TARGET_ENV/bin/python" - <<'PY'
import os
from pathlib import Path
import shutil
import sysconfig
r = Path(os.environ['PROJECT_ROOT'])
b = Path(os.environ['READONLY_TORCH_ENV'])
p = Path(sysconfig.get_paths()['purelib'])
base_sites = list(b.glob('lib/python3.10/site-packages'))
if len(base_sites) != 1:
    raise RuntimeError('Expected the documented Python 3.10 base environment')
paths = [base_sites[0], r/'vendor/openpi/src', r/'vendor/openpi/packages/openpi-client/src', r/'src']
(p/'readonly_base.pth').write_text('\n'.join(map(str, paths)) + '\n')
patch = r/'vendor/openpi/src/openpi/models_pytorch/transformers_replace'
for src in patch.rglob('*.py'):
    dst = p/'transformers'/src.relative_to(patch)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): dst.unlink()  # Never edit a uv hardlink/cache in place.
    shutil.copy2(src, dst)
PY
"$TARGET_ENV/bin/python" - <<'PY'
import pi05_adapter
import torch, transformers
assert torch.__version__ == '2.10.0+cu130', torch.__version__
assert transformers.__version__ == '4.53.2', transformers.__version__
assert not torch.cuda.is_initialized()
print('CPU-only environment import verified; no GPU initialized.')
PY
