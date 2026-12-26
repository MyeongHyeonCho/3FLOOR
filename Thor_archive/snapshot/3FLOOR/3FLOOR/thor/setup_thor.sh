#!/usr/bin/env bash
# Thor 환경 준비. 고정 커밋으로 lerobot + transformers를 설치하고 체크포인트를 받습니다.
# 사용: bash thor/setup_thor.sh   (venv는 thor/.venv 에 만듭니다)
# 먼저 aarch64/Thor용 CUDA torch를 설치해 두세요 (이 스크립트는 torch를 설치하지 않습니다).
set -euo pipefail
LEROBOT_COMMIT=cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29   # upstream huggingface/lerobot, 2026-03-04
TRANSFORMERS_COMMIT=dcddb970176382c0fcf4521b0c0e6fc15894dfe0  # fix/lerobot_openpi 브랜치
THOR_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$THOR_DIR")"

python3 -m venv "$THOR_DIR/.venv" --system-site-packages
source "$THOR_DIR/.venv/bin/activate"
python -m pip install -U pip

mkdir -p "$ROOT/third_party"
if [ ! -d "$ROOT/third_party/lerobot/.git" ]; then
  git clone https://github.com/huggingface/lerobot.git "$ROOT/third_party/lerobot"
fi
git -C "$ROOT/third_party/lerobot" fetch --quiet origin "$LEROBOT_COMMIT"
git -C "$ROOT/third_party/lerobot" checkout --quiet "$LEROBOT_COMMIT"
python -m pip install -e "$ROOT/third_party/lerobot"

python -m pip install "transformers @ git+https://github.com/huggingface/transformers.git@$TRANSFORMERS_COMMIT"

# 체크포인트 (HF 캐시). PaliGemma tokenizer는 gated이므로 HF 계정에서 라이선스 동의가 필요할 수 있습니다.
python -m pip install -U "huggingface_hub[cli]"
huggingface-cli download lerobot/pi05_libero_finetuned

python -c "import lerobot, transformers, torch; print('lerobot', lerobot.__version__ if hasattr(lerobot,'__version__') else '?', 'transformers', transformers.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "done. 다음: cd thor && bash run_all.sh max-autotune 50"
