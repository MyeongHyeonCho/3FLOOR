# GR00T inference environment

`groot_requirements.freeze.txt` freezes the **nine packages installed in this task's overlay**. Torch and other existing dependencies are imported read-only through `groot/lib/python3.10/site-packages/base_runtime.pth`; the original environments are never modified. Effective model/runtime versions are also recorded in `research/groot_source_provenance.json` and every measured result.

The first base path is the same runtime used for π0.5:

```text
/home/myeonghyeon_cho/codex_prompt/flexpi_robotwin_profiling_20260908_102930/bulk/env/runtime_torch210/lib/python3.10/site-packages
/home/myeonghyeon_cho/cosmos-policy-runtime/venv/lib/python3.10/site-packages
```

The second path supplies optional dependencies absent from the first. The overlay pins Transformers/HF/tokenizers/diffusers/albumentations ahead of both bases. Effective core versions are Python 3.10.21, torch 2.10.0+cu130, torchvision 0.25.0+cu130, numpy 1.26.4, transformers 4.57.3, diffusers 0.35.1. This differs from the upstream Python 3.12/torch 2.9 default, and harmonizes torch/torchvision/numpy with the π0.5 measurements on this machine.

Recreate in this workspace, after preserving any existing task environment if needed:

```bash
cd /home/myeonghyeon_cho/deeplearning_cse/final_project
uv venv --python /home/myeonghyeon_cho/codex_prompt/flexpi_robotwin_profiling_20260908_102930/bulk/env/runtime_torch210/bin/python environment/groot
cat > environment/groot/lib/python3.10/site-packages/base_runtime.pth <<'EOF'
/home/myeonghyeon_cho/codex_prompt/flexpi_robotwin_profiling_20260908_102930/bulk/env/runtime_torch210/lib/python3.10/site-packages
/home/myeonghyeon_cho/cosmos-policy-runtime/venv/lib/python3.10/site-packages
EOF
uv pip install --python environment/groot/bin/python --no-deps -r environment/groot_requirements.freeze.txt
CUDA_VISIBLE_DEVICES='' nice -n 10 environment/groot/bin/python scripts/verify_groot_provenance.py
```

Large torch/CUDA packages are not copied into the task environment. CPU import and full checkpoint assignment were validated with `CUDA_VISIBLE_DEVICES=''`, two CPU threads, and nice 10; CUDA remained uninitialized. The GPU launcher is `scripts/run_groot.sh --wait`, which uses the shared GPU/task admission guard **before importing torch**. Actual execution belongs to the coordinating profiling process; no independent GPU job should bypass that guard.

The adapter runs BF16 eager Qwen vision/language SDPA and diffusers `AttnProcessor2_0` in both VL conditioning and DiT. A CPU configuration check cannot prove which CUDA SDPA kernel runs: the post-admission CUPTI trace is the source for actual kernel dispatch.
