"""Official openpi pi0.5, real GCS weights, eager PyTorch profiling adapter.

JAX is used only for CPU Orbax deserialization.  GPU ownership is enforced by the
caller; importing this module never initializes CUDA.  No randomized model
parameters survive loading: unused language output heads are removed, and the
remaining forward-path state_dict must load strictly.
"""
from __future__ import annotations

import ast
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
# The available Thor-compatible Torch wheel uses Python 3.10. Upstream's
# download metadata uses the 3.11 spelling of the identical UTC singleton.
if not hasattr(datetime, 'UTC'):
    datetime.UTC = datetime.timezone.utc

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/openpi'
SOURCE_SHA = '215abfb217dbac7d5f1273282331b9b1866c0479'
IMAGE_KEYS = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')


def _upstream_converter_functions():
    """Execute two unmodified upstream conversion functions, avoiding CLI imports."""
    path = SOURCE / 'examples/convert_jax_model_to_pytorch.py'
    tree = ast.parse(path.read_text())
    names = {'slice_paligemma_state_dict', 'slice_gemma_state_dict'}
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {'torch': torch, 'np': np}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def _load_official_weights(checkpoint: Path, config):
    from flax.nnx import traversals
    from openpi.models import model as model_lib
    from openpi.models import gemma
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    print('Restoring official pi05 Orbax checkpoint on CPU...', flush=True)
    params = model_lib.restore_params(checkpoint / 'params', restore_type=np.ndarray, dtype='float32')
    functions = _upstream_converter_functions()
    pg_config = SimpleNamespace(
        vision_config=SimpleNamespace(hidden_size=1152, num_hidden_layers=27),
        text_config=SimpleNamespace(hidden_size=2048, num_hidden_layers=18, num_attention_heads=8, head_dim=256),
    )
    vlm, expert = functions['slice_paligemma_state_dict'](
        traversals.flatten_mapping(params.pop('PaliGemma'), sep='/'), pg_config)
    action = functions['slice_gemma_state_dict'](
        expert, gemma.get_config('gemma_300m'), num_expert=1, checkpoint_dir=str(checkpoint), pi05=True)
    state = {**vlm, **action}
    for name in ('action_in_proj', 'action_out_proj', 'time_mlp_in', 'time_mlp_out'):
        values = params.pop(name)
        for key, suffix in (('kernel', 'weight'), ('bias', 'bias')):
            value = values[key]
            if isinstance(value, dict): value = value['value']
            state[name + '.' + suffix] = torch.from_numpy(value).T if key == 'kernel' else torch.from_numpy(value)
    if params: raise RuntimeError(f'Unconverted checkpoint groups: {list(params)}')

    # Meta construction avoids random-initialized CPU memory and unused output
    # heads (they are never called by sample_actions).  The original converter
    # leaves the expert lm_head random; it has no role in flow-matching inference.
    with torch.device('meta'):
        model = PI0Pytorch(config)
    model.paligemma_with_expert.paligemma.lm_head = torch.nn.Identity()
    model.paligemma_with_expert.gemma_expert.lm_head = torch.nn.Identity()
    model.load_state_dict(state, strict=True, assign=True)
    # Nonpersistent buffers are absent from the checkpoint. Recreate them with
    # the upstream constructors on CPU before moving the loaded model anywhere.
    pg = model.paligemma_with_expert.paligemma
    embeddings = pg.model.vision_tower.vision_model.embeddings
    embeddings.position_ids = torch.arange(embeddings.position_ids.shape[-1]).expand((1, -1))
    for language in (pg.language_model, model.paligemma_with_expert.gemma_expert.model):
        language.rotary_emb = type(language.rotary_emb)(config=language.config, device='cpu')
    model.paligemma_with_expert.to_bfloat16_for_selected_params(config.dtype)
    del state, vlm, action, expert, params
    gc.collect()
    if any(p.is_meta for p in model.parameters()): raise RuntimeError('Unloaded meta parameter')
    if any(b.is_meta for b in model.buffers()): raise RuntimeError('Uninitialized meta buffer')
    return model


class Pi05Adapter:
    def __init__(self, checkpoint: str, device='cuda', **options):
        from openpi.models.pi0_config import Pi0Config
        from openpi.models import tokenizer
        from openpi import transforms
        from openpi.shared import normalize
        from openpi.policies.droid_policy import DroidInputs, DroidOutputs
        import sentencepiece

        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint).resolve()
        self.config = Pi0Config(pi05=True, pytorch_compile_mode=None)
        self.model = _load_official_weights(self.checkpoint, self.config).to(self.device).eval()
        self.tokenizer = tokenizer.PaligemmaTokenizer.__new__(tokenizer.PaligemmaTokenizer)
        self.tokenizer._max_len = self.config.max_token_len
        self.tokenizer._tokenizer = sentencepiece.SentencePieceProcessor(
            model_file=str(ROOT / 'checkpoints/paligemma_tokenizer.model'))
        stats = normalize.load(self.checkpoint / 'assets/droid')
        self.input_transforms = transforms.compose([
            DroidInputs(self.config.model_type),
            transforms.Normalize(stats, use_quantiles=True),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(self.tokenizer, discrete_state_input=True),
            transforms.PadStatesAndActions(self.config.action_dim),
        ])
        self.output_transforms = transforms.compose([
            transforms.Unnormalize(stats, use_quantiles=True), DroidOutputs(),
        ])
        # Dispatch only adds explicit semantic timing boundaries. Tensor math is
        # the untouched official forward implementation in both branches.
        self._transformer_forward = self.model.paligemma_with_expert.forward
        self.model.paligemma_with_expert.forward = self._dispatch_transformer
        self.case = None
        self.prepare_case()

    def _dispatch_transformer(self, *args, **kwargs):
        if kwargs['inputs_embeds'][1] is None:
            return self.prefix_forward(*args, **kwargs)
        return self.expert_forward(*args, **kwargs)

    def prefix_forward(self, *args, **kwargs):
        return self._transformer_forward(*args, **kwargs)

    def expert_forward(self, *args, **kwargs):
        return self._transformer_forward(*args, **kwargs)

    def prepare_case(self, num_cameras=2, batch_size=1, steps=10, seed=20261024, **options):
        if num_cameras not in (1, 2, 3): raise ValueError('num_cameras must be 1, 2, or 3')
        if batch_size < 1 or steps < 1: raise ValueError('batch_size and steps must be positive')
        rng = np.random.default_rng(seed)
        self.raw_examples = []
        for _ in range(batch_size):
            self.raw_examples.append({
                'observation/exterior_image_1_left': rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
                'observation/wrist_image_left': rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
                'observation/joint_position': np.array([0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0], dtype=np.float32),
                'observation/gripper_position': np.array([0.5], dtype=np.float32),
                'prompt': 'Pick up the red block and place it in the bowl.',
            })
        self.third_images = rng.integers(0, 256, (batch_size, 224, 224, 3), dtype=np.uint8)
        self.steps = int(steps)
        self.num_cameras = int(num_cameras)
        self.batch_size = int(batch_size)
        torch.manual_seed(seed)
        self.case = {
            'num_cameras': num_cameras, 'active_cameras': num_cameras,
            'computed_image_slots': 3, 'padded_image_slots': 3 - num_cameras,
            'image_masks': [i < num_cameras for i in range(3)],
            'batch_size': batch_size, 'steps': steps, 'seed': seed,
            'image_shape_each': [batch_size, 3, 224, 224],
            'vision_tokens_each': 256, 'vision_tokens_total': 768,
            'prompt_padded_length': 200, 'prefix_padded_length': 968,
            'action_horizon': 50, 'model_action_dim': 32, 'robot_action_dim': 8,
            'input_kind': 'seeded synthetic RGB, fixed DROID state, real text tokenization',
            'camera_sweep_semantics': 'attention-mask ablation only: official preprocessing always encodes all three image slots',
            'noise': 'fresh native torch normal each call, seeded once per case',
        }
        preview = self.preprocess()
        self.case['prompt_valid_lengths'] = preview['tokenized_prompt_mask'].sum(axis=1).tolist()
        return dict(self.case)

    def preprocess(self):
        import jax
        examples = []
        for index, raw in enumerate(self.raw_examples):
            x = self.input_transforms(dict(raw))
            for slot, name in enumerate(IMAGE_KEYS):
                x['image_mask'][name] = np.bool_(slot < self.num_cameras)
                if slot >= self.num_cameras: x['image'][name] = np.zeros_like(x['image'][name])
            if self.num_cameras == 3: x['image']['right_wrist_0_rgb'] = self.third_images[index]
            examples.append(x)
        return jax.tree.map(lambda *xs: np.stack(xs, axis=0), *examples)

    def to_device(self, inputs):
        import jax
        return jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self.device), inputs)

    def make_observation(self, inputs):
        from openpi.models.model import Observation
        return Observation.from_dict(inputs)

    def to_host(self, state, actions):
        return {'state': state.detach().cpu().numpy(), 'actions': actions.detach().cpu().numpy()}

    def postprocess(self, outputs):
        return self.output_transforms(outputs)['actions']

    @torch.inference_mode()
    def run(self):
        inputs = self.to_device(self.preprocess())
        observation = self.make_observation(inputs)
        actions = self.model.sample_actions(self.device, observation, num_steps=self.steps)
        return self.postprocess(self.to_host(inputs['state'], actions))

    def stage_targets(self):
        return [
            (self, 'preprocess', 'cpu_preprocessing'),
            (self, 'to_device', 'host_to_device'),
            (self, 'make_observation', 'image_uint8_to_float'),
            (self.model, 'sample_actions', 'policy_forward'),
            (self.model, 'sample_noise', 'sample_noise'),
            (self.model, '_preprocess_observation', 'prepare_images'),
            (self.model, 'embed_prefix', 'embed_prefix'),
            (self.model.paligemma_with_expert, 'embed_image', 'vision_encoder'),
            (self.model.paligemma_with_expert, 'embed_language_tokens', 'text_embedding'),
            (self, 'prefix_forward', 'vlm_prefill'),
            (self.model, 'denoise_step', 'denoise_step'),
            (self.model, 'embed_suffix', 'action_time_embedding'),
            (self, 'expert_forward', 'action_transformer'),
            (self, 'to_host', 'device_to_host'),
            (self, 'postprocess', 'cpu_postprocessing'),
        ]

    def describe(self):
        from collections import Counter
        import transformers
        manifest = self.checkpoint / 'gcs_manifest.json'
        dtypes = Counter()
        for p in self.model.parameters(): dtypes[str(p.dtype)] += p.numel()
        return {
            'model': 'pi0.5', 'checkpoint_variant': 'official pi05_base',
            'checkpoint': str(self.checkpoint),
            'checkpoint_url': 'gs://openpi-assets/checkpoints/pi05_base',
            'checkpoint_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'source_repository': 'https://github.com/Physical-Intelligence/openpi',
            'source_sha': SOURCE_SHA, 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': str(self.device), 'parameter_count': sum(p.numel() for p in self.model.parameters()),
            'parameter_elements_by_dtype': dict(dtypes),
            'compile': False,
            'attention': {'vlm': 'eager', 'action_expert': 'eager',
                          'vision': self.model.paligemma_with_expert.paligemma.config.vision_config._attn_implementation},
            'weight_loading': 'Official Orbax -> unmodified upstream conversion functions in RAM -> strict=True; no random forward parameters',
            'removed_unused_modules': ['paligemma.lm_head', 'gemma_expert.lm_head'],
            'normalization': 'official pi05_base/assets/droid quantiles; action first 8 dims',
            'measurement_scope': 'CPU input transforms + H2D + native sample_actions + D2H + output transforms; excludes loading, environment, camera capture, RPC',
            'important_limits': [
                'Base checkpoint measured on synthetic inputs; no robot task success evaluated.',
                'Openpi release implements flow-matching head only, not high-level semantic subtask generation.',
                'Native GPU scalar while-loop control can synchronize each denoising step.',
                'Masked cameras still run the complete vision encoder in official PyTorch source.',
                'Unused token-output heads removed to avoid random non-forward parameters and extra memory.',
                'Python 3.10 datetime.UTC alias supplied for upstream download metadata; model math unchanged.',
            ],
            'case': self.case,
        }


def build_adapter(checkpoint: str, device='cuda', **options):
    return Pi05Adapter(checkpoint, device=device, **options)
