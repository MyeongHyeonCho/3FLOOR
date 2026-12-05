"""One dense π0.5 LIBERO Spatial episode, using the 3FLOOR model and processors."""
from datetime import datetime, timezone
import json
from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from safetensors.torch import load_file
from safetensors import safe_open
import torch
from transformers import GemmaTokenizer
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05 import processor_pi05  # registers the state tokenizer step

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIM = ROOT / 'groot/n16'
sys.path.insert(0, str(ROOT))
from cosine_pilot import BranchCosineRecorder

TOKENIZER = '/data/calvin/wam_denoising_sweeps/cache/openpi/big_vision/paligemma_tokenizer.model'
CKPT = HERE / 'runtime/checkpoint'


def annotate_archived_comparison(meta):
    archive = ROOT / 'source/3FLOOR/results/stage3/base10/episodes.jsonl'
    episodes = [json.loads(line) for line in archive.read_text().splitlines()]
    ref, = [e for e in episodes if (e['suite'], e['task'], e['init']) == ('libero_spatial', 0, 0)]
    meta.update(calls=meta['n_calls'], sample_rows=meta['n_calls'] * 18 * 2 * 45,
                checkpoint_sha256='877b3ec1130548b69af7f8aeef3ec9d3fc7738040f0b9beb490857ec970997ae',
                saved_checkpoint_weight_tensors=812, restored_tied_weight_aliases=1,
                archived_stage3_base10=str(archive.relative_to(ROOT)),
                same_outcome_and_length_as_archived_stage3=all(
                    meta[k] == ref[k] for k in ('success', 'env_steps', 'n_calls', 'seed')))


def init_policy():
    cfg = PreTrainedConfig.from_pretrained(CKPT)
    cfg.compile_model = False
    cfg.n_action_steps = 10
    cfg.device = 'cuda'
    cfg.pretrained_path = str(CKPT)
    assert cfg.num_inference_steps == 10
    policy = PI05Policy(cfg)
    state = load_file(str(CKPT / 'model.safetensors'))
    with safe_open(str(CKPT / 'model.safetensors'), framework='pt') as f:
        for alias, source in f.metadata().items():
            assert alias not in state and source in state
            a, b = policy.get_parameter(alias), policy.get_parameter(source)
            assert a.shape == b.shape == state[source].shape
            assert a.data_ptr() == b.data_ptr()
            state[alias] = state[source]
    keys = policy._fix_pytorch_state_dict_keys(state, cfg)
    remapped = {k if k.startswith('model.') else 'model.' + k: v for k, v in keys.items()}
    incompatible = policy.load_state_dict(remapped, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    print(f'Strictly loaded {len(remapped)} checkpoint tensors', flush=True)
    policy.eval()
    tokenizer = GemmaTokenizer(vocab_file=TOKENIZER)
    samples = torch.load(ROOT / 'source/3FLOOR/thor/sample_obs.pt', weights_only=False)
    for record in samples:
        obs = record['inputs']
        tokens = tokenizer(obs['task'], max_length=200, padding='max_length', truncation=True, return_tensors='pt')
        assert torch.equal(tokens.input_ids, obs['observation.language.tokens'])
        assert torch.equal(tokens.attention_mask.bool(), obs['observation.language.attention_mask'])
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=CKPT, preprocessor_overrides={
        'tokenizer_processor': {'tokenizer': tokenizer}, 'device_processor': {'device': 'cuda'},
        'rename_observations_processor': {'rename_map': {}}})
    env_pre, env_post = make_env_pre_post_processors(LiberoEnv(task='libero_spatial',task_ids=[0]), cfg)
    return policy, pre, post, env_pre, env_post, len(remapped)


def get_inputs(raw, env_pre, pre):
    source = {'pixels': {'image': raw['image'][None], 'image2': raw['wrist'][None]},
              'robot_state': {'eef': {'pos': raw['pos'][None], 'quat': raw['quat'][None]},
                              'gripper': {'qpos': raw['gripper'][None]}}}
    obs = preprocess_observation(source)
    obs['task'] = [raw['prompt']]
    return pre(env_pre(obs))


def main():
    start = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(1000)
    np.random.seed(1000)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    # Use FP32 for the recorder's cosine dot products on the GPU.
    torch.backends.cuda.matmul.allow_tf32 = False
    policy, pre, post, env_pre, env_post, num_weights = init_policy()
    layers = policy.model.paligemma_with_expert.gemma_expert.model.layers
    assert len(layers) == 18
    modules = [(i, branch, module) for i, block in enumerate(layers)
               for branch, module in [('attn', block.self_attn.o_proj), ('mlp', block.mlp)]]
    con, child = Pipe()
    env = {**os.environ, 'PYTHONPATH': f'{SIM}/cache/sim-overlay:{SIM}'}
    sim = subprocess.Popen([os.environ['SIM_PYTHON'], str(SIM/'simulation.py'), str(child.fileno())],
                           env=env, pass_fds=[child.fileno()])
    child.close()
    calls = []
    try:
        con.send(('libero_spatial', 0, 0, 1000, False))
        t0 = time.perf_counter()
        with BranchCosineRecorder(modules, 10, HERE/'samples.csv') as rec:
            predict = rec.wrap(policy.predict_action_chunk)
            while True:
                status = con.recv()
                if isinstance(status, dict): raise RuntimeError(status['error'])
                raw, step, max_steps, done, success, _ = status
                if done: break
                prompt = raw['prompt']
                calls.append(step)
                seed = 1000000 + len(calls) - 1
                noise = torch.randn(1,50,32,generator=torch.Generator().manual_seed(seed)).cuda()
                with torch.inference_mode():
                    batch = get_inputs(raw, env_pre, pre)
                    chunk = predict(batch, noise=noise)
                    assert chunk.shape == (1,50,7) and torch.isfinite(chunk).all()
                    actions = torch.stack([env_post({'action': post(a)})['action'][0] for a in chunk[:, :10].transpose(0,1)])
                con.send(actions.cpu().numpy())
                print(f'call={len(calls)} step={step} prompt={prompt}', flush=True)
        elapsed = time.perf_counter()-t0
    finally:
        try: con.send(None)
        except (BrokenPipeError,EOFError): pass
        con.close()
        try: sim.wait(timeout=20)
        except subprocess.TimeoutExpired: sim.terminate(); sim.wait()
    meta = {'model':'π0.5','benchmark':'LIBERO Spatial','suite':'libero_spatial','task':0,'init':0,'seed':1000,
            'task_description':prompt,'source':'new dense closed-loop rollout','checkpoint':'lerobot/pi05_libero_finetuned',
            'checkpoint_revision':'7152f13e34c6c115d808aea0e5d08aca74eac14b','checkpoint_tensors_strictly_loaded':num_weights,
            'lerobot_commit':'cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29','transformers_commit':'dcddb970176382c0fcf4521b0c0e6fc15894dfe0',
            'tokenizer':TOKENIZER,'archived_token_validation':'All token IDs, pads and masks matched on all three archived π0.5 examples.',
            'steps':10,'layers':18,'n_calls':len(calls),'observations':len(calls),'env_steps':step,'max_env_steps':max_steps,
            'success':bool(success),'outcome':'success' if success else 'failure','call_env_steps':calls,'execution_horizon':10,
            'branch_points':{'attn':'GemmaAttention.o_proj output before gated residual','mlp':'GemmaMLP output before gated residual'},
            'step_pairs':'all 45 unordered denoising-step pairs per layer and branch, earliest step first',
            'branch_shape':[1,50,1024],'cosine_reduction':'FP32 flattened action-token and feature dimensions; TF32 disabled',
            'simulator':str(SIM/'sim_env.py'),'device':torch.cuda.get_device_name(),'torch':torch.__version__,
            'started_utc':start,'finished_utc':datetime.now(timezone.utc).isoformat(),'rollout_s':elapsed}
    annotate_archived_comparison(meta)
    out=HERE/'metadata.json'; temp=out.with_suffix('.tmp'); temp.write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n');temp.replace(out)
    print(json.dumps(meta,ensure_ascii=False))

if __name__=='__main__': main()
