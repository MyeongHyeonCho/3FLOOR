"""Apply 3FLOOR's eager, per-call attention/FFN branch reuse to GR00T N1.6."""
from collections import defaultdict


class ReuseController:
    def __init__(self, head):
        self.head = head
        self.dit = head.model
        self.blocks = self.dit.transformer_blocks
        self._original = {}
        self._step_hook = None
        self.configure(head.num_inference_timesteps)

    def configure(self, steps=10, plan=()):
        if steps < 1:
            raise ValueError("steps must be positive")
        for module, forward in self._original.items():
            module.forward = forward
        self._original.clear()
        if self._step_hook is not None:
            self._step_hook.remove()
            self._step_hook = None
        self.head.num_inference_timesteps = steps
        self.steps = steps
        self.plan = set()
        grouped = defaultdict(set)
        for step, layer, branch in plan:
            if not 0 < step < steps or not 0 <= layer < len(self.blocks) or branch not in ("attn", "mlp"):
                raise ValueError(f"Invalid reuse cell {(step, layer, branch)}")
            self.plan.add((step, layer, branch))
            grouped[(layer, branch)].add(step)
        if grouped:
            self._step_hook = self.dit.register_forward_pre_hook(self._advance)
        for (layer, branch), reuse_steps in grouped.items():
            module = self.blocks[layer].attn1 if branch == "attn" else self.blocks[layer].ff
            self._original[module] = module.forward
            module.forward = self._forward_branch(module.forward, (layer, branch), reuse_steps)
        self.begin(None)

    def _advance(self, module, args):
        self.step += 1
        if self.step >= self.steps:
            raise RuntimeError("begin(seed) must be called before each policy query")

    def _forward_branch(self, original, key, reuse_steps):
        def run(*args, **kwargs):
            if self.step in reuse_steps:
                self.reused += 1
                return self.cache[key]
            result = original(*args, **kwargs)
            self.cache[key] = result
            return result
        return run

    def begin(self, seed):
        self.head.paired_noise_tensor = None
        self.head.paired_noise_seeds = None
        self.head.paired_noise_seed = None if seed is None else int(seed)
        self.cache = {}
        self.reused = 0
        self.step = -1
