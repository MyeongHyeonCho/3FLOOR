"""Same-call CUDA timing for π0.5's eager LIBERO reuse path.

The VLM interval covers the prefix embedding and PaliGemma KV-cache pass.
Each Action interval covers the Gemma expert forward for one denoising step,
matching the original standalone LIBERO Action measurement boundary. The
denoising loop's suffix setup and output projection remain in the E2E time.
"""
from math import isfinite


class PiTiming:
    def __init__(self, torch, steps):
        self.prefix = self._events(torch)
        self.expert = [self._events(torch) for _ in range(steps)]
        self.active = False
        self.prefix_done = False
        self.expert_count = 0

    @staticmethod
    def _events(torch):
        return tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))

    def reset(self):
        self.active = True
        self.prefix_done = False
        self.expert_count = 0

    def measure_prefix(self, forward, *args, **kwargs):
        if not self.active:
            return forward(*args, **kwargs)
        if self.prefix_done:
            raise RuntimeError("Expected one π0.5 PaliGemma prefix per policy call")
        before, after = self.prefix
        before.record()
        output = forward(*args, **kwargs)
        after.record()
        self.prefix_done = True
        return output

    def measure_expert(self, forward, *args, **kwargs):
        if not self.active:
            return forward(*args, **kwargs)
        if not self.prefix_done or self.expert_count >= len(self.expert):
            raise RuntimeError("Unexpected π0.5 Gemma expert forward ordering")
        before, after = self.expert[self.expert_count]
        before.record()
        output = forward(*args, **kwargs)
        after.record()
        self.expert_count += 1
        return output

    def values(self):
        """Read completed CUDA events after the caller synchronizes at E2E end."""
        self.active = False
        if not self.prefix_done or self.expert_count != len(self.expert):
            raise RuntimeError(
                f"Expected one π0.5 prefix and {len(self.expert)} expert forwards. "
                f"Recorded prefix={self.prefix_done}, forwards={self.expert_count}."
            )
        before, after = self.prefix
        prefix_ms = before.elapsed_time(after)
        expert_ms = [before.elapsed_time(after) for before, after in self.expert]
        if not all(isfinite(value) and value > 0 for value in (prefix_ms, *expert_ms)):
            raise RuntimeError("π0.5 CUDA events returned an invalid duration")
        return {"vlm_ms": prefix_ms, "dit_ms": sum(expert_ms), "dit_step_ms": expert_ms}


def attach(policy, torch, stack):
    """Attach until stack exit. Configure the reuse map after calling attach."""
    import pi05_reuse_map as reuse

    model = policy.model
    gemma = model.paligemma_with_expert.gemma_expert.model
    steps = policy.config.num_inference_steps
    if steps != 10 or len(gemma.layers) != 18:
        raise ValueError("Expected the native π0.5 ten-step, 18-layer expert")
    meter = PiTiming(torch, steps)
    make_prefix = reuse.make_prefix_fn
    expert_forward = reuse._expert_forward

    def timed_make_prefix(target_model):
        forward = make_prefix(target_model)
        if target_model is not model:
            return forward

        def timed_prefix(*args, **kwargs):
            return meter.measure_prefix(forward, *args, **kwargs)

        return timed_prefix

    def timed_expert(target_gemma, *args, **kwargs):
        if target_gemma is not gemma:
            return expert_forward(target_gemma, *args, **kwargs)
        return meter.measure_expert(expert_forward, target_gemma, *args, **kwargs)

    stack.callback(setattr, reuse, "make_prefix_fn", make_prefix)
    stack.callback(setattr, reuse, "_expert_forward", expert_forward)
    reuse.make_prefix_fn = timed_make_prefix
    reuse._expert_forward = timed_expert
    return meter
