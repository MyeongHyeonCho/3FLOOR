"""Measure the LIBERO GR00T VLM and action DiT on the same policy call."""

from math import isfinite


class Timer:
    """Record current-stream CUDA events while the original policy executes."""

    def __init__(self, policy, torch, stack):
        model = policy.model
        head = model.action_head
        dit = head.model
        if head.num_inference_timesteps != 4 or len(dit.transformer_blocks) != 32:
            raise ValueError("Expected the native GR00T LIBERO four-step DiT")

        self.cuda = torch.cuda
        self.stream = self.cuda.current_stream()
        self.events = {
            name: [(self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True))
                   for _ in range(calls)]
            for name, calls in (("vlm", 1), ("action_head", 1), ("dit", 4))
        }
        self.counts = None
        self._wrap(model.backbone, "forward", "vlm", stack)
        self._wrap(head, "get_action", "action_head", stack)
        self._wrap(dit, "forward", "dit", stack)

    def reset(self):
        """Arm the meter for a single next policy call."""
        self.counts = dict.fromkeys(self.events, 0)

    def _wrap(self, obj, attr, stage, stack):
        original = getattr(obj, attr)
        if attr in vars(obj):
            stack.callback(setattr, obj, attr, vars(obj)[attr])
        else:
            stack.callback(delattr, obj, attr)

        def forward(*args, **kwargs):
            if self.counts is None:
                return original(*args, **kwargs)
            index = self.counts[stage]
            if index >= len(self.events[stage]) or self.cuda.current_stream() != self.stream:
                raise RuntimeError(f"Unexpected GR00T {stage} invocation or CUDA stream")
            start, stop = self.events[stage][index]
            start.record(self.stream)
            result = original(*args, **kwargs)
            stop.record(self.stream)
            self.counts[stage] += 1
            return result

        setattr(obj, attr, forward)

    def values(self):
        """Read event durations after the caller's normal end-of-call sync."""
        if self.counts is None or any(self.counts[stage] != len(events)
                                      for stage, events in self.events.items()):
            raise RuntimeError(f"Invalid GR00T stage call counts: {self.counts}")
        self.counts = None
        elapsed = {
            stage: [start.elapsed_time(stop) for start, stop in events]
            for stage, events in self.events.items()
        }
        if any(not isfinite(value) or value <= 0 for times in elapsed.values() for value in times):
            raise RuntimeError(f"Invalid GR00T CUDA times: {elapsed}")
        return {
            "vlm_ms": elapsed["vlm"][0],
            "dit_ms": sum(elapsed["dit"]),
            "dit_step_ms": elapsed["dit"],
            "action_head_ms": elapsed["action_head"][0],
        }


def attach(policy, torch, stack):
    """Attach to the original LIBERO predictor's policy until stack exit."""
    return Timer(policy, torch, stack)
