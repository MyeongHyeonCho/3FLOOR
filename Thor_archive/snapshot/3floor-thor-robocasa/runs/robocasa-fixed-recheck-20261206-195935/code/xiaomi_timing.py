"""Same-call phase timing on the pinned Xiaomi RoboCasa24 policy."""

from math import isfinite
from time import perf_counter_ns


class XiaomiTiming:
    def __init__(self, torch, steps):
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in range(steps + 1)]
        self.steps = steps
        self.active = False
        self.completed = 0
        self.open_event = None
        self.client_begin_ns = self.client_end_ns = None

    def reset(self):
        self.completed = 0
        self.open_event = None
        self.client_begin_ns = self.client_end_ns = None
        self.active = True

    def _before(self, *, vlm):
        if not self.active:
            return
        if (self.completed == 0) != vlm or self.completed >= len(self.events) or self.open_event is not None:
            raise RuntimeError("Unexpected Xiaomi VLM or action DiT forward ordering")
        self.events[self.completed][0].record()
        self.open_event = "vlm" if vlm else "dit"

    def _after(self, *, vlm):
        if not self.active:
            return
        if self.open_event != ("vlm" if vlm else "dit"):
            raise RuntimeError("Unmatched Xiaomi VLM or action DiT forward")
        self.events[self.completed][1].record()
        self.completed += 1
        self.open_event = None

    def before_vlm(self, _module, _args):
        self._before(vlm=True)

    def after_vlm(self, _module, _args, _result):
        self._after(vlm=True)

    def before_dit(self, _module, _args):
        self._before(vlm=False)

    def after_dit(self, _module, _args, _result):
        self._after(vlm=False)

    def values(self):
        """Read timings after the caller synchronizes CUDA at E2E end."""
        self.active = False
        if self.completed != self.steps + 1 or self.open_event is not None:
            raise RuntimeError(f"Expected one VLM and {self.steps} DiT forwards; got {self.completed} forwards")
        if self.client_begin_ns is None or self.client_end_ns is None:
            raise RuntimeError("Xiaomi EvalClient request interval was not recorded")
        vlm_ms, *dit_step_ms = [start.elapsed_time(end) for start, end in self.events]
        if not all(isfinite(value) and value > 0 for value in (vlm_ms, *dit_step_ms)):
            raise RuntimeError("Xiaomi CUDA events returned an invalid interval")
        return {
            "vlm_ms": vlm_ms,
            "dit_ms": sum(dit_step_ms),
            "dit_step_ms": dit_step_ms,
            "vlm_to_dit_ms": self.events[0][1].elapsed_time(self.events[1][0]),
            "dit_between_steps_ms": [previous[1].elapsed_time(current[0])
                                     for previous, current in zip(self.events[1:], self.events[2:])],
            "client_begin_ns": self.client_begin_ns,
            "client_end_ns": self.client_end_ns,
        }


def attach(adapter, torch, stack):
    """Attach observational hooks without replacing any model forward path."""
    if adapter.action_module is not adapter.model.dit:
        raise RuntimeError("Xiaomi action module does not match the pinned adapter")
    timing = XiaomiTiming(torch, steps=5)
    # CUDA events are lazily initialized, so allocate them before timing starts.
    for start, end in timing.events:
        start.record()
        end.record()
    torch.cuda.synchronize()
    stack.callback(adapter.model.vlm.register_forward_pre_hook(timing.before_vlm).remove)
    stack.callback(adapter.model.vlm.register_forward_hook(timing.after_vlm).remove)
    stack.callback(adapter.model.dit.register_forward_pre_hook(timing.before_dit).remove)
    stack.callback(adapter.model.dit.register_forward_hook(timing.after_dit).remove)

    client = adapter.policy.client

    def timed_client(**kwargs):
        if not timing.active:
            return client(**kwargs)
        if timing.client_begin_ns is not None:
            raise RuntimeError("Expected one Xiaomi EvalClient request per prediction")
        timing.client_begin_ns = perf_counter_ns()
        response = client(**kwargs)
        timing.client_end_ns = perf_counter_ns()
        return response

    adapter.policy.client = timed_client
    stack.callback(setattr, adapter.policy, "client", client)
    return timing
