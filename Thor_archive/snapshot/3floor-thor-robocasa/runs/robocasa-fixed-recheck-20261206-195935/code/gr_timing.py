"""Measure the GR00T RoboCasa24 VLM and DiT in the same policy call.

The pinned Gr00tN1d6.get_action prepares inputs, calls the backbone once,
and calls action_head.get_action. The head invokes the DiT four times.
CUDA events use the policy stream without synchronizing inside the call.
The two host timers measure time inside the named Python calls, including
any implicit waits. They are not GPU timings and can overlap GPU work.
"""
from time import perf_counter_ns


class Timer:
    def __init__(self, adapter, torch, stack):
        model = adapter.policy.model
        head = model.action_head
        if adapter.action_module is not head.model or len(head.model.transformer_blocks) != 32:
            raise ValueError("Unexpected GR00T model or action Transformer")
        if adapter.steps != 4 or head.num_inference_timesteps != adapter.steps:
            raise ValueError("Expected the native GR00T four-step action head")
        pairs = {"vlm": 1, "dit": adapter.steps, "action_head": 1}
        self.events = {
            name: [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                   for _ in range(count)]
            for name, count in pairs.items()
        }
        self.reset()
        self._hook_module(model.backbone, "vlm", stack)
        self._hook_module(adapter.action_module, "dit", stack)
        self._hook_action_head(head, stack)
        self._hook_host_method(model, "prepare_input", stack)
        self._hook_host_method(model, "get_action", stack)

    def reset(self):
        self.started = {name: 0 for name in self.events}
        self.finished = {name: 0 for name in self.events}
        self.host_ns = {}

    def _before(self, name):
        index = self.started[name]
        if index != self.finished[name] or index >= len(self.events[name]):
            raise RuntimeError(f"Unexpected GR00T {name} timing start {index}")
        self.events[name][index][0].record()
        self.started[name] = index + 1

    def _after(self, name):
        index = self.finished[name]
        if index + 1 != self.started[name]:
            raise RuntimeError(f"Unmatched GR00T {name} timing end {index}")
        self.events[name][index][1].record()
        self.finished[name] = index + 1

    def _hook_module(self, module, name, stack):
        # ReuseController may re-register its own pre-hook on every map change.
        # Record before that hook, keeping the scope equal for Dense and Th.
        before = module.register_forward_pre_hook(lambda *_: self._before(name), prepend=True)
        stack.callback(before.remove)
        after = module.register_forward_hook(lambda *_: self._after(name))
        stack.callback(after.remove)

    def _hook_action_head(self, head, stack):
        original = head.get_action

        def timed(*args, **kwargs):
            self._before("action_head")
            output = original(*args, **kwargs)
            self._after("action_head")
            return output

        self._replace(head, "get_action", timed, stack)

    def _hook_host_method(self, model, method, stack):
        original = getattr(model, method)

        def timed(*args, **kwargs):
            if method in self.host_ns:
                raise RuntimeError(f"Duplicate GR00T call to {method}")
            start = perf_counter_ns()
            output = original(*args, **kwargs)
            self.host_ns[method] = perf_counter_ns() - start
            return output

        self._replace(model, method, timed, stack)

    @staticmethod
    def _replace(obj, method, timed, stack):
        if method in vars(obj):
            stack.callback(setattr, obj, method, vars(obj)[method])
        else:
            stack.callback(delattr, obj, method)
        setattr(obj, method, timed)

    def values(self):
        """Read the last call's CUDA event durations after the caller syncs."""
        elapsed = {}
        for name, pairs in self.events.items():
            if self.finished[name] != len(pairs):
                raise RuntimeError(f"Expected {len(pairs)} GR00T {name} calls, saw {self.finished[name]}")
            elapsed[name] = [start.elapsed_time(stop) for start, stop in pairs]
        if self.host_ns.keys() != {"prepare_input", "get_action"}:
            raise RuntimeError(f"Incomplete GR00T host timers: {self.host_ns.keys()}")
        return {
            "vlm_ms": elapsed["vlm"][0],
            "dit_ms": sum(elapsed["dit"]),
            "dit_step_ms": elapsed["dit"],
            "action_head_ms": elapsed["action_head"][0],
            "prepare_input_host_ms": self.host_ns["prepare_input"] / 1e6,
            "model_get_action_host_ms": self.host_ns["get_action"] / 1e6,
        }


def attach(adapter, torch, stack):
    """Attach to an already loaded official replay adapter until stack exit."""
    return Timer(adapter, torch, stack)
