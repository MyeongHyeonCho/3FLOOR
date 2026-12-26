"""Per-request residual-branch reuse for GR00T N1.7's native eager DiT."""

from contextlib import ExitStack, contextmanager

import torch
from torch.nn import functional as F


class DiTReuse:
    """Reuse branch outputs while keeping the upstream denoising loop intact.

    Cells are zero-based (step, layer, "attn" | "mlp") tuples. Use one
    controller per evaluation model. This instance-level patch is serial.
    """

    def __init__(self, action_head):
        self.head = action_head
        self.dit = action_head.model
        self.blocks = tuple(self.dit.transformer_blocks)
        self.last_reused = 0
        self.last_relative = {}
        self._expert_events = None
        self._tables = {}
        self._active = False

    @property
    def last_expert_ms(self):
        """Return the last action expert interval after the caller synchronizes."""
        if self._expert_events is None:
            raise RuntimeError("No measured expert request")
        start, end = self._expert_events
        return start.elapsed_time(end)

    @staticmethod
    def _replace(stack, obj, name, replacement):
        previous = vars(obj).get(name)
        own = name in vars(obj)
        setattr(obj, name, replacement)
        if own:
            stack.callback(setattr, obj, name, previous)
        else:
            stack.callback(delattr, obj, name)

    def _conditioning(self, steps, batch_size):
        param = next(self.dit.parameters())
        key = (steps, batch_size, param.device, param.dtype)
        if key not in self._tables:
            result = []
            with torch.inference_mode():
                for step in range(steps):
                    bucket = int((step / float(steps)) * self.head.num_timestep_buckets)
                    timestep = torch.full((batch_size,), bucket, device=param.device)
                    embedding = self.dit.timestep_encoder(timestep)
                    per_layer = []
                    for block in self.blocks:
                        norm = block.norm1
                        scale, shift = norm.linear(norm.silu(embedding)).chunk(2, dim=1)
                        per_layer.append((1 + scale[:, None], shift[:, None]))
                    output_modulation = self.dit.proj_out_1(F.silu(embedding))
                    result.append((embedding, per_layer, output_modulation))
            self._tables[key] = result
        return self._tables[key]

    @contextmanager
    def use(self, cells=(), *, const_time=False, probe=False, batch_size=1, measure_expert=False):
        """Install a plan and restore native methods on exit.

        Probe mode measures mean squared adjacent branch-output change relative
        to the prior output energy, with no skips. It is a calibration proxy.
        """
        if self._active or self.head.training:
            raise RuntimeError("The controller needs one serial evaluation context")
        steps = self.head.num_inference_timesteps
        plan = frozenset(tuple(cell) for cell in cells)
        if any(not (0 < step < steps - 1 and 0 <= layer < len(self.blocks) and branch in ("attn", "mlp"))
               for step, layer, branch in plan):
            raise ValueError("Reuse cells must refer to valid branches in non-endpoint steps")
        if probe and plan:
            raise ValueError("Output-delta calibration requires a dense run")
        if const_time and any(block.norm_type != "ada_norm" for block in self.blocks):
            raise ValueError("Time conditioning precomputation requires AdaLayerNorm throughout")
        table = self._conditioning(steps, batch_size) if const_time else None
        self.last_reused = 0
        self.last_relative = {}
        self._expert_events = None
        if not (plan or probe or const_time or measure_expert):
            yield self
            return

        step = -1
        reused = 0
        in_flight = False
        cache = {}
        scores = {}
        needs_step = bool(plan or const_time or probe)
        events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2)) if measure_expert else None
        native_request = self.head.get_action_with_features
        native_dit = self.dit.forward

        def run_request(*args, **kwargs):
            nonlocal in_flight, reused, step
            if in_flight:
                raise RuntimeError("Overlapping requests would share the DiT branch cache")
            in_flight = True
            reused = 0
            step = -1
            try:
                if events:
                    events[0].record()
                result = native_request(*args, **kwargs)
                if events:
                    events[1].record()
                    self._expert_events = events
                if (needs_step and step + 1 != steps) or reused != len(plan):
                    raise RuntimeError(f"Unexpected DiT steps or reuse count ({step + 1}, {reused})")
                self.last_reused = reused
                if scores:
                    self.last_relative = dict(zip(scores, torch.stack(tuple(scores.values())).cpu().tolist()))
                return result
            finally:
                cache.clear()
                scores.clear()
                in_flight = False

        def run_step(*args, **kwargs):
            nonlocal step
            step += 1
            return native_dit(*args, **kwargs)

        def branch_forward(native, layer, branch):
            key = (layer, branch)

            def forward(*args, **kwargs):
                nonlocal reused
                cell = (step, *key)
                if cell in plan:
                    reused += 1
                    output = cache[key]
                else:
                    output = native(*args, **kwargs)
                if probe and 0 < step < steps - 1:
                    previous = cache[key].float()
                    delta = output.float() - previous
                    scores[cell] = delta.square().mean() / previous.square().mean().clamp_min(1e-12)
                if (probe and step < steps - 2) or (step + 1, *key) in plan:
                    cache[key] = output
                else:
                    cache.pop(key, None)
                return output

            return forward

        def norm_forward(norm, layer):
            def forward(hidden_states, temb=None):
                scale, shift = table[step][1][layer]
                return norm.norm(hidden_states) * scale + shift

            return forward

        def timestep_forward(timesteps):
            if tuple(timesteps.shape) != (batch_size,):
                raise ValueError("Request batch size differs from the constant time table")
            return table[step][0]

        self._active = True
        try:
            with ExitStack() as stack:
                self._replace(stack, self.head, "get_action_with_features", run_request)
                if needs_step:
                    self._replace(stack, self.dit, "forward", run_step)
                if const_time:
                    self._replace(stack, self.dit.timestep_encoder, "forward", timestep_forward)
                    self._replace(stack, self.dit.proj_out_1, "forward", lambda _: table[step][2])
                selected_branches = {(layer, branch) for _, layer, branch in plan}
                for layer, block in enumerate(self.blocks):
                    for branch, module in (("attn", block.attn1), ("mlp", block.ff)):
                        if probe or (layer, branch) in selected_branches:
                            self._replace(stack, module, "forward", branch_forward(module.forward, layer, branch))
                    if const_time:
                        self._replace(stack, block.norm1, "forward", norm_forward(block.norm1, layer))
                yield self
        finally:
            self._active = False
