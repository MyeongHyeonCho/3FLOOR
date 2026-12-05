"""Collect same-branch cosine similarities across one dense policy rollout."""
import csv
from functools import wraps
from itertools import combinations
from pathlib import Path

import torch


class BranchCosineRecorder:
    def __init__(self, modules, steps, output_csv):
        # Each branch is invoked once at every full denoising step, after any
        # attention output projection and before the residual addition.
        self.modules = tuple(modules)
        self.steps = steps
        self.pairs = tuple(combinations(range(steps), 2))
        self.earlier = [j for j, _ in self.pairs]
        self.later = [k for _, k in self.pairs]
        self.keys = tuple((layer, branch) for layer, branch, _ in self.modules)
        if len(set(self.keys)) != len(self.keys) or not self.keys or steps < 2:
            raise ValueError("Expected unique layer/branch modules and at least two denoising steps")
        self.output = Path(output_csv)
        self.partial = self.output.with_suffix(".partial")
        self.history = None
        self.calls = 0

    def __enter__(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.partial.open("w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(("call", "layer", "branch", "ref_step", "step", "cosine"))
        self.handles = [module.register_forward_hook(self._hook((layer, branch)))
                        for layer, branch, module in self.modules]
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for hook in self.handles:
            hook.remove()
        self.file.close()
        if exc_type is None and self.calls:
            self.partial.replace(self.output)

    def _hook(self, key):
        def collect(module, args, output):
            if self.history is not None:
                if not isinstance(output, torch.Tensor):
                    raise TypeError(f"Expected tensor output for {key}, got {type(output).__name__}")
                if output.shape[0] != 1:
                    raise ValueError("Cosine pilot requires a single observation per call")
                self.history[key].append(output.detach())
        return collect

    @torch.inference_mode()
    def _write_call(self):
        similarities = []
        for key in self.keys:
            output = self.history[key]
            if len(output) != self.steps or len({t.shape for t in output}) != 1:
                raise ValueError(f"Expected {self.steps} same-shape dense outputs for branch {key}, got {len(output)}")
            flat = torch.stack(output).flatten(1).float()
            norm = torch.linalg.vector_norm(flat, dim=1)
            # A zero or non-finite norm has undefined cosine. Write NaN and count
            # it separately so it cannot accidentally pass a reuse threshold.
            norm = torch.where((norm > 0) & torch.isfinite(norm), norm, torch.nan)
            unit = flat / norm[:, None]
            # FP32 products and reduction avoid inherited TF32 matmul settings.
            similarities.append((unit[self.earlier] * unit[self.later]).sum(dim=1).clamp(-1, 1))
        values = torch.stack(similarities).cpu().tolist()
        for (layer, branch), row in zip(self.keys, values, strict=True):
            self.writer.writerows((self.calls, layer, branch, j, k, value)
                                  for (j, k), value in zip(self.pairs, row, strict=True))
        self.file.flush()
        self.calls += 1

    def wrap(self, inference):
        @wraps(inference)
        def measure(*args, **kwargs):
            if self.history is not None:
                raise RuntimeError("Recording requires sequential full policy calls")
            self.history = {key: [] for key in self.keys}
            try:
                result = inference(*args, **kwargs)
                self._write_call()
                return result
            finally:
                self.history = None
        return measure
