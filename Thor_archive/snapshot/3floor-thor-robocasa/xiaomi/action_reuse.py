"""Cross-step branch reuse for Xiaomi's native DiT. First install once per model."""
from contextlib import contextmanager


class ActionReuse:
    def __init__(self, model):
        self.model = model
        self.mode = None
        self.targets = {}
        self.last = {}
        self.step = -1
        self.branches = []
        self.originals = []
        for i, layer in enumerate(model.dit.layers):
            for name in ('attn', 'mlp'):
                branch = getattr(layer, name)
                self.branches.append(branch)
                self.originals.append(branch.forward)
        self.dit_original = model.dit.forward

    def _wrapped(self, branch_id, original):
        def compute(*args, **kwargs):
            key = (self.step, branch_id)
            if self.mode == 'reuse':
                if key in self.targets:
                    return self.last[branch_id]
                out = original(*args, **kwargs)
                self.last[branch_id] = out
                return out
            if self.mode == 'capture':
                out = original(*args, **kwargs)
                self.last[key] = out
                return out
            rows = self.targets.get(key)
            out = original(*args, **kwargs)
            if rows is not None:
                out = out.clone()
                for row, reference in rows:
                    out[row] = reference[0]
            return out
        return compute

    @contextmanager
    def activate(self, mode, targets):
        self.mode, self.targets, self.step = mode, targets, -1
        self.last.clear()
        def advance(*args, **kwargs):
            self.step += 1
            return self.dit_original(*args, **kwargs)
        self.model.dit.forward = advance
        for i, branch in enumerate(self.branches):
            branch.forward = self._wrapped(i, self.originals[i])
        try:
            yield self
        finally:
            self.model.dit.forward = self.dit_original
            for b, f in zip(self.branches, self.originals):
                b.forward = f
            self.last.clear()
            self.mode, self.targets = None, {}
