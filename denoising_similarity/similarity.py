"""Capture denoiser outputs and compute cosine matrices within one policy call."""
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np


COMPONENTS = ('attention', 'mlp')


def cosine_from_gram(gram):
    norms = np.sqrt(np.diag(gram))
    scale = norms[:, None] * norms[None, :]
    cosine = np.full_like(gram, np.nan)
    np.divide(gram, scale, out=cosine, where=scale > 0)
    return np.clip(cosine, -1.0, 1.0)


def matrices_from_grams(grams):
    """Return global, per-component, per-layer and per-layer/component results.

    A raw concatenation has X @ X.T = sum of the segment Gram matrices.
    We apply the cosine denominator only after summing the relevant segments.
    """
    scales = {
        'all': grams.sum(axis=(0, 1)),
        'attention': grams[:, 0].sum(axis=0),
        'mlp': grams[:, 1].sum(axis=0),
        'by_layer': grams.sum(axis=1),
        'by_layer_component': grams,
    }
    return {
        name: cosine_from_gram(g) if g.ndim == 2 else
        np.stack([cosine_from_gram(m) for m in g.reshape(-1, *g.shape[-2:])]).reshape(g.shape)
        for name, g in scales.items()
    }


class Capture:
    def __init__(self):
        self._current = None
        self._steps = []
        self._timesteps = []
        self._handles = []
        self._specs = {}

    @property
    def step_count(self):
        return len(self._steps)

    @contextmanager
    def step(self, *, timestep=None):
        if self._current is not None:
            raise RuntimeError('Nested denoising capture steps')
        self._current = {}
        try:
            yield
            if not self._current:
                raise ValueError(f'No tensors recorded in step {self.step_count}')
            if self._steps and self._current.keys() != self._steps[0].keys():
                raise ValueError(f'Component calls changed in step {self.step_count}')
            if timestep is not None:
                timestep = float(timestep)
                if not np.isfinite(timestep):
                    raise ValueError('Non-finite denoising timestep')
            self._steps.append(self._current)
            self._timesteps.append(timestep)
        finally:
            self._current = None

    def hook(self, layer_index, component, module, *, source, select=None):
        def capture_output(_module, _inputs, output):
            if self._current is not None:
                tensor = output if select is None else select(output)
                self.record(layer_index, component, tensor, source=source)

        handle = module.register_forward_hook(capture_output)
        self._handles.append(handle)
        return handle

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def record(self, layer_index, component, tensor, *, source):
        if self._current is None:
            raise RuntimeError(f'Output recorded outside denoising step: {source}')
        key = (int(layer_index), component)
        if key[0] < 0 or component not in COMPONENTS or key in self._current:
            raise ValueError(f'Invalid or duplicate capture component: {key} ({source})')
        if not tensor.is_floating_point() or not tensor.numel():
            raise ValueError(f'Expected a nonempty floating tensor: {source}')
        spec = {'source': source, 'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
                'vector_length': tensor.numel()}
        if self._specs.setdefault(key, spec) != spec:
            raise ValueError(f'Output source, shape or dtype changed: {source}')
        # Clone before later residual/in-place operations. Conversion from BF16 or
        # FP16 to FP32 preserves every represented value. Keep FP64 inputs as FP64.
        saved = tensor.detach().to(device='cpu', copy=True)
        if str(saved.dtype) not in ('torch.float32', 'torch.float64'):
            saved = saved.float()
        self._current[key] = saved.reshape(-1).numpy()

    def save(self, output, *, metadata):
        if self._current is not None or not self._steps:
            raise RuntimeError('Complete at least one denoising step before saving')
        layers = sorted({layer for layer, _ in self._specs})
        keys = [(layer, component) for layer in layers for component in COMPONENTS]
        if layers != list(range(len(layers))) or set(keys) != set(self._steps[0]):
            raise ValueError('Expected contiguous layers with one attention and one MLP output each')
        gram = np.empty((len(layers), len(COMPONENTS), self.step_count, self.step_count))
        for layer, component in keys:
            x = np.stack([step[layer, component] for step in self._steps], dtype=np.float64)
            if not np.isfinite(x).all():
                raise ValueError(f'Non-finite activation at layer {layer} {component}')
            gram[layer, COMPONENTS.index(component)] = x @ x.T
        matrices = matrices_from_grams(gram)
        manifest = {
            'schema_version': 1,
            'metadata': metadata,
            'step_indices': list(range(self.step_count)),
            'model_timesteps': self._timesteps,
            'layer_indices': layers,
            'component_order': list(COMPONENTS),
            'activation_segments': [{'layer': layer, 'component': component,
                                     **self._specs[layer, component]} for layer, component in keys],
            'concatenated_vector_length': sum(self._specs[key]['vector_length'] for key in keys),
            'cosine': 'Flatten each tensor in logical row-major order. Concatenate attention then MLP '
                      'within each layer, then concatenate layers by increasing index. Compute Gram '
                      'matrices in float64 and divide by the norm of each full selected vector. '
                      'A zero norm produces an undefined (NaN) cosine value.',
            'undefined_entries': {key: int(np.isnan(value).sum()) for key, value in matrices.items()},
        }
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / 'matrices.npz', component_gram=gram, **matrices)
        (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        return manifest
