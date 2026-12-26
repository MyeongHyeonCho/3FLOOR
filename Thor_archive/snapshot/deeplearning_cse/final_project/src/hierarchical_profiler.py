"""Hierarchical CUDA-stream spans, distinct from uninstrumented latency.

No synchronization inside a nested region. CUDA events enclose host launch gaps
on the current stream; they do NOT measure exclusively busy GPU time. Kernel
duration is collected in a separate CUPTI/torch.profiler pass.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import functools
import time
import torch


def tensor_spec(value, depth=0):
    if depth > 3:
        return None
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, (list, tuple)):
        return [tensor_spec(x, depth+1) for x in value[:12]]
    if isinstance(value, Mapping):
        return {str(k): tensor_spec(v, depth+1) for k, v in list(value.items())[:20]}
    return None


@dataclass
class Region:
    name: str
    kind: str
    source: str
    parent: int | None
    begin: object
    end: object
    cpu_start: float
    cpu_end: float = 0
    inputs: object = None
    outputs: object = None
    children: list = field(default_factory=list)


class HierarchicalProfiler:
    def __init__(self, adapter, modules=True, nvtx=False):
        self.adapter = adapter
        self.modules = modules
        self.nvtx = nvtx
        self.records = []
        self.stack = []
        self.handles = []
        self.originals = []
        self.active = False

    def begin(self, name, kind="stage", source="", inputs=None):
        if not self.active:
            return None
        parent = self.stack[-1] if self.stack else None
        event1 = torch.cuda.Event(enable_timing=True)
        event2 = torch.cuda.Event(enable_timing=True)
        record = Region(name, kind, source, parent, event1, event2, time.perf_counter(), inputs=inputs)
        index = len(self.records)
        self.records.append(record)
        if parent is not None:
            self.records[parent].children.append(index)
        self.stack.append(index)
        if self.nvtx:
            torch.cuda.nvtx.range_push(name)
        event1.record()
        return index

    def end(self, index, output=None):
        if index is None:
            return
        if not self.stack or self.stack[-1] != index:
            raise RuntimeError("Instrumentation nesting mismatch")
        record = self.records[index]
        record.end.record()
        record.cpu_end = time.perf_counter()
        record.outputs = output
        if self.nvtx:
            torch.cuda.nvtx.range_pop()
        self.stack.pop()

    def _wrap(self, obj, method, label):
        original = getattr(obj, method)
        existed = method in getattr(obj, "__dict__", {})
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            index = self.begin(label, "stage", method)
            try:
                return original(*args, **kwargs)
            finally:
                self.end(index)
        setattr(obj, method, wrapped)
        self.originals.append((obj, method, original, existed))

    def __enter__(self):
        for obj, method, label in self.adapter.stage_targets():
            self._wrap(obj, method, label)
        if self.modules:
            for name, module in self.adapter.model.named_modules():
                if isinstance(module, (torch.nn.ModuleList, torch.nn.ModuleDict)):
                    continue
                source = name or type(module).__name__
                label = f"{source.split('.')[-1]} · {type(module).__name__}"
                call_stack = []
                def pre(mod, args, kwargs, source=source, label=label, calls=call_stack):
                    calls.append(self.begin(label, "module", source,
                                            tensor_spec({"args": args, "kwargs": kwargs})))
                def post(mod, args, kwargs, output, calls=call_stack):
                    self.end(calls.pop(), tensor_spec(output))
                self.handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
                self.handles.append(module.register_forward_hook(post, with_kwargs=True, always_call=True))
        return self

    def __exit__(self, exc_type, exc, tb):
        self.active = False
        for handle in self.handles:
            handle.remove()
        for obj, method, original, existed in reversed(self.originals):
            if existed:
                setattr(obj, method, original)
            else:
                delattr(obj, method)

    def measure(self):
        self.records, self.stack = [], []
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.active = True
        root = self.begin("Policy request", "root", "adapter.run")
        try:
            output = self.adapter.run()
        finally:
            self.end(root)
            self.active = False
        torch.cuda.synchronize()
        wall = (time.perf_counter() - start) * 1000
        base = self.records[0].begin
        raw = []
        for index, r in enumerate(self.records):
            raw.append({"index": index, "name": r.name, "kind": r.kind, "source": r.source,
                        "parent": r.parent, "children": r.children,
                        "start_ms": base.elapsed_time(r.begin),
                        "end_ms": base.elapsed_time(r.end),
                        "inclusive_ms": r.begin.elapsed_time(r.end),
                        "cpu_inclusive_ms": (r.cpu_end-r.cpu_start)*1000,
                        "inputs": r.inputs, "outputs": r.outputs})
        for r in raw:
            r["exclusive_ms"] = r["inclusive_ms"] - sum(raw[c]["inclusive_ms"] for c in r["children"])
            r["cpu_exclusive_ms"] = r["cpu_inclusive_ms"] - sum(raw[c]["cpu_inclusive_ms"] for c in r["children"])
        return wall, raw, output


def aggregate_runs(runs):
    """Aggregate the actual call tree, preserving method and module parents."""
    aggregates = {}
    for raw in runs:
        paths = {}
        for r in raw:
            parent = paths.get(r["parent"], ())
            path = parent + ((r["kind"], r["name"], r["source"]),)
            paths[r["index"]] = path
            a = aggregates.setdefault(path, {"name": r["name"], "kind": r["kind"],
                "source": r["source"], "inclusive_ms": 0., "exclusive_ms": 0.,
                "cpu_inclusive_ms": 0., "cpu_exclusive_ms": 0., "calls": 0,
                "inputs": r["inputs"], "outputs": r["outputs"], "children": []})
            for key in ("inclusive_ms", "exclusive_ms", "cpu_inclusive_ms", "cpu_exclusive_ms"):
                a[key] += r[key] / len(runs)
            a["calls"] += 1 / len(runs)
    for path, a in aggregates.items():
        if len(path) > 1:
            aggregates[path[:-1]]["children"].append(a)
    return next(a for path, a in aggregates.items() if len(path) == 1)


def flatten_tree(node, parent=""):
    path = f"{parent}/{node['name']}" if parent else node["name"]
    yield {**{k: v for k, v in node.items() if k != "children"}, "path": path}
    for child in node["children"]:
        yield from flatten_tree(child, path)


def step_and_layer_summaries(runs):
    """Keep repeated denoising steps separate, aggregate decoder layers by source."""
    layers = defaultdict(lambda: {"device_ms": 0., "calls": 0})
    steps = defaultdict(lambda: {"device_ms": 0., "calls": 0})
    for raw in runs:
        step_number = 0
        for r in raw:
            source, name = r["source"], r["name"]
            if r["kind"] == "stage" and ("denois" in name.lower() or "diffusion step" in name.lower()):
                # Only single-step labels; enclosing loops are deliberately excluded.
                if "step" in name.lower() and "loop" not in name.lower():
                    a = steps[step_number]
                    a["device_ms"] += r["inclusive_ms"] / len(runs)
                    a["calls"] += 1 / len(runs)
                    step_number += 1
            if r["kind"] == "module" and any(x in name.lower() for x in
                    ("decoderlayer", "encoderlayer", "transformerblock", "ditblock", "visionblock")):
                a = layers[source]
                a["name"] = source
                a["group"] = "vision" if any(x in source for x in ("vision", "visual")) else (
                    "action" if any(x in source for x in ("action", "expert", "diffusion")) else "language")
                a["device_ms"] += r["inclusive_ms"] / len(runs)
                a["calls"] += 1 / len(runs)
    return ([{"index": i, **v} for i, v in sorted(steps.items())], list(layers.values()))


def denoise_heatmap(runs):
    rows = defaultdict(lambda: defaultdict(float))
    for raw in runs:
        step_index = 0
        for region in raw:
            name = region["name"].lower()
            if region["kind"] != "stage" or "denois" not in name or "step" not in name or "loop" in name:
                continue
            pending = list(region["children"])
            while pending:
                item = raw[pending.pop()]
                label = item["name"].lower()
                if item["kind"] == "module" and any(x in label for x in
                        ("decoderlayer", "transformerblock", "ditblock")):
                    rows[step_index][item["source"]] += item["inclusive_ms"] / len(runs)
                else:
                    pending.extend(item["children"])
            step_index += 1
    if not rows:
        return None
    import re
    columns = sorted({c for row in rows.values() for c in row},
                     key=lambda s:[int(t) if t.isdigit() else t for t in re.split(r"(\d+)",s)])
    return {"rows":[f"Step {s+1}" for s in sorted(rows)],"columns":columns,
            "device_ms":[[rows[s].get(c,0) for c in columns] for s in sorted(rows)],
            "metric":"Instrumented per-call CUDA stream span; launch gaps included"}
