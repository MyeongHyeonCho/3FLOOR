import importlib.metadata
import json
import sys

import torch
import torchvision
import transformers

mode = sys.argv[1]
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
properties = torch.cuda.get_device_properties(0)
assert (properties.major, properties.minor) == (11, 0), properties
a = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
product = a @ a
end.record()
torch.cuda.synchronize()
assert torch.isfinite(product).all() and start.elapsed_time(end) > 0
result = {
    "mode": mode,
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "device": properties.name,
    "compute_capability": [properties.major, properties.minor],
    "uuid": str(getattr(properties, "uuid", "")),
    "bf16_gemm_ms": start.elapsed_time(end),
}
if mode == "pi-libero":
    from transformers.models.gemma.modeling_gemma import _gated_residual
else:
    from flash_attn import flash_attn_func

    assert transformers.__version__ == "4.51.3"
    a = torch.randn((1, 64, 4, 64), device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(a, a, a, dropout_p=0.0)
    torch.cuda.synchronize()
    assert out.shape == a.shape and torch.isfinite(out).all()
    result["flash_attn"] = importlib.metadata.version("flash-attn")
print(json.dumps(result, indent=2))
