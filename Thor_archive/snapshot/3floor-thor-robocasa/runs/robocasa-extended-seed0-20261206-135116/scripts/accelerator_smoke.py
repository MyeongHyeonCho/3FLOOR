import importlib.metadata
import json
import sys

import torch
import torchvision
import transformers
from flash_attn import flash_attn_func

pair = sys.argv[1]
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
assert torch.cuda.get_device_capability(0) == (11, 0)
expected = {"gr00t-robocasa": "4.51.3", "xiaomi-robocasa": "4.57.1"}
assert transformers.__version__ == expected[pair]
assert importlib.metadata.version("flash-attn") == "2.8.4"
a = torch.randn((1, 64, 4, 64), device="cuda", dtype=torch.bfloat16)
start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
start.record()
value = flash_attn_func(a, a, a, dropout_p=0.0)
stop.record()
torch.cuda.synchronize()
assert a.shape == value.shape and torch.isfinite(value).all() and start.elapsed_time(stop) > 0
print(json.dumps({
    "pair": pair,
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "flash_attn": importlib.metadata.version("flash-attn"),
    "device": str(torch.cuda.get_device_properties(0)),
    "bf16_flash_attn_ms": start.elapsed_time(stop),
}, indent=2))
