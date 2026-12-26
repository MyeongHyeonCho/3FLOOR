"""Sample read-only Thor devfreq values with a monotonic time reference."""
import csv
from pathlib import Path
import sys
import time

paths = {
    "gpu_gpc_hz": Path("/sys/class/devfreq/gpu-gpc-0/cur_freq"),
    "emc_hz": Path("/sys/class/devfreq/bwmgr/cur_freq"),
}
stream = Path(sys.argv[1]).open("a", newline="", buffering=1)
writer = csv.DictWriter(stream, fieldnames=["monotonic_ns", *paths])
if stream.tell() == 0:
    writer.writeheader()
while True:
    start = time.perf_counter_ns()
    values = {name: int(path.read_text()) for name, path in paths.items()}
    writer.writerow({"monotonic_ns": (start + time.perf_counter_ns()) // 2, **values})
    time.sleep(0.10)
