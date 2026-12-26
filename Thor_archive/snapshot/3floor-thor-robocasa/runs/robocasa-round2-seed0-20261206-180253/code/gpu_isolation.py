"""Check the NVIDIA process table before scheduled policy measurements."""
import os
import subprocess
import xml.etree.ElementTree as ET

DESKTOP = {"/usr/lib/xorg/Xorg", "/usr/bin/gnome-shell"}


def assert_isolated():
    raw = subprocess.check_output(["nvidia-smi", "-i", "0", "-q", "-x"], timeout=10)
    root = ET.fromstring(raw)
    processes = root.find("gpu/processes")
    if processes is None:
        raise RuntimeError("Thor did not expose the GPU process table")
    others = []
    for entry in processes.findall("process_info"):
        pid = int(entry.findtext("pid"))
        kind = entry.findtext("type")
        name = entry.findtext("process_name")
        if pid != os.getpid() and not (kind == "G" and name in DESKTOP):
            others.append((pid, kind, name))
    if others:
        raise SystemExit(f"Thor GPU is occupied: {others}")


if __name__ == "__main__":
    assert_isolated()
