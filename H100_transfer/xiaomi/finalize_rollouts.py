"""Release this job's model server as soon as all 144 unique episode records are durable."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
pid=int(sys.argv[1])
proc=Path(f'/proc/{pid}')
assert (proc/'cwd').resolve()==root
assert (proc/'cmdline').read_bytes().split(b'\x00')[-2:]==[b'run_server.py',b'']
start=(proc/'stat').read_text().split()[21]
tasks={x['task_name'] for x in json.loads((root/'upstream/eval_robocasa/eval_logs/merged_results.json').read_text())['individual_results']}
modes=['S5','S3','M40_N5','S10','S6','M40_N10']
while not all((root/'runs/eval'/m/(t+'_0.json')).is_file() for m in modes for t in tasks):
    time.sleep(3)
subprocess.run([sys.executable,'summarize.py'],cwd=root,check=True)
subprocess.run([sys.executable,'write_report.py'],cwd=root,check=True)
if proc.exists() and (proc/'stat').read_text().split()[21]==start:
    os.kill(pid,signal.SIGTERM)
    for _ in range(40):
        if not proc.exists(): break
        time.sleep(.1)
    if not proc.exists():
        (root/'run_socket/model').unlink(missing_ok=True)
print('144 records complete and model server released',flush=True)
