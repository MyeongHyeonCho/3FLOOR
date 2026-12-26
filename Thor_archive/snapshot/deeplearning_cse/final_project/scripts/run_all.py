#!/usr/bin/env python3
"""Persistent, sequential workflow; never initializes CUDA itself."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from gpu_guard import wait_until_clear


def status(phase,**extra):
    data={'phase':phase,'utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),**extra}
    path=ROOT/'environment/workflow_status.json'
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)
    print(json.dumps(data,ensure_ascii=False),flush=True)


def command(argv,logname):
    with (ROOT/'logs'/logname).open('a') as f:
        result=subprocess.run(argv,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}: {argv}; see logs/{logname}")


def main():
    lock=(ROOT/'environment/workflow.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for model,launcher in [('pi05','run_pi05.sh'),('groot_n17','run_groot.sh')]:
        result=ROOT/'results'/f'{model}.json'
        if result.exists() and json.loads(result.read_text()).get('status')=='measured':
            command([sys.executable,'scripts/validate_results.py',str(result)],f'{model}_validation.log')
            continue
        status('waiting_gpu',next_model=model)
        wait_until_clear(interval=30,consecutive=3)
        status('gpu_smoke',model=model)
        command(['bash',f'scripts/{launcher}','--smoke'],f'{model}_smoke.log')
        status('profiling',model=model)
        command(['bash',f'scripts/{launcher}'],f'{model}_profile.log')
        command([sys.executable,'scripts/validate_results.py',str(result)],f'{model}_validation.log')
        command([sys.executable,'scripts/build_report.py'],f'report_build.log')
    status('validating_reports')
    command([sys.executable,'scripts/validate_results.py'],'data_validation.log')
    command([sys.executable,'scripts/build_report.py'],'report_build.log')
    browser_python=Path('/home/myeonghyeon_cho/accelerator-design-study-20260912-160627/tools/.venv/bin/python')
    command([str(browser_python),'scripts/validate_report.py'],'browser_validation.log')
    status('complete',report='reports/index.html',results=['results/pi05.json','results/groot_n17.json'])


if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('failed',error=str(exc),traceback=traceback.format_exc())
        raise
