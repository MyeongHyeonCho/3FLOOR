import multiprocessing.connection as ipc
from pathlib import Path
import time
root=Path(__file__).resolve().parent
while len(list((root/'runs/calibration_inputs').glob('*.pt'))) < 25:
    time.sleep(1)
with ipc.Client(str(root/'run_socket/model'), family='AF_UNIX') as c:
    c.send(('calibrate_N5', {}))
    answer = c.recv()
    print(answer, flush=True)
    assert answer[0] == 'done', answer
