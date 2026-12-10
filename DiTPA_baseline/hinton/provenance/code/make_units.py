"""Write unit files for an exp5 pi0.5-LIBERO phase.

  python make_units.py calib  <work>                      26 calibration episodes (init 20, 21)
  python make_units.py eval   <work> dense ditpa_d40 ...  130 evaluation episodes (init 0-9), episode-major
  python make_units.py conf   <work> dense ditpa_d40      4 conformance episodes
"""
import sys
from pathlib import Path

import claims

TASKS = [("libero_spatial", t) for t in range(10)] + [("libero_10", t) for t in (0, 8, 9)]


def uid(s, t, i):
    return f"{s}_t{t:02d}_i{i:02d}"


def main():
    kind, work, conds = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    if kind == "calib":
        specs = {uid(s, t, i): {"kind": "calib", "suite": s, "task": t, "init": i} for s, t in TASKS for i in (20, 21)}
    elif kind == "eval":
        # long LIBERO-10 episodes first so that the tail of the run is short
        order = [(s, t, i) for s, t in TASKS[10:] for i in range(10)] + [(s, t, i) for s, t in TASKS[:10] for i in range(10)]
        specs = {f"{n:03d}_{uid(s, t, i)}": {"kind": "eval", "suite": s, "task": t, "init": i, "conditions": conds}
                 for n, (s, t, i) in enumerate(order)}
    elif kind == "conf":
        eps = [("libero_spatial", 0, 0), ("libero_spatial", 5, 3), ("libero_10", 8, 0), ("libero_10", 9, 5)]
        specs = {uid(s, t, i): {"kind": "eval", "suite": s, "task": t, "init": i, "conditions": conds} for s, t, i in eps}
    else:
        raise SystemExit(__doc__)
    claims.write_units(work, specs)
    print(f"{len(specs)} units in {work}")


if __name__ == "__main__":
    main()
