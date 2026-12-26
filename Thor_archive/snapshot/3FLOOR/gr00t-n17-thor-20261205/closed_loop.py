"""Run paired simulator episodes through the instrumented GR00T policy."""

from __future__ import annotations

import argparse
import fcntl
import json
from multiprocessing.connection import Client
from pathlib import Path

import torch

from benchmark import DATASETS, PROJECT, load_adapter
from reuse import DiTReuse


TASKS = {
    "libero_spatial": tuple(range(10)),
    "libero_10": (0, 8, 9),
    "robocasa_24": (4, 5, 15, 19),  # The BC2 checkpoint's four trained tasks.
}


def exchange(conn, request):
    conn.send(request)
    response = conn.recv()
    if "error" in response:
        raise RuntimeError(response["error"])
    return response


def run_paired(adapter, controller, dataset, tasks, plan, conn, init_index):
    records = []
    for task_id in tasks:
        settled_state = None
        for name, cells, const_time in (("naive_vla", (), False), ("reuse_const_time", plan, True)):
            episode = exchange(conn, {"op": "reset", "suite": dataset, "task_id": task_id, "init_index": init_index})
            if settled_state is None:
                settled_state = episode["settled_state_sha256"]
            elif settled_state != episode["settled_state_sha256"]:
                raise RuntimeError(f"{dataset} task {task_id}: nonmatching initial physics across configurations")
            seed = episode["seed"]
            observation = episode["observation"]
            queries = 0
            while True:
                torch.manual_seed(seed * 1000 + queries)
                with controller.use(cells, const_time=const_time):
                    action, _ = adapter.policy.get_action(observation)
                queries += 1
                response = exchange(conn, {"op": "step", "actions": action, "n_action_steps": 8})
                if response["done"]:
                    break
                observation = response["observation"]
            row = {"suite": dataset, "task_id": task_id, "init_index": init_index, "task": episode["task"],
                   "seed": seed, "config": name, "success": bool(response["success"]),
                   "environment_steps": response["steps"], "queries": queries,
                   "settled_state_sha256": settled_state}
            if dataset == "robocasa_24":
                row.update(max_environment_steps=episode["max_steps"], layout_id=episode["layout_id"],
                           style_id=episode["style_id"])
            records.append(row)
            print(json.dumps(row), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=TASKS)
    parser.add_argument("socket", type=Path)
    parser.add_argument("--init-index", type=int, default=1)
    parser.add_argument("--tasks", type=int, nargs="+")
    args = parser.parse_args()
    tasks = args.tasks if args.tasks else TASKS[args.dataset]
    if set(tasks) - set(TASKS[args.dataset]):
        parser.error("Task IDs must come from the selected pilot suite")

    destination = PROJECT / "results" / f"{args.dataset}-closed-loop-pilot.json"
    with (PROJECT / "logs" / f"{args.dataset}.pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.is_file():
            existing = json.loads(destination.read_text())["episodes"]
            if {(r["task_id"], r["init_index"], r["config"]) for r in existing} == {
                (task, args.init_index, variant) for task in tasks for variant in ("naive_vla", "reuse_const_time")
            }:
                print(f"Pilot results already present at {destination}", flush=True)
                return
        report = json.loads((PROJECT / "results" / f"{args.dataset}.json").read_text())
        adapter = load_adapter(Path(report["metadata"]["checkpoint"]), DATASETS[args.dataset][0])
        controller = DiTReuse(adapter.model.action_head)
        with Client(str(args.socket), family="AF_UNIX") as conn, torch.inference_mode():
            episodes = run_paired(adapter, controller, args.dataset, tasks, report["plan"]["cells"], conn, args.init_index)
            conn.send({"op": "close"})
        scope = ("Paired RoboCasa Panda Omron pilot on the four checkpoint training tasks, one reset per task"
                 if args.dataset == "robocasa_24" else "Paired simulation pilot, one held-out init per task")
        temporary = destination.with_suffix(".json.partial")
        temporary.write_text(json.dumps({"scope": scope, "action_steps_per_query": 8,
                                         "episodes": episodes}, indent=2) + "\n")
        temporary.replace(destination)


if __name__ == "__main__":
    main()
