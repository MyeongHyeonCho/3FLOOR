#!/usr/bin/env python3
"""CPU-only GPU admission tests: no real GPU queries or CUDA imports.

Temporary state/log destinations prevent this suite from altering the actual
busy-process record. Snapshot, process identity, subprocess and sleep are mocked.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gpu_guard as guard


def process(pid, identity="1000", kind="G", name="/usr/bin/python3"):
    return {"pid":pid, "starttime":identity, "type":kind, "process_name":name}


def snapshot(processes=()):
    return {"time":"2026-10-24T00:00:00+00:00", "driver":"mock",
            "devices":[{"name":"mock GPU", "uuid":"GPU-mock", "processes":list(processes)}]}


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.addCleanup(patch.stopall)
        patch.object(guard, "STATE", root / "state.json").start()
        patch.object(guard, "LOG", root / "log.jsonl").start()
        self.snapshot_mock = patch.object(guard, "snapshot", return_value=snapshot()).start()
        self.identity_mock = patch.object(guard, "process_identity", return_value="1000").start()

    def test_graphics_python_is_a_blocker_even_when_compute_list_is_empty(self):
        self.snapshot_mock.return_value = snapshot([
            process(10, kind="G", name="/usr/lib/xorg/Xorg"),
            process(11, kind="G", name="/usr/bin/gnome-shell"),
            process(12, kind="G", name="/opt/env/bin/python"),
        ])
        blockers, _ = guard.check()
        self.assertEqual([p["pid"] for p in blockers], [12])
        with self.assertRaisesRegex(RuntimeError, "12"):
            guard.require_clear()

    def test_desktop_name_is_only_exempt_for_graphics_type(self):
        self.snapshot_mock.return_value = snapshot([process(10, kind="C", name="/usr/bin/gnome-shell")])
        self.assertEqual([p["pid"] for p in guard.check()[0]], [10])

    def test_temporarily_missing_gpu_context_still_blocks_until_process_exit(self):
        self.snapshot_mock.return_value = snapshot([process(20)])
        self.assertEqual(len(guard.check()[0]), 1)
        self.snapshot_mock.return_value = snapshot()
        self.assertEqual([p["pid"] for p in guard.check()[0]], [20])
        self.assertFalse(json.loads(guard.STATE.read_text())["gpu_clear"])
        self.identity_mock.return_value = None
        self.assertEqual(guard.check()[0], [])
        self.assertTrue(json.loads(guard.STATE.read_text())["gpu_clear"])

    def test_pid_reuse_does_not_keep_stale_process_blocker(self):
        self.snapshot_mock.return_value = snapshot([process(20, identity="old")])
        self.identity_mock.return_value = "old"
        guard.check()
        self.snapshot_mock.return_value = snapshot()
        self.identity_mock.return_value = "new"
        self.assertEqual(guard.check()[0], [])

    def test_reused_pid_currently_using_gpu_is_a_fresh_blocker(self):
        self.snapshot_mock.return_value = snapshot([process(20, identity="old")])
        self.identity_mock.return_value = "old"
        guard.check()
        self.snapshot_mock.return_value = snapshot([process(20, identity="new")])
        self.identity_mock.return_value = "new"
        blockers, _ = guard.check()
        self.assertEqual([(p["pid"], p["starttime"]) for p in blockers], [(20, "new")])

    def test_allow_self_never_allows_other_processes(self):
        own, other = os.getpid(), os.getpid() + 100000
        self.snapshot_mock.return_value = snapshot([process(own), process(other)])
        with self.assertRaisesRegex(RuntimeError, str(other)):
            guard.require_clear(allow_self=True)
        self.identity_mock.side_effect = lambda pid: "1000" if pid == own else None
        self.snapshot_mock.return_value = snapshot([process(own)])
        guard.require_clear(allow_self=True)
        with self.assertRaisesRegex(RuntimeError, str(own)):
            guard.require_clear(allow_self=False)

    def test_guard_query_error_propagates_without_admission(self):
        for error in [subprocess.CalledProcessError(1, "nvidia-smi"),
                      subprocess.TimeoutExpired("nvidia-smi", 20),
                      ET.ParseError("malformed XML")]:
            with self.subTest(error=type(error).__name__):
                self.snapshot_mock.side_effect = error
                with self.assertRaises(type(error)):
                    guard.require_clear()
        self.assertFalse(guard.STATE.exists())

    def test_corrupt_persistent_state_fails_closed(self):
        guard.STATE.write_text("not-json")
        with self.assertRaises(json.JSONDecodeError):
            guard.require_clear()

    def test_require_clear_is_one_check_not_a_stability_window(self):
        guard.require_clear()
        self.assertEqual(self.snapshot_mock.call_count, 1)

    def test_wait_requires_three_consecutive_clear_checks_and_resets_on_busy(self):
        responses = [([], snapshot()), ([], snapshot()), ([process(20)], snapshot()),
                     ([], snapshot()), ([], snapshot()), ([], snapshot())]
        with patch.object(guard, "check", side_effect=responses) as checks, \
             patch.object(guard.time, "sleep") as sleeps, redirect_stdout(StringIO()):
            result = guard.wait_until_clear(interval=30, consecutive=3)
        self.assertEqual(result, snapshot())
        self.assertEqual(checks.call_count, 6)
        self.assertEqual(sleeps.call_count, 5)
        self.assertEqual([x.args[0] for x in sleeps.call_args_list], [30] * 5)


class QueryParsingTests(unittest.TestCase):
    def test_actual_query_uses_all_process_types_and_checks_exit_status(self):
        xml = """<nvidia_smi_log><driver_version>mock</driver_version><gpu>
        <product_name>Mock</product_name><uuid>GPU-mock</uuid><processes>
        <process_info><pid>444</pid><type>G</type><process_name>python</process_name></process_info>
        </processes></gpu></nvidia_smi_log>"""
        completed = subprocess.CompletedProcess([], 0, stdout=xml, stderr="")
        with patch.object(guard.subprocess, "run", return_value=completed) as run, \
             patch.object(guard, "process_identity", return_value="123"):
            data = guard.snapshot()
        self.assertEqual(data["devices"][0]["processes"][0], process(444, "123", "G", "python"))
        self.assertEqual(run.call_args.args[0], ["nvidia-smi", "-q", "-x"])
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertEqual(run.call_args.kwargs["timeout"], 20)

    def test_no_cuda_framework_imported(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("jax", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
