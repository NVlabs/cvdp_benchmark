# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard verifier retry regressions with synthetic files and subprocesses."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


VERIFIER = (
    Path(__file__).resolve().parents[1] / "src/adapters/harbor/templates/verifier.py"
)


class StandardVerifierTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="harbor standard verifier ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.code = self.root / "code"
        self.tests = self.root / "tests"
        self.logs = self.root / "logs"
        self.control = self.root / "control"
        for directory in (
            self.code / "rtl",
            self.tests / "src",
            self.logs,
            self.control,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        (self.code / "rtl/public.sv").write_text("synthetic public source")
        self.plan = self.tests / ".harbor_verifier_plan.json"
        self.write_plan()

    def write_plan(self, script="pass\n"):
        (self.tests / "src/check.py").write_text(script)
        self.plan.write_text(
            json.dumps(
                {
                    "version": 1,
                    "workspace_kind": "standard",
                    "services": [
                        {
                            "name": "check",
                            "argv": [sys.executable, "/tests/src/check.py"],
                            "environment": {"CONTROL": str(self.control)},
                            "workdir": "/sandbox/workspace/code/rundir",
                        }
                    ],
                }
            )
        )

    def command(self, logs=None):
        return [
            sys.executable,
            str(VERIFIER),
            "--plan",
            str(self.plan),
            "--code-root",
            str(self.code),
            "--tests-root",
            str(self.tests),
            "--log-dir",
            str(self.logs if logs is None else logs),
        ]

    def verify(self, **kwargs):
        return subprocess.run(
            self.command(), capture_output=True, text=True, timeout=10, **kwargs
        )

    def reward(self):
        return json.loads((self.logs / "reward.json").read_text())["reward"]

    def waiting_verifier(self):
        self.write_plan(
            "import os, time\nfrom pathlib import Path\n"
            "control = Path(os.environ['CONTROL'])\n"
            "if (control / 'ready').exists(): raise SystemExit(7)\n"
            "Path('active-marker').write_text('unchanged')\n"
            "(control / 'ready').write_text(str(os.getpid()))\n"
            "deadline = time.monotonic() + 15\n"
            "while not (control / 'release').exists():\n"
            "    if time.monotonic() > deadline: raise SystemExit(8)\n"
            "    time.sleep(0.01)\n"
        )
        process = subprocess.Popen(
            self.command(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        def cleanup():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate(timeout=5)

        self.addCleanup(cleanup)
        deadline = time.monotonic() + 5
        while not (self.control / "ready").exists():
            if process.poll() is not None:
                self.fail(
                    "Verifier exited before service readiness: "
                    + process.communicate()[1]
                )
            if time.monotonic() > deadline:
                self.fail("Verifier service did not become ready")
            time.sleep(0.01)
        return process

    def test_same_plan_retry_cannot_publish_late_success_or_reset_artifacts(self):
        first = self.waiting_verifier()
        # The exact same plan would fail on a second invocation. The overlap
        # must be rejected before recapturing artifacts or executing it.
        (self.code / "rtl/public.sv").unlink()
        second = self.verify()
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("overlapping retry fails closed", second.stderr)
        self.assertEqual(self.reward(), 0)
        self.assertTrue((self.logs / "artifacts/rtl/public.sv").is_file())
        self.assertEqual((self.code / "rundir/active-marker").read_text(), "unchanged")
        (self.control / "release").touch()
        _, errors = first.communicate(timeout=5)
        self.assertEqual(first.returncode, 0, errors)
        self.assertEqual(
            self.reward(), 0, "Earlier success must not replace retry's zero"
        )
        self.write_plan()
        third = self.verify()
        self.assertEqual(third.returncode, 0, third.stderr)
        self.assertEqual(self.reward(), 1)
        self.assertFalse((self.logs / "artifacts/rtl/public.sv").exists())

    def test_orphaned_service_keeps_lock_when_verifier_parent_is_killed(self):
        first = self.waiting_verifier()
        first.kill()
        first.wait(timeout=5)
        second = self.verify()
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("overlapping retry fails closed", second.stderr)
        self.assertEqual(self.reward(), 0)
        self.assertTrue((self.code / "rundir/active-marker").is_file())
        (self.control / "release").touch()

    def test_invalid_overlapping_retry_invalidates_earlier_success(self):
        first = self.waiting_verifier()
        self.plan.write_text("not-json")
        second = self.verify()
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(self.reward(), 0)
        (self.control / "release").touch()
        first.communicate(timeout=5)
        self.assertEqual(first.returncode, 0)
        self.assertEqual(self.reward(), 0)

    def test_repeated_snapshot_removes_deleted_files_and_allows_path_type_changes(self):
        nested = self.code / "rtl/changing"
        nested.mkdir()
        (nested / "old").write_text("old")
        self.assertEqual(self.verify().returncode, 0)
        (self.code / "rtl/public.sv").unlink()
        (nested / "old").unlink()
        nested.rmdir()
        nested.write_text("new regular file")
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.reward(), 1)
        self.assertFalse((self.logs / "artifacts/rtl/public.sv").exists())
        self.assertEqual(
            (self.logs / "artifacts/rtl/changing").read_text(), "new regular file"
        )
        self.assertFalse((self.logs / "artifacts/src/check.py").exists())

    def test_output_symlinks_and_restrictive_umask_do_not_corrupt_other_files(self):
        outside = self.root / "outside"
        outside.mkdir()
        sentinel = outside / "sentinel"
        sentinel.write_text("unchanged")
        (self.logs / "artifacts").symlink_to(outside, target_is_directory=True)
        (self.logs / "reward.json").symlink_to(sentinel)
        (self.logs / "commands.jsonl").symlink_to(sentinel)
        result = self.verify(umask=0o077)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.reward(), 1)
        self.assertEqual(sentinel.read_text(), "unchanged")
        for name in ("reward.json", "commands.jsonl"):
            self.assertFalse((self.logs / name).is_symlink())
            self.assertEqual((self.logs / name).stat().st_mode & 0o777, 0o644)
        self.assertFalse((self.logs / "artifacts").is_symlink())
        self.plan.write_text("invalid plan")
        self.assertNotEqual(self.verify(umask=0o077).returncode, 0)
        self.assertEqual(self.reward(), 0)

    def test_overlapping_output_roots_are_rejected_before_project_writes(self):
        for logs in (self.code, self.code / "new-child", self.tests):
            with self.subTest(logs=logs):
                result = subprocess.run(
                    self.command(logs), capture_output=True, text=True, timeout=10
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(
                    (self.code / "rtl/public.sv").read_text(), "synthetic public source"
                )
                self.assertFalse((logs / "reward.json").exists())


if __name__ == "__main__":
    unittest.main()
