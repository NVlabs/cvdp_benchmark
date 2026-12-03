# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Heavy verifier integration tests using synthetic files and real subprocesses."""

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
    Path(__file__).resolve().parents[1]
    / "src/adapters/harbor/templates/heavy_verifier.py"
)


class HeavyVerifierTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="harbor heavy verifier ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.code = self.root / "code"
        self.tests = self.root / "tests"
        self.logs = self.root / "logs"
        self.src = self.root / "src"
        self.rundir = self.root / "rundir"
        self.control = self.root / "control"
        for directory in (
            self.code / "src",
            self.tests / "harness/src",
            self.tests / "harness/rundir",
            self.logs,
            self.control,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        (self.code / "src/project.sv").write_text("public project source\n")
        (self.code / "prompt.json").write_text('{"public": true}\n')
        (self.tests / "harness/rundir/seed").write_text("initial scratch\n")
        self.plan = self.tests / ".harbor_verifier_plan.json"

    def service(self, name="check", script="pass\n", environment=None):
        filename = name + ".py"
        (self.tests / "harness/src" / filename).write_text(script)
        return {
            "name": name,
            "argv": [sys.executable, "/src/" + filename],
            "environment": {
                "CODE_ROOT": "/code",
                "SRC_ROOT": "/src",
                "CONTROL": str(self.control),
                **(environment or {}),
            },
            "workdir": "/rundir",
        }

    def write_plan(self, services):
        self.plan.write_text(
            json.dumps({"version": 1, "workspace_kind": "heavy", "services": services})
        )

    def command(self, **overrides):
        roots = {
            "plan": self.plan,
            "code-root": self.code,
            "tests-root": self.tests,
            "log-dir": self.logs,
            "src-root": self.src,
            "rundir-root": self.rundir,
            **overrides,
        }
        command = [sys.executable, str(VERIFIER)]
        for option, value in roots.items():
            command.extend(["--" + option, str(value)])
        return command

    def verify(self, **overrides):
        return subprocess.run(
            self.command(**overrides), capture_output=True, text=True, timeout=10
        )

    def reward(self):
        reward = json.loads((self.logs / "reward.json").read_text())
        self.assertEqual(set(reward), {"reward"})
        return reward["reward"]

    def commands(self):
        return [
            json.loads(line)
            for line in (self.logs / "commands.jsonl").read_text().splitlines()
        ]

    def test_project_src_and_prompt_survive_and_artifacts_precede_grading(self):
        (self.code / ".git").mkdir()
        (self.code / ".git/HEAD").write_text("private Git metadata")
        (self.code / "nested/.git").mkdir(parents=True)
        (self.code / "nested/.git/config").write_text("nested metadata")
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "sentinel").write_text("must not be copied or changed")
        (self.code / "linked-file").symlink_to(outside / "sentinel")
        (self.code / "linked-directory").symlink_to(outside, target_is_directory=True)
        os.mkfifo(self.code / "pipe")
        (self.logs / "artifacts").symlink_to(outside, target_is_directory=True)
        self.write_plan(
            [
                self.service(
                    script=(
                        "import os\nfrom pathlib import Path\n"
                        "code = Path(os.environ['CODE_ROOT'])\n"
                        "assert (code / 'src/project.sv').read_text() == 'public project source\\n'\n"
                        "assert not (code / 'src').is_symlink()\n"
                        "assert Path(os.environ['SRC_ROOT']).is_symlink()\n"
                        "assert Path('seed').read_text() == 'initial scratch\\n'\n"
                        "(code / 'created-by-grader').write_text('after snapshot')\n"
                    )
                )
            ]
        )
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.reward(), 1)
        self.assertEqual(
            (self.code / "src/project.sv").read_text(), "public project source\n"
        )
        self.assertFalse((self.code / "src").is_symlink())
        artifacts = self.logs / "artifacts"
        self.assertTrue((artifacts / "src/project.sv").is_file())
        self.assertTrue((artifacts / "prompt.json").is_file())
        for excluded in (
            ".git",
            "nested/.git",
            "linked-file",
            "linked-directory",
            "pipe",
            "created-by-grader",
        ):
            self.assertFalse((artifacts / excluded).exists(), excluded)
        self.assertFalse((artifacts / "src/check.py").exists())
        self.assertEqual(
            (outside / "sentinel").read_text(), "must not be copied or changed"
        )

    def test_services_sort_share_scratch_and_keep_native_home(self):
        first = self.service(
            "a_write", "from pathlib import Path\nPath('marker').write_text('shared')\n"
        )
        fail = self.service("b_fail", "raise SystemExit(7)\n")
        last = self.service(
            "c_read",
            (
                "import os\nfrom pathlib import Path\n"
                "assert Path('marker').read_text() == 'shared'\n"
                "assert Path(os.environ['HOME']) == Path.cwd()\n"
                "assert Path(os.environ['XDG_CACHE_HOME']) == Path.cwd() / '.cache'\n"
            ),
            {"HOME": "/wrong", "XDG_CACHE_HOME": "/wrong/cache"},
        )
        self.write_plan([last, fail, first])
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.reward(), 0)
        self.assertEqual(
            [record["service"] for record in self.commands()],
            ["a_write", "b_fail", "c_read"],
        )
        self.assertEqual(
            [record["returncode"] for record in self.commands()], [0, 7, 0]
        )

    def test_grading_outputs_are_host_readable_even_with_restrictive_umask(self):
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)
        public = self.code / "src/project.sv"
        public.chmod(0o600)
        self.write_plan([self.service()])
        result = subprocess.run(
            self.command(), capture_output=True, text=True, timeout=10, umask=0o077
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.reward(), 1)
        for name in ("reward.json", "commands.jsonl"):
            self.assertEqual((self.logs / name).stat().st_mode & 0o777, 0o644)
        self.assertEqual(
            (self.logs / ".heavy-verifier.lock").stat().st_mode & 0o777, 0o600
        )
        self.assertEqual(public.stat().st_mode & 0o777, 0o600)
        self.assertEqual(
            (self.logs / "artifacts/src/project.sv").stat().st_mode & 0o777, 0o600
        )
        self.plan.write_text("invalid plan")
        result = subprocess.run(
            self.command(), capture_output=True, text=True, timeout=10, umask=0o077
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.reward(), 0)
        self.assertEqual((self.logs / "reward.json").stat().st_mode & 0o777, 0o644)
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)

    def test_repeat_verification_resets_scratch_but_preserves_hidden_seed(self):
        self.write_plan(
            [
                self.service(
                    script=(
                        "from pathlib import Path\n"
                        "assert not Path('old-marker').exists()\n"
                        "assert Path('seed').read_text() == 'initial scratch\\n'\n"
                        "Path('old-marker').write_text('scratch')\nPath('seed').write_text('changed scratch')\n"
                    )
                )
            ]
        )
        for _ in range(2):
            result = self.verify()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.reward(), 1)
            self.assertEqual(len(self.commands()), 1)
        self.assertEqual(
            (self.tests / "harness/rundir/seed").read_text(), "initial scratch\n"
        )

    def test_preexisting_roots_and_output_symlinks_never_touch_targets(self):
        outside = self.root / "outside"
        outside.mkdir()
        sentinel = outside / "sentinel"
        sentinel.write_text("unchanged")
        self.src.mkdir()
        (self.src / "nested-link").symlink_to(outside, target_is_directory=True)
        self.rundir.symlink_to(outside, target_is_directory=True)
        (self.logs / "reward.json").symlink_to(sentinel)
        (self.logs / "commands.jsonl").symlink_to(sentinel)
        (self.tests / "harness/rundir/relative-link").symlink_to("seed")
        self.write_plan(
            [
                self.service(
                    script="from pathlib import Path\nassert Path('relative-link').is_symlink()\n"
                )
            ]
        )
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.reward(), 1)
        self.assertEqual(sentinel.read_text(), "unchanged")
        self.assertTrue(self.src.is_symlink())
        self.assertEqual(self.src.resolve(), self.tests / "harness/src")
        self.assertFalse(self.rundir.is_symlink())
        self.assertFalse((self.logs / "reward.json").is_symlink())
        self.assertFalse((self.logs / "commands.jsonl").is_symlink())

    def test_complete_plan_is_validated_before_any_service_and_clears_reward(self):
        first = self.service(
            "a_first", "from pathlib import Path\nPath('must-not-run').touch()\n"
        )
        invalid = self.service("z_invalid")
        cases = [
            "not-json",
            {"version": 1, "workspace_kind": "standard", "services": [first]},
            {"version": 1, "workspace_kind": "heavy", "services": []},
            {
                "version": 1,
                "workspace_kind": "heavy",
                "services": [first, {**invalid, "workdir": "/code/rundir"}],
            },
            {
                "version": 1,
                "workspace_kind": "heavy",
                "services": [first, {**invalid, "argv": []}],
            },
            {
                "version": 1,
                "workspace_kind": "heavy",
                "services": [first, {**invalid, "environment": {"BAD=KEY": "value"}}],
            },
            {"version": 1, "workspace_kind": "heavy", "services": [first, first]},
        ]
        for plan in cases:
            with self.subTest(plan=plan):
                (self.logs / "reward.json").write_text('{"reward":1}')
                self.plan.write_text(
                    plan if isinstance(plan, str) else json.dumps(plan)
                )
                result = self.verify()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.reward(), 0)
                self.assertFalse(self.rundir.exists())

    def test_execution_error_is_logged_and_cannot_leave_positive_reward(self):
        service = self.service()
        service["argv"] = [str(self.root / "nonexistent-command")]
        self.write_plan([service])
        (self.logs / "reward.json").write_text('{"reward":1}')
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.reward(), 0)
        record = self.commands()[0]
        self.assertEqual(record["argv"], service["argv"])
        self.assertIsNone(record["returncode"])
        self.assertEqual(record["error"], "FileNotFoundError")

    def test_root_overlap_and_symlink_ancestor_fail_without_project_changes(self):
        self.write_plan([self.service()])
        result = self.verify(**{"src-root": self.code / "src"})
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.logs / "reward.json").exists())
        self.assertEqual(
            (self.code / "src/project.sv").read_text(), "public project source\n"
        )
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "sentinel").write_text("unchanged")
        (self.root / "alias").symlink_to(outside, target_is_directory=True)
        result = self.verify(**{"rundir-root": self.root / "alias/rundir"})
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.reward(), 0)
        self.assertEqual(list(outside.iterdir()), [outside / "sentinel"])

    def test_log_root_overlap_is_rejected_before_any_project_write(self):
        self.write_plan([self.service()])
        (self.code / "reward.json").write_text("public sentinel")
        before = {
            path.relative_to(self.code): path.read_bytes()
            for path in self.code.rglob("*")
            if path.is_file()
        }
        for logs in (self.code, self.code / "new-child", self.code / "src"):
            with self.subTest(logs=logs):
                result = self.verify(**{"log-dir": logs})
                self.assertNotEqual(result.returncode, 0)
                after = {
                    path.relative_to(self.code): path.read_bytes()
                    for path in self.code.rglob("*")
                    if path.is_file()
                }
                self.assertEqual(after, before)
                self.assertFalse((self.code / "new-child").exists())

    def test_injected_paths_do_not_confuse_project_src_with_hidden_src(self):
        service = self.service(
            script=(
                "import os, sys\nfrom pathlib import Path\n"
                "assert Path(sys.argv[1]).read_text() == 'public project source\\n'\n"
                "assert sys.argv[2] == '-I' + os.environ['SRC_ROOT']\n"
                "assert sys.argv[3] == '+incdir+' + os.environ['CODE_ROOT'] + '/src'\n"
                "assert sys.argv[4] == '../src/check.py'\n"
            )
        )
        service["argv"] += [
            "/code/src/project.sv",
            "-I/src",
            "+incdir+/code/src",
            "../src/check.py",
        ]
        self.write_plan([service])
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.reward(), 1, result.stdout + result.stderr)

    def _waiting_verifier(self):
        self.write_plan(
            [
                self.service(
                    script=(
                        "import os, time\nfrom pathlib import Path\n"
                        "control = Path(os.environ['CONTROL'])\n"
                        "Path('active-marker').write_text('must survive overlap')\n"
                        "(control / 'ready').write_text(str(os.getpid()))\n"
                        "deadline = time.monotonic() + 15\n"
                        "while not (control / 'release').exists():\n"
                        "    if time.monotonic() > deadline: raise SystemExit(8)\n"
                        "    time.sleep(0.01)\n"
                    )
                )
            ]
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
                    "Verifier exited before starting its service: "
                    + process.communicate()[1]
                )
            if time.monotonic() > deadline:
                self.fail("Verifier service did not become ready")
            time.sleep(0.01)
        return process

    def test_overlapping_retry_cannot_reset_active_scratch_or_publish_late_success(
        self,
    ):
        first = self._waiting_verifier()
        second = self.verify()
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("overlapping retry fails closed", second.stderr)
        self.assertEqual(self.reward(), 0)
        self.assertEqual(
            (self.rundir / "active-marker").read_text(), "must survive overlap"
        )
        (self.control / "release").touch()
        _, errors = first.communicate(timeout=5)
        self.assertEqual(first.returncode, 0, errors)
        self.assertEqual(
            self.reward(),
            0,
            "Earlier verifier must not overwrite the retry's zero reward",
        )
        self.write_plan(
            [
                self.service(
                    script="from pathlib import Path\nassert not Path('active-marker').exists()\n"
                )
            ]
        )
        third = self.verify()
        self.assertEqual(third.returncode, 0, third.stderr)
        self.assertEqual(self.reward(), 1)

    def test_orphaned_service_keeps_lock_after_verifier_parent_is_killed(self):
        first = self._waiting_verifier()
        first.kill()
        first.wait(timeout=5)
        second = self.verify()
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("overlapping retry fails closed", second.stderr)
        self.assertEqual(self.reward(), 0)
        self.assertTrue((self.rundir / "active-marker").is_file())
        (self.control / "release").touch()


if __name__ == "__main__":
    unittest.main()
