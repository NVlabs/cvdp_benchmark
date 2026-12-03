# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolation and process cleanup checks for synthetic live verification tools."""

import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr
import io

import psutil

from tools import smoke_support


class SmokeIsolationTests(unittest.TestCase):
    def test_terminal_cleanup_recovers_from_down_failure_using_exact_label(self):
        responses = [
            subprocess.CompletedProcess(
                [], 1, stdout="", stderr="synthetic daemon error"
            ),
            subprocess.CompletedProcess([], 0, stdout="owned-container\n", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
        ]
        diagnostic = io.StringIO()
        with (
            patch.object(smoke_support.subprocess, "run", side_effect=responses) as run,
            patch.object(smoke_support.time, "sleep"),
            redirect_stderr(diagnostic),
        ):
            smoke_support.cleanup_terminal_project(
                "synthetic.yml", "synthetic-owned", {}
            )
        self.assertIn("synthetic daemon error", diagnostic.getvalue())
        self.assertEqual(
            run.call_args_list[2].args[0], ["docker", "rm", "-f", "owned-container"]
        )
        self.assertEqual(
            run.call_args_list[1].args[0][-1],
            "label=com.docker.compose.project=synthetic-owned",
        )
        self.assertEqual(
            run.call_args_list[3].args[0][-1],
            "label=com.docker.compose.project=synthetic-owned",
        )

    def test_cleanup_uses_exact_projects_and_tolerates_partial_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = root / "synthetic/harness/1"
            harness.mkdir(parents=True)
            (harness / "run_docker_harness_check.sh").write_text(
                "docker compose -p cvdp_agentic_smoke_unique_1 run --rm check\n"
            )
            (harness / "docker-compose.yml").write_text("services: [")
            other = root / "other/harness/2"
            other.mkdir(parents=True)
            (other / "docker-compose.yml").write_text(
                "networks: {default: {external: true, name: cvdp-bridge-synthetic-unit}}\n"
            )
            for name, content in (
                ("smoke_pass__123", json.dumps({"trial_name": "smoke_pass__123"})),
                ("smoke_fail__456", "{"),
                ("unrelated", json.dumps({"trial_name": "unrelated"})),
            ):
                directory = root / "harbor_jobs/job" / name
                directory.mkdir(parents=True)
                (directory / "config.json").write_text(content)
            with patch.object(
                smoke_support.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""),
            ) as run:
                smoke_support.cleanup_benchmark_resources(root, {})
            self.assertEqual(run.call_count, 6)
            self.assertEqual(
                {
                    call.args[0][-1]
                    for call in run.call_args_list
                    if "--filter" in call.args[0]
                },
                {
                    "label=com.docker.compose.project=cvdp_agentic_smoke_unique_1",
                    "label=com.docker.compose.project=smoke_pass__123",
                },
            )
            self.assertEqual(
                run.call_args_list[-1].args[0],
                ["docker", "network", "rm", "cvdp-bridge-synthetic-unit"],
            )

    def test_live_tools_are_importable_without_starting_docker(self):
        from tools import verify_harbor_live, verify_native_live

        self.assertEqual(len(list(verify_harbor_live.synthetic_rows())), 3)
        self.assertTrue(callable(verify_native_live.main))

    def test_environment_does_not_forward_credentials_or_agent_mounts(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "SYNTHETIC_CANARY",
                    "CVDP_AGENT_MOUNTS": "SYNTHETIC_CANARY",
                    "DOCKER_HOST": "SYNTHETIC_CANARY",
                    "PYTHONPATH": "SYNTHETIC_CANARY",
                },
            ):
                environment = smoke_support.clean_environment(Path(temporary))
            self.assertNotIn("SYNTHETIC_CANARY", environment.values())
            self.assertNotIn("OPENAI_API_KEY", environment)
            self.assertNotIn("CVDP_AGENT_MOUNTS", environment)
            self.assertEqual(environment["HOME"], str(Path(temporary) / "home"))

    def test_bootstrap_disables_dotenv_discovery_from_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / ".env").write_text("SYNTHETIC_DOTENV=must-not-load\n")
            (source / "run_benchmark.py").write_text(
                "import dotenv, os\ndotenv.load_dotenv()\n"
                "assert 'SYNTHETIC_DOTENV' not in os.environ\nprint('isolated')\n"
            )
            environment = smoke_support.clean_environment(root)
            environment.pop("PYTHON_DOTENV_DISABLED")
            with patch.object(smoke_support, "REPO_ROOT", source):
                command = smoke_support.benchmark_command()
            smoke_support.run_logged(
                command, root, environment, "result.log", timeout=30
            )
            self.assertEqual((root / "result.log").read_text(), "isolated\n")

    @unittest.skipUnless(os.name == "posix", "POSIX process groups required")
    def test_timeout_kills_descendant_even_when_parent_exits_on_term(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = smoke_support.clean_environment(root)
            child = "import os,signal,time; from pathlib import Path; signal.signal(signal.SIGTERM,signal.SIG_IGN); Path('child.pid').write_text(str(os.getpid())); time.sleep(60)"
            parent = "import subprocess,sys; subprocess.Popen([sys.executable,'-c',sys.argv[1]]).wait()"
            with self.assertRaises(subprocess.TimeoutExpired):
                smoke_support.run_logged(
                    [sys.executable, "-c", parent, child],
                    root,
                    environment,
                    "timeout.log",
                    timeout=3,
                )
            pid = int((root / "child.pid").read_text())
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                try:
                    process = psutil.Process(pid)
                    if process.status() == psutil.STATUS_ZOMBIE:
                        return
                except psutil.NoSuchProcess:
                    return
                time.sleep(0.01)
            # Clean up our own synthetic child before reporting a regression.
            process.kill()
            self.fail("Synthetic descendant survived process-group timeout cleanup")


if __name__ == "__main__":
    unittest.main()
