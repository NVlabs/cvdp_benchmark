# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks of terminal flags in both production shell generators."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.agent_terminal import agent_run_terminal_flags
from src.config_manager import ConfigManager, config
from src.dataset_processor import AgenticProcessor
from src.repository import AgenticRepository, Repository
from tools.smoke_support import cleanup_benchmark_resources


class AgentTerminalTests(unittest.TestCase):
    def test_modes_and_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ConfigManager(env_file=None).get("CVDP_AGENT_TTY"), "auto")
        for value in (None, "", "  ", "auto", " AUTO "):
            self.assertEqual(agent_run_terminal_flags(value), "")
        self.assertEqual(
            agent_run_terminal_flags(" Always ").split(),
            ["--no-TTY=false", "--interactive=false"],
        )
        self.assertEqual(
            agent_run_terminal_flags("never").split(),
            ["--no-TTY", "--interactive=false"],
        )
        for value in (True, [], "alway", "always # comment", "always; touch injected"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "CVDP_AGENT_TTY"),
            ):
                agent_run_terminal_flags(value)

    def test_generated_flags_debug_shell_and_exit_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            issue = root / "work" / "harness" / "1"
            issue.mkdir(parents=True)
            compose = issue / "docker-compose-agent.yml"
            compose.write_text("services: {agent: {image: offline-placeholder}}\n")
            binary = root / "docker"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "if sys.argv[1] == 'compose' and 'run' in sys.argv:\n"
                "    print('ARGS:' + json.dumps(sys.argv[1:]))\n"
                "    sys.exit(int(os.environ['STUB_EXIT']))\n"
            )
            binary.chmod(0o755)
            environment = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}"}
            with patch("src.repository.os.sync"), patch("src.repository.time.sleep"):
                for cls in (Repository, AgenticRepository, AgenticProcessor):
                    owner = cls.__new__(cls)
                    owner.id = 1
                    owner.network_name = None
                    for mode in ("auto", "always", "never"):
                        with patch.dict(
                            config.config,
                            {"CVDP_AGENT_TTY": mode, "DOCKER_AGENT_MEMORY_LIMIT": None},
                        ):
                            owner.create_agent_script(
                                str(compose), project_name="synthetic_terminal_1"
                            )
                        script = issue / "run_docker_agent.sh"
                        with patch(
                            "tools.smoke_support.subprocess.run",
                            return_value=subprocess.CompletedProcess(
                                [], 0, stdout="", stderr=""
                            ),
                        ) as cleanup:
                            cleanup_benchmark_resources(root, {})
                        self.assertEqual(cleanup.call_count, 2)
                        for call in cleanup.call_args_list:
                            self.assertEqual(
                                call.args[0][-1],
                                "label=com.docker.compose.project=synthetic_terminal_1",
                            )
                        subprocess.run(["bash", "-n", str(script)], check=True)
                        for debug in (False, True):
                            for status in (0, 17):
                                with self.subTest(
                                    owner=cls.__name__,
                                    mode=mode,
                                    debug=debug,
                                    status=status,
                                ):
                                    result = subprocess.run(
                                        [
                                            "bash",
                                            str(script),
                                            *(["-d"] if debug else []),
                                        ],
                                        env={**environment, "STUB_EXIT": str(status)},
                                        stdin=subprocess.DEVNULL,
                                        capture_output=True,
                                        text=True,
                                        timeout=10,
                                    )
                                    self.assertEqual(
                                        result.returncode, status, result.stderr
                                    )
                                    args = json.loads(
                                        next(
                                            line[5:]
                                            for line in result.stdout.splitlines()
                                            if line.startswith("ARGS:")
                                        )
                                    )
                                    expected = (
                                        []
                                        if debug
                                        else agent_run_terminal_flags(mode).split()
                                    )
                                    terminal_args = [
                                        arg
                                        for arg in args
                                        if arg.startswith(("--no-TTY", "--interactive"))
                                    ]
                                    self.assertEqual(terminal_args, expected)
                                    self.assertEqual("--entrypoint" in args, debug)

    def test_bad_mode_fails_before_native_preparation(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for entrypoint in ("run_benchmark.py", "run_samples.py"):
                with self.subTest(entrypoint=entrypoint):
                    prefix = root / "must-not-exist"
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(repo / entrypoint),
                            "-f",
                            str(root / "missing.jsonl"),
                            "-p",
                            str(prefix),
                        ],
                        cwd=root,
                        env={
                            **os.environ,
                            "CVDP_AGENT_TTY": "always # typo",
                            "PYTHON_DOTENV_DISABLED": "1",
                        },
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(
                        result.returncode, 2, result.stdout + result.stderr
                    )
                    self.assertIn(
                        "CVDP_AGENT_TTY must be", result.stdout + result.stderr
                    )
                    self.assertFalse(prefix.exists())


if __name__ == "__main__":
    unittest.main()
