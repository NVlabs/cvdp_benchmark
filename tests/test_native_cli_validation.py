# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native CLI validation before expensive work, using no benchmark data."""

import argparse
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_samples
from src.argparse_common import add_common_arguments


REPO_ROOT = Path(__file__).resolve().parents[1]


class NativeCLIValidationTests(unittest.TestCase):
    def test_invalid_memory_limit_fails_before_dataset_or_output_preparation(self):
        for script in ("run_benchmark.py", "run_samples.py"):
            for setting in ("DOCKER_AGENT_MEMORY_LIMIT", "DOCKER_HARNESS_MEMORY_LIMIT"):
                with (
                    self.subTest(script=script, setting=setting),
                    tempfile.TemporaryDirectory() as temporary,
                ):
                    root = Path(temporary)
                    prefix = root / "output"
                    # An absent dataset would fail if startup continued into data
                    # preparation. LLM mode must still reject configuration first.
                    environment = {
                        **os.environ,
                        "DOCKER_AGENT_MEMORY_LIMIT": "",
                        "DOCKER_HARNESS_MEMORY_LIMIT": "",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        setting: "12 g",
                    }
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / script),
                            "-f",
                            str(root / "missing-synthetic.jsonl"),
                            "-p",
                            str(prefix),
                            "--llm",
                            "--model",
                            "synthetic-unused",
                        ],
                        cwd=root,
                        env=environment,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    output = result.stdout + result.stderr
                    self.assertEqual(result.returncode, 2, output)
                    self.assertIn(f"{setting} must be a positive byte count", output)
                    self.assertNotIn("Traceback", output)
                    self.assertFalse(prefix.exists())

    def test_samples_forwards_native_queue_timeout_without_parser_bookkeeping(self):
        with tempfile.TemporaryDirectory() as temporary:
            parser = argparse.ArgumentParser()
            add_common_arguments(parser)
            args = parser.parse_args(
                [
                    "-f",
                    "synthetic-unused.jsonl",
                    "-p",
                    str(Path(temporary) / "run"),
                    "-q",
                    "37",
                ]
            )
            validation = {"required": False, "validation_passed": True}
            with (
                patch(
                    "src.commercial_eda.validate_commercial_eda_setup",
                    return_value=validation,
                ),
                patch("src.commercial_eda.print_commercial_eda_info"),
                patch.object(
                    run_samples.network_util,
                    "generate_network_name",
                    return_value="synthetic-network",
                ),
                patch.object(
                    run_samples.network_util,
                    "create_docker_network",
                    return_value=False,
                ),
                patch.object(run_samples.subprocess, "run") as execute,
                patch.object(run_samples, "combine_reports"),
                redirect_stdout(io.StringIO()),
            ):
                run_samples.run_samples(args, n_samples=2, k_threshold=1)

            self.assertEqual(execute.call_count, 2)
            for index, call in enumerate(execute.call_args_list, 1):
                command = call.args[0]
                self.assertEqual(command[:2], ["python", "run_benchmark.py"])
                # Parse the actual child command: leaking a private tracking flag
                # would make the benchmark CLI reject the sample before running.
                forwarded = parser.parse_args(command[2:])
                self.assertEqual(forwarded.queue_timeout, 37)
                self.assertEqual(
                    forwarded.prefix, str(Path(temporary) / "run" / f"sample_{index}")
                )


if __name__ == "__main__":
    unittest.main()
