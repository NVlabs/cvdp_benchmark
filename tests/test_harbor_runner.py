# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline CLI and report integration. Harbor/Docker/model execution is mocked."""

import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from src.argparse_common import add_common_arguments
from src.config_manager import config
from src.adapters.harbor import runner


def synthetic_row(name="widget", category="cid003"):
    return {
        "id": f"cvdp_agentic_{name}",
        "categories": [category, "easy"],
        "prompt": "Write rtl/widget.sv",
        "context": {"docs/spec.md": "Synthetic specification."},
        "harness": {
            "docker-compose.yml": "services:\n  test:\n    image: nvidia/cvdp-sim:v1.0.0\n    command: ['sh', '-c', 'exit 0']\n"
        },
    }


class HarborRunnerTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="harbor runner ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "synthetic.jsonl"
        self.write_dataset([synthetic_row()])
        self.enterContext(
            patch.dict(
                config.config,
                {
                    "DOCKER_AGENT_MEMORY_LIMIT": None,
                    "DOCKER_HARNESS_MEMORY_LIMIT": None,
                    "DOCKER_TIMEOUT": 600,
                    "DOCKER_TIMEOUT_AGENT": 600,
                    "OSS_SIM_IMAGE": "nvidia/cvdp-sim:v1.0.0",
                    "QUEUE_TIMEOUT": None,
                },
            )
        )
        self.provenance = {
            "runner_version": "synthetic-test",
            "runner_commit": "a" * 40,
            "runner_dirty": False,
            "runner_provenance": "git",
            "runner_identity_scope": "report_generation",
        }
        self.enterContext(
            patch(
                "src.runner_provenance._cached_runner_provenance",
                return_value=self.provenance,
            )
        )

    def write_dataset(self, rows):
        self.dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def args(self, *extra):
        parser = argparse.ArgumentParser()
        add_common_arguments(parser)
        runner.add_harbor_arguments(parser)
        args = parser.parse_args(
            ["-f", str(self.dataset), "-p", str(self.root / "output"), *extra]
        )
        runner.validate_harbor_arguments(parser, args)
        return args

    def run_silently(self, args):
        with redirect_stdout(io.StringIO()):
            return runner.run_harbor(args, str(self.dataset))

    def fake_harbor(self, command, **kwargs):
        if command[-1] == "--version":
            return subprocess.CompletedProcess(
                command, 0, runner.HARBOR_VERSION + "\n", ""
            )
        self.assertEqual(command[-2], "--config")
        job = json.loads(Path(command[-1]).read_text())
        self.assertEqual(job["datasets"], [])
        self.assertEqual(job["orchestrator"]["retry"]["max_retries"], 0)
        for task in job["tasks"]:
            name = Path(task["path"]).name
            for attempt in range(job["n_attempts"]):
                trial = (
                    Path(job["jobs_dir"])
                    / job["job_name"]
                    / f"{name}__attempt{attempt}"
                )
                trial.mkdir(parents=True)
                result = {
                    "id": f"{name}-{attempt}",
                    "task_name": name,
                    "task_id": {"path": task["path"]},
                    "trial_name": trial.name,
                    "config": {"task": task},
                    "verifier": None,
                    "exception_info": None,
                    "verifier_result": {"rewards": {"reward": int(attempt == 0)}},
                }
                (trial / "result.json").write_text(json.dumps(result))
        return subprocess.CompletedProcess(command, 0)

    def test_dry_run_uses_exact_filtered_paths_and_never_invokes_harbor(self):
        self.write_dataset(
            [
                synthetic_row(),
                synthetic_row("other"),
                synthetic_row("excluded", "cid010"),
            ]
        )
        args = self.args(
            "--run-with-harbor",
            "--harbor-agent",
            "synthetic",
            "--harbor-dry-run",
            "--id",
            "cvdp_agentic_widget",
        )
        before = self.dataset.read_bytes()
        with patch.object(
            runner.subprocess,
            "run",
            side_effect=AssertionError("No external execution"),
        ):
            config_path = self.run_silently(args)
        job = json.loads(config_path.read_text())
        self.assertEqual([Path(task["path"]).name for task in job["tasks"]], ["widget"])
        self.assertEqual(job["agents"], [{"name": "synthetic", "kwargs": {}}])
        self.assertEqual(self.dataset.read_bytes(), before)
        self.assertFalse((Path(args.prefix) / "report.json").exists())

    def test_stale_export_is_rejected_without_deleting_anything(self):
        export = self.root / "stale"
        export.mkdir()
        sentinel = export / "old-task.txt"
        sentinel.write_text("keep")
        args = self.args("--convert-to-harbor", "--harbor-output-dir", str(export))
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.run_silently(args)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_new_run_preserves_all_attempts_and_calculates_pass_at_k(self):
        args = self.args(
            "--run-with-harbor",
            "--harbor-agent",
            "synthetic",
            "--harbor-n-attempts",
            "3",
            "--harbor-pass-k",
            "2",
        )
        with patch.object(
            runner.subprocess, "run", side_effect=self.fake_harbor
        ) as command:
            report_path = self.run_silently(args)
        self.assertEqual(command.call_count, 2)
        report = json.loads(report_path.read_text())
        self.assertEqual(report["metadata"]["n_samples"], 3)
        for key, value in self.provenance.items():
            self.assertEqual(report["metadata"][key], value)
            self.assertTrue(
                all(sample["metadata"][key] == value for sample in report["samples"])
            )
        problem = report["pass_at_k"]["problems"]["cvdp_agentic_widget"]
        self.assertAlmostEqual(problem["pass_probability"], 2 / 3)
        self.assertEqual(len(problem["sample_results"]), 3)
        provenance = json.loads((Path(args.prefix) / "harbor_import.json").read_text())
        self.assertEqual(len(provenance["trials"]), 3)
        self.assertTrue(
            all(
                (Path(args.prefix) / f"sample_{i:03}" / "raw_result.json").is_file()
                for i in range(3)
            )
        )

    def test_filtered_run_imports_supported_task_from_mixed_dataset(self):
        self.write_dataset([synthetic_row(), synthetic_row("unsupported", "cid010")])
        args = self.args(
            "--run-with-harbor",
            "--harbor-agent",
            "synthetic",
            "--harbor-task-name",
            "widget",
        )
        with patch.object(runner.subprocess, "run", side_effect=self.fake_harbor):
            path = self.run_silently(args)
        self.assertEqual(
            json.loads(path.read_text())["cid003"]["easy"]["Passed Problems"], 1
        )

    def test_standalone_job_import_requires_no_harbor_install(self):
        args = self.args(
            "--run-with-harbor",
            "--harbor-agent",
            "synthetic",
            "--harbor-n-attempts",
            "2",
        )
        with patch.object(runner.subprocess, "run", side_effect=self.fake_harbor):
            self.run_silently(args)
        job = json.loads((Path(args.prefix) / "harbor_job.json").read_text())
        imported_args = self.args(
            "--harbor-report", str(Path(job["jobs_dir"]) / job["job_name"])
        )
        imported_args.prefix = str(self.root / "imported")
        with patch.object(
            runner.subprocess, "run", side_effect=AssertionError("No Harbor invocation")
        ):
            path = self.run_silently(imported_args)
        report = json.loads(path.read_text())
        self.assertEqual(report["metadata"]["n_samples"], 2)
        self.assertAlmostEqual(
            report["pass_at_k"]["metrics"]["avg_success_probability"], 0.5
        )
        self.assertIsNone(report["metadata"]["harbor"]["harbor_version"])

    def test_version_mismatch_prevents_evaluation(self):
        args = self.args("--run-with-harbor", "--harbor-agent", "synthetic")
        with patch.object(
            runner.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, "9.0.0\n", ""),
        ) as command:
            with self.assertRaisesRegex(RuntimeError, "requires Harbor"):
                self.run_silently(args)
        command.assert_called_once()

    def test_default_launch_matches_optional_install_requirements(self):
        requirements = Path(__file__).resolve().parents[1] / "requirements-harbor.txt"
        pins = {
            line.strip()
            for line in requirements.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        args = self.args("--run-with-harbor", "--harbor-agent", "synthetic")
        with patch.object(
            runner.subprocess, "run", side_effect=self.fake_harbor
        ) as launch:
            self.run_silently(args)
        version_command, run_command = [call.args[0] for call in launch.call_args_list]
        prefix = version_command[:-1]
        self.assertEqual(prefix[0], "uvx")
        self.assertEqual(prefix[-1], "harbor")
        self.assertEqual(prefix[1:-1:2], ["--from", "--with"])
        self.assertEqual(set(prefix[2:-1:2]), pins)
        self.assertTrue(prefix[2].startswith("harbor=="))
        self.assertTrue(prefix[4].startswith("daytona=="))
        self.assertIn("daytona==0.121.0", pins)
        self.assertEqual(version_command[-1], "--version")
        self.assertEqual(run_command[:-3], prefix)
        self.assertEqual(run_command[-3:-1], ["run", "--config"])

    def test_explicit_executable_does_not_receive_installer_options(self):
        executable = str(self.root / "isolated environment" / "bin" / "harbor")
        args = self.args(
            "--run-with-harbor",
            "--harbor-agent",
            "synthetic",
            "--harbor-executable",
            executable,
        )
        with patch.object(
            runner.subprocess, "run", side_effect=self.fake_harbor
        ) as launch:
            self.run_silently(args)
        version_command, run_command = [call.args[0] for call in launch.call_args_list]
        self.assertEqual(version_command, [executable, "--version"])
        self.assertEqual(run_command[:-1], [executable, "run", "--config"])

    def test_cli_rejects_unsupported_modes_and_invalid_options(self):
        cases = [
            ("--run-with-harbor",),
            ("--convert-to-harbor", "--harbor-n-attempts", "0"),
            (
                "--run-with-harbor",
                "--harbor-agent",
                "synthetic",
                "--harbor-pass-k",
                "2",
            ),
            ("--convert-to-harbor", "--harbor-job-name", "../escape"),
            ("--convert-to-harbor", "--harbor-reward-threshold", "nan"),
            ("--convert-to-harbor", "--harbor-reward-threshold", "0"),
            ("--convert-to-harbor", "--force-agentic-include-golden"),
            ("--convert-to-harbor", "--repo-url", "unused"),
        ]
        for arguments in cases:
            with (
                self.subTest(arguments=arguments),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.args(*arguments)

    def test_resource_mapping_is_explicit_and_rejects_different_caps(self):
        args = self.args("--convert-to-harbor")
        with patch.dict(
            config.config,
            {
                "DOCKER_AGENT_MEMORY_LIMIT": "512m",
                "DOCKER_TIMEOUT_AGENT": 321,
                "DOCKER_TIMEOUT": 123,
            },
        ):
            conversion = self.run_silently(args)
        task = tomllib.loads((conversion.task_dirs[0] / "task.toml").read_text())
        self.assertEqual(task["environment"]["memory_mb"], 512)
        self.assertEqual(task["agent"]["timeout_sec"], 321)
        self.assertEqual(task["verifier"]["timeout_sec"], 123)
        with patch.dict(
            config.config,
            {"DOCKER_AGENT_MEMORY_LIMIT": "1g", "DOCKER_HARNESS_MEMORY_LIMIT": "2g"},
        ):
            with self.assertRaisesRegex(ValueError, "shares one container"):
                runner.resource_settings()
        with patch.dict(config.config, {"DOCKER_AGENT_MEMORY_LIMIT": "12345678"}):
            with self.assertRaisesRegex(ValueError, "whole MiB"):
                runner.resource_settings()

    def test_inherited_native_queue_timeout_is_ignored_but_explicit_option_rejected(
        self,
    ):
        with patch.dict(config.config, {"QUEUE_TIMEOUT": 3600}):
            args = self.args("--convert-to-harbor")
            self.assertIsNone(args.queue_timeout)
            self.assertEqual(len(self.run_silently(args).task_dirs), 1)
            for option in (
                ("-q", "0"),
                ("--queue-timeout", "30"),
                ("--queue-timeout=30",),
            ):
                with (
                    self.subTest(option=option),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    self.args("--convert-to-harbor", *option)

    def test_nonzero_launch_without_complete_job_preserves_exit_status(self):
        for incomplete_job in (False, True):
            with self.subTest(incomplete_job=incomplete_job):
                args = self.args(
                    "--run-with-harbor",
                    "--harbor-agent",
                    "synthetic",
                    "--harbor-n-attempts",
                    "2",
                )
                args.prefix = str(self.root / f"failed-{incomplete_job}")

                def failed(command, **kwargs):
                    if command[-1] == "--version":
                        return subprocess.CompletedProcess(
                            command, 0, runner.HARBOR_VERSION + "\n", ""
                        )
                    if incomplete_job:
                        job = json.loads(Path(command[-1]).read_text())
                        (Path(job["jobs_dir"]) / job["job_name"]).mkdir(parents=True)
                    return subprocess.CompletedProcess(command, 7)

                with patch.object(runner.subprocess, "run", side_effect=failed):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "Harbor exited with status 7; unable to import complete",
                    ):
                        self.run_silently(args)
                self.assertFalse((Path(args.prefix) / "report.json").exists())

    def test_nonzero_harbor_exit_keeps_recovered_reports_and_fails(self):
        args = self.args("--run-with-harbor", "--harbor-agent", "synthetic")

        def partial(command, **kwargs):
            result = self.fake_harbor(command, **kwargs)
            if "--config" in command:
                result.returncode = 1
            return result

        with patch.object(runner.subprocess, "run", side_effect=partial):
            with self.assertRaisesRegex(RuntimeError, "recovered trial reports"):
                self.run_silently(args)
        self.assertTrue((Path(args.prefix) / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
