# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline regressions for harness timeouts and service accounting."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.repository import DOCKER_TIMEOUT, Repository


class RepositoryTimeoutTest(unittest.TestCase):
    """Exercise real timeout handling with mocked child processes."""

    def setUp(self) -> None:
        self.repository = Repository.__new__(Repository)

    def test_timeout_returns_explicit_failure_and_runs_cleanup(self) -> None:
        process = Mock(pid=-1, returncode=None)
        process.communicate.side_effect = subprocess.TimeoutExpired(
            "synthetic command", DOCKER_TIMEOUT
        )
        with (
            patch("src.repository.subprocess.Popen", return_value=process),
            patch("src.repository.kill_process_tree") as kill_process,
            patch("src.repository.subprocess.run") as cleanup,
        ):
            status, pid = self.repository.exec_timeout(
                "synthetic command", kill="synthetic cleanup"
            )

        self.assertEqual((status, pid), (124, -1))
        process.communicate.assert_called_once_with(timeout=DOCKER_TIMEOUT)
        kill_process.assert_called_once_with(-1)
        cleanup.assert_called_once_with("synthetic cleanup", shell=True)

    def test_timeout_without_cleanup_command_still_fails(self) -> None:
        process = Mock(pid=-1, returncode=None)
        process.communicate.side_effect = subprocess.TimeoutExpired(
            "synthetic command", DOCKER_TIMEOUT
        )
        with (
            patch("src.repository.subprocess.Popen", return_value=process),
            patch("src.repository.kill_process_tree") as kill_process,
            patch("src.repository.subprocess.run") as cleanup,
        ):
            status, _ = self.repository.exec_timeout("synthetic command")

        self.assertEqual(status, 124)
        kill_process.assert_called_once_with(-1)
        cleanup.assert_not_called()

    def test_completed_process_preserves_exit_status(self) -> None:
        for expected in (0, 1, 137, -9):
            with self.subTest(status=expected):
                process = Mock(pid=-1, returncode=expected)
                with (
                    patch(
                        "src.repository.subprocess.Popen",
                        return_value=process,
                    ),
                    patch("src.repository.kill_process_tree") as kill,
                ):
                    status, _ = self.repository.exec_timeout("synthetic")

                self.assertEqual(status, expected)
                kill.assert_not_called()


class RepositoryServiceAccountingTest(unittest.TestCase):
    """A service failure must not erase other services' results."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "docker-compose.yml").write_text(
            "services:\n  first: {}\n  second: {}\n  third: {}\n"
        )
        self.repository = Repository.__new__(Repository)
        self.repository.debug = False
        self.repository.issue_path = str(self.root)
        self.repository.logfile = str(self.root / "report")
        self.repository.docker_cmd = Mock(return_value="")

    def test_timeout_preserves_passes_and_runs_later_services(self) -> None:
        processes = [
            Mock(pid=-1, returncode=0),
            Mock(pid=-2, returncode=None),
            Mock(pid=-3, returncode=0),
        ]
        processes[1].communicate.side_effect = subprocess.TimeoutExpired(
            "second", DOCKER_TIMEOUT
        )

        def run_service(docker, options, service, log):
            return self.repository.log_run(service, logfile=log)

        self.repository.log_docker = Mock(side_effect=run_service)
        with (
            patch("src.repository.subprocess.Popen", side_effect=processes),
            patch("src.repository.kill_process_tree") as kill,
        ):
            results, errors = self.repository.obj()

        self.assertEqual([item["result"] for item in results], [0, 124, 0])
        self.assertEqual(errors, 1)
        self.assertIsNone(results[0]["error_msg"])
        self.assertIn("status 124", results[1]["error_msg"])
        self.assertIn(f"{DOCKER_TIMEOUT}s", results[1]["error_msg"])
        self.assertIsNone(results[2]["error_msg"])
        self.assertEqual(self.repository.log_docker.call_count, 3)
        self.assertEqual(
            [Path(item["log"]).name for item in results],
            ["report_first.txt", "report_second.txt", "report_third.txt"],
        )
        kill.assert_called_once_with(-2)

    def test_error_count_is_number_of_failed_services(self) -> None:
        for statuses, expected_errors in (
            ([0, 0, 0], 0),
            ([0, 137, 0], 1),
            ([-9, 9, 0], 2),
            ([None, 0, 1], 2),
        ):
            with self.subTest(statuses=statuses):
                expected_results = [
                    {"result": status, "log": f"service_{i}.txt"}
                    for i, status in enumerate(statuses)
                ]
                self.repository.log_docker = Mock(
                    side_effect=expected_results
                )
                results, errors = self.repository.obj()

                self.assertEqual(results, expected_results)
                self.assertEqual(errors, expected_errors)
                self.assertEqual(self.repository.log_docker.call_count, 3)


if __name__ == "__main__":
    unittest.main()
