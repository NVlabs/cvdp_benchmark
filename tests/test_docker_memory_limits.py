# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline memory-limit tests; generated scripts execute a stub Docker binary."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

from src.config_manager import ConfigManager, config
from src.dataset_processor import AgenticProcessor
from src.docker_resources import compose_file_args, parse_memory_limit
from src.repository import AgenticRepository, Repository


HARNESS_LIMIT = "DOCKER_HARNESS_MEMORY_LIMIT"
AGENT_LIMIT = "DOCKER_AGENT_MEMORY_LIMIT"


class MemoryLimitParsingTests(unittest.TestCase):
    def test_valid_limits_are_normalized_to_bytes(self):
        for value, expected in (
            (None, None),
            ("", None),
            (" \t", None),
            ("8388608", 8388608),
            ("8388608b", 8388608),
            ("8192k", 8388608),
            ("8192KB", 8388608),
            ("512m", 536870912),
            (" 512MB ", 536870912),
            ("1.5g", 1610612736),
            ("12GB", 12884901888),
        ):
            with self.subTest(value=value):
                self.assertEqual(parse_memory_limit(value, HARNESS_LIMIT), expected)

    def test_invalid_limits_are_rejected(self):
        for value in (
            "0",
            "0g",
            "-1",
            "-4g",
            "unlimited",
            "1e9",
            "1tb",
            "0.1b",
            "1GiB",
            "1 g",
            "2g; touch /tmp/injection",
            "$(id)",
            "2g\n--privileged",
            str(2**63),
            True,
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, HARNESS_LIMIT):
                    parse_memory_limit(value, HARNESS_LIMIT)

    def test_configs_default_to_unset(self):
        with patch.dict(os.environ, {}, clear=True):
            fresh = ConfigManager(env_file=None)
        self.assertIsNone(fresh.get(HARNESS_LIMIT))
        self.assertIsNone(fresh.get(AGENT_LIMIT))


class ComposeOverrideTests(unittest.TestCase):
    def test_unset_does_not_read_or_write_compose(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "absent compose.yml"
            for value in (None, "", " "):
                self.assertEqual(
                    shlex.split(compose_file_args(str(path), value, AGENT_LIMIT)),
                    ["-f", str(path)],
                )
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_override_preserves_input_and_limits_every_service(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "docker compose.yml"
            original = "# Keep task YAML intact\nservices:\n  harness:\n    image: stub\n  helper:\n    image: stub\n"
            path.write_text(original)
            arguments = shlex.split(compose_file_args(str(path), "1.5g", HARNESS_LIMIT))
            self.assertEqual(arguments[:3], ["-f", str(path), "-f"])
            override_path = Path(arguments[3])
            self.assertEqual(override_path.name, "docker compose.memory-limit.yml")
            override = yaml.safe_load(override_path.read_text())
            self.assertEqual(set(override["services"]), {"harness", "helper"})
            for service in override["services"].values():
                self.assertEqual(service["mem_limit"], 1610612736)
                self.assertEqual(service["memswap_limit"], service["mem_limit"])
                self.assertEqual(
                    int(service["deploy"]["resources"]["limits"]["memory"]),
                    service["mem_limit"],
                )
            self.assertEqual(path.read_text(), original)
            # A saved override from a previous run is not used when disabled.
            self.assertEqual(
                shlex.split(compose_file_args(str(path), None, HARNESS_LIMIT)),
                ["-f", str(path)],
            )

    def test_invalid_setting_does_not_touch_compose(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "compose.yml"
            path.write_text("services: {harness: {image: stub}}\n")
            with self.assertRaisesRegex(ValueError, HARNESS_LIMIT):
                compose_file_args(str(path), "4g; false", HARNESS_LIMIT)
            self.assertEqual(list(Path(temporary).iterdir()), [path])

    def test_reservations_cannot_exceed_new_memory_limit(self):
        for constraint in (
            {"mem_reservation": "3g"},
            {"deploy": {"resources": {"reservations": {"memory": "3g"}}}},
        ):
            with (
                self.subTest(constraint=constraint),
                tempfile.TemporaryDirectory() as temporary,
            ):
                path = Path(temporary) / "compose.yml"
                path.write_text(
                    yaml.safe_dump(
                        {"services": {"harness": {"image": "stub", **constraint}}}
                    )
                )
                original = path.read_bytes()
                with self.assertRaisesRegex(
                    ValueError, f"{HARNESS_LIMIT}=.*is below.*reservation"
                ):
                    compose_file_args(str(path), "2g", HARNESS_LIMIT)
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(list(Path(temporary).iterdir()), [path])

    def test_dynamic_reservation_fails_with_actionable_message(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "compose.yml"
            path.write_text(
                "services: {harness: {image: stub, mem_reservation: '${RESERVATION:-512m}'}}\n"
            )
            with self.assertRaisesRegex(ValueError, "must be a literal memory size"):
                compose_file_args(str(path), "2g", HARNESS_LIMIT)

    def test_zero_reservation_remains_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "compose.yml"
            path.write_text("services: {harness: {image: stub, mem_reservation: 0m}}\n")
            self.assertEqual(
                len(shlex.split(compose_file_args(str(path), "2g", HARNESS_LIMIT))), 4
            )

    def test_memory_override_preserves_service_and_deploy_cpu_and_pid_limits(self):
        docker = shutil.which("docker")
        if docker is None:
            self.skipTest("Docker CLI is unavailable; no daemon needed for config")
        version = subprocess.run(
            [docker, "compose", "version"], capture_output=True, text=True
        )
        if version.returncode:
            self.skipTest("Docker Compose plugin is unavailable")
        constraints = (
            ({"cpus": 0.5}, {"cpus": 0.5}),
            ({"cpus": "${CVDP_TEST_CPUS:-0.5}"}, {"cpus": 0.5}),
            (
                {"cpus": 0.5, "deploy": {"resources": {"limits": {"cpus": "0.5"}}}},
                {"cpus": 0.5},
            ),
            ({"deploy": {"resources": {"limits": {"cpus": "0.5"}}}}, {"cpus": 0.5}),
            ({"pids_limit": 32}, {"pids": 32}),
            ({"pids_limit": -1}, {"pids": -1}),
            (
                {"pids_limit": 32, "deploy": {"resources": {"limits": {"pids": 32}}}},
                {"pids": 32},
            ),
            ({"deploy": {"resources": {"limits": {"pids": 32}}}}, {"pids": 32}),
            ({"cpus": 0.5, "pids_limit": 32}, {"cpus": 0.5, "pids": 32}),
        )
        for constraint, expected in constraints:
            with (
                self.subTest(constraint=constraint),
                tempfile.TemporaryDirectory() as temporary,
            ):
                path = Path(temporary) / "compose.yml"
                base = {
                    "services": {
                        "harness": {"image": "offline-placeholder", **constraint}
                    }
                }
                path.write_text(yaml.safe_dump(base))
                original = path.read_bytes()
                command = [docker, "compose", "-f", str(path), "-p", "memory-cpu-test"]
                environment = {**os.environ, "CVDP_TEST_CPUS": "0.5"}
                baseline = subprocess.run(
                    command + ["config", "--format", "json"],
                    env=environment,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(baseline.returncode, 0, baseline.stderr)
                arguments = shlex.split(
                    compose_file_args(str(path), "128m", HARNESS_LIMIT)
                )
                merged = subprocess.run(
                    [
                        docker,
                        "compose",
                        *arguments,
                        "-p",
                        "memory-cpu-test",
                        "config",
                        "--format",
                        "json",
                    ],
                    env=environment,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(merged.returncode, 0, merged.stderr)
                service = json.loads(merged.stdout)["services"]["harness"]
                for field, value in expected.items():
                    self.assertEqual(
                        float(service["deploy"]["resources"]["limits"][field]), value
                    )
                self.assertEqual(int(service["mem_limit"]), 128 * 1024**2)
                self.assertEqual(path.read_bytes(), original)

    def test_compose_merges_existing_deploy_constraints_without_conflict(self):
        docker = shutil.which("docker")
        if docker is None:
            self.skipTest("Docker CLI is unavailable; no daemon needed for config")
        version = subprocess.run(
            [docker, "compose", "version"], capture_output=True, text=True
        )
        if version.returncode:
            self.skipTest("Docker Compose plugin is unavailable")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "compose with spaces.yml"
            base = {
                "services": {
                    "harness": {
                        "image": "offline-placeholder",
                        "mem_limit": "1g",
                        "memswap_limit": "2g",
                        "deploy": {
                            "resources": {
                                "limits": {"memory": "1g", "cpus": "1.5"},
                                "reservations": {"memory": "512m"},
                            }
                        },
                        "environment": {"OFFLINE": "true"},
                        "depends_on": ["helper"],
                    },
                    "helper": {"image": "offline-placeholder"},
                }
            }
            path.write_text(yaml.safe_dump(base))
            arguments = shlex.split(compose_file_args(str(path), "3g", HARNESS_LIMIT))
            result = subprocess.run(
                [
                    docker,
                    "compose",
                    *arguments,
                    "-p",
                    "memory-offline-test",
                    "config",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            services = json.loads(result.stdout)["services"]
            for service in services.values():
                self.assertEqual(int(service["mem_limit"]), 3 * 1024**3)
                self.assertEqual(service["memswap_limit"], service["mem_limit"])
                self.assertEqual(
                    service["deploy"]["resources"]["limits"]["memory"],
                    service["mem_limit"],
                )
            self.assertEqual(
                float(services["harness"]["deploy"]["resources"]["limits"]["cpus"]), 1.5
            )
            self.assertEqual(
                int(
                    services["harness"]["deploy"]["resources"]["reservations"]["memory"]
                ),
                512 * 1024**2,
            )
            self.assertEqual(services["harness"]["environment"], {"OFFLINE": "true"})
            self.assertEqual(yaml.safe_load(path.read_text()), base)


class GeneratedLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="memory limit ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.issue = self.root / "work" / "harness" / "1"
        self.issue.mkdir(parents=True)
        binary_dir = self.root / "bin"
        binary_dir.mkdir()
        self.calls = self.root / "docker_calls.jsonl"
        docker = binary_dir / "docker"
        # No Docker daemon command is executed by these script tests.
        docker.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "with open(os.environ['TEST_DOCKER_CALLS'], 'a') as output:\n"
            "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        )
        docker.chmod(0o755)
        self.environment = {
            **os.environ,
            "PATH": f"{binary_dir}{os.pathsep}{os.environ['PATH']}",
            "TEST_DOCKER_CALLS": str(self.calls),
        }
        self.enterContext(patch("src.repository.os.sync"))
        self.enterContext(patch("src.repository.time.sleep"))

    def compose(self, filename, service, heavy=False):
        content = {"services": {service: {"image": "offline-placeholder"}}}
        if heavy:
            content["services"][service]["volumes"] = ["workspace:/code"]
            content["volumes"] = {"workspace": {"external": True}}
        else:
            content["services"][service]["volumes"] = ["./src:/code/src"]
        path = self.issue / filename
        path.write_text(yaml.safe_dump(content))
        return path

    def run_script_and_check(self, script, limit, service):
        for debug in (False, True):
            with self.subTest(debug=debug):
                self.calls.write_text("")
                result = subprocess.run(
                    ["bash", str(script), *(["-d"] if debug else [])],
                    env=self.environment,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                calls = [
                    json.loads(line) for line in self.calls.read_text().splitlines()
                ]
                runs = [
                    call for call in calls if call[0] == "compose" and "run" in call
                ]
                self.assertEqual(len(runs), 1)
                command = runs[0]
                files = [
                    command[i + 1]
                    for i, argument in enumerate(command)
                    if argument == "-f"
                ]
                self.assertEqual(len(files), 2 if limit else 1)
                self.assertEqual(command[-1], service)
                self.assertEqual("--entrypoint" in command, debug)
                self.assertNotIn("--memory", command)
                self.assertNotIn("--memory-swap", command)
                if limit:
                    memory = yaml.safe_load(Path(files[1]).read_text())["services"][
                        service
                    ]
                    self.assertEqual(
                        memory["mem_limit"], parse_memory_limit(limit, "test")
                    )
                    self.assertEqual(memory["memswap_limit"], memory["mem_limit"])

    def test_harness_launch_regular_and_heavy_with_separate_config(self):
        for repository_class in (Repository, AgenticRepository):
            for limit in (None, "", "4g"):
                with self.subTest(repository=repository_class.__name__, limit=limit):
                    repo = repository_class.__new__(repository_class)
                    repo.id = 1
                    repo.network_name = None
                    repo.manage_network = False
                    repo.debug = False
                    repo.log_run = Mock(return_value=(0, "pass"))
                    heavy = repository_class is AgenticRepository
                    path = self.compose("docker-compose.yml", "harness", heavy)
                    original = path.read_bytes()
                    command = "-w /rundir" if heavy else "-w /code/rundir"
                    with patch.dict(
                        config.config, {HARNESS_LIMIT: limit, AGENT_LIMIT: "9g"}
                    ):
                        self.assertEqual(
                            repo.log_docker(
                                str(path), command, "harness", "unused.log"
                            ),
                            (0, "pass"),
                        )
                    repo.log_run.assert_called_once()
                    script = Path(repo.log_run.call_args.args[0])
                    self.run_script_and_check(script, limit, "harness")
                    self.assertEqual(path.read_bytes(), original)

    def test_agent_launch_generators_regular_heavy_and_processor_fallback(self):
        for owner_class in (Repository, AgenticRepository, AgenticProcessor):
            for limit in (None, "", "2g"):
                with self.subTest(owner=owner_class.__name__, limit=limit):
                    owner = owner_class.__new__(owner_class)
                    owner.id = 1
                    owner.network_name = None
                    path = self.compose(
                        "docker-compose-agent.yml",
                        "agent",
                        owner_class is AgenticRepository,
                    )
                    original = path.read_bytes()
                    with patch.dict(
                        config.config, {HARNESS_LIMIT: "9g", AGENT_LIMIT: limit}
                    ):
                        owner.create_agent_script(
                            str(path), project_name="offline-agent"
                        )
                    self.run_script_and_check(
                        self.issue / "run_docker_agent.sh", limit, "agent"
                    )
                    self.assertEqual(path.read_bytes(), original)

    def test_invalid_harness_config_prevents_launch(self):
        repo = Repository.__new__(Repository)
        repo.id = 1
        repo.network_name = None
        repo.log_run = Mock()
        path = self.compose("docker-compose.yml", "harness")
        with patch.dict(config.config, {HARNESS_LIMIT: "2g; false"}):
            with self.assertRaisesRegex(ValueError, HARNESS_LIMIT):
                repo.log_docker(str(path), "", "harness", "unused.log")
        repo.log_run.assert_not_called()
        self.assertFalse((self.issue / "run_docker_harness_harness.sh").exists())

    def test_objective_preserves_reservation_conflict_before_launch(self):
        repo = Repository.__new__(Repository)
        repo.id = 1
        repo.network_name = None
        repo.issue_path = str(self.issue)
        repo.logfile = str(self.issue / "report")
        repo.docker_cmd = Mock(return_value="")
        repo.log_run = Mock()
        path = self.compose("docker-compose.yml", "harness")
        compose = yaml.safe_load(path.read_text())
        compose["services"]["harness"]["mem_reservation"] = "3g"
        path.write_text(yaml.safe_dump(compose))

        with patch.dict(config.config, {HARNESS_LIMIT: "2g"}):
            with self.assertRaisesRegex(
                ValueError,
                f"{HARNESS_LIMIT}=.*is below service 'harness' mem_reservation",
            ):
                repo.obj()

        repo.log_run.assert_not_called()
        self.assertFalse((self.issue / "run_docker_harness_harness.sh").exists())
        self.assertFalse((self.issue / "docker-compose.memory-limit.yml").exists())

    def test_reused_workspace_excludes_overrides_from_solution_mounts_and_changes(self):
        processor = AgenticProcessor.__new__(AgenticProcessor)
        (self.issue / "rtl").mkdir()
        compose_paths = [
            self.compose("docker-compose.yml", "harness"),
            self.compose("docker-compose-agent.yml", "agent"),
        ]
        for path in compose_paths:
            compose_file_args(str(path), "2g", AGENT_LIMIT)
        snapshots = processor._snapshot_agent_infrastructure_files(str(self.issue))
        with patch.dict(os.environ, {processor.AGENT_WORKSPACE_ROOTS_OVERRIDE: ""}):
            roots = processor._get_agent_workspace_roots(str(self.issue))
        self.assertEqual(roots, ["rtl"])
        mounts = processor._agent_bind_volumes_for_roots(roots)
        self.assertFalse(any("memory-limit.yml" in mount for mount in mounts))
        for path in compose_paths:
            arguments = shlex.split(compose_file_args(str(path), "4g", AGENT_LIMIT))
            generated_name = Path(arguments[3]).name
            self.assertNotIn(generated_name, snapshots)
            self.assertEqual(
                processor._classify_agent_change_path(generated_name, roots),
                ("ignored", "generated_artifact"),
            )
            self.assertEqual(
                processor._classify_agent_change_path(f"rtl/{generated_name}", roots),
                ("accepted", None),
            )
        # Updating generated launch configuration is not an agent violation.
        self.assertEqual(
            processor._detect_agent_infrastructure_file_changes(
                str(self.issue), snapshots
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
