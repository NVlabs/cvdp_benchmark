# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline regressions protecting existing Docker workspace volumes."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from src import git_utils
from src.dataset_processor import AgenticProcessor
from src.repository import AgenticRepository, Repository
from src.preparation import PreparationError


class DockerVolumeState:
    """Model Docker's existing-name reuse without calling a Docker daemon."""

    def __init__(self):
        self.volumes = {}
        self.calls = []
        self.claim_before_create = False
        self.in_use = set()

    def run(self, command, **kwargs):
        self.calls.append(command)
        if command[:2] != ["docker", "volume"]:
            raise AssertionError(f"Unexpected external command: {command}")
        operation = command[2]
        name = command[-1]
        stdout, code = "", 0
        if operation == "ls":
            stdout = "\n".join(self.volumes)
        elif operation == "create":
            if self.claim_before_create:
                self.volumes.setdefault(
                    name, {"owner": "foreign", "content": "user files"}
                )
            owner = command[command.index("--label") + 1].split("=", 1)[1]
            self.volumes.setdefault(name, {"owner": owner, "content": ""})
        elif operation == "inspect":
            code = int(name not in self.volumes)
            stdout = self.volumes.get(name, {}).get("owner") or ""
        elif operation == "rm":
            if name in self.in_use:
                code = 1
            else:
                self.volumes.pop(name, None)
        else:
            raise AssertionError(f"Unexpected Docker operation: {command}")
        if code and kwargs.get("check"):
            raise subprocess.CalledProcessError(code, command)
        return subprocess.CompletedProcess(command, code, stdout=stdout, stderr="")


class WorkspaceOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.docker = DockerVolumeState()
        self.enterContext(
            patch("src.git_utils.subprocess.run", side_effect=self.docker.run)
        )
        self.enterContext(
            patch.object(git_utils.GitRepositoryManager, "_ensure_patch_image")
        )
        temp = tempfile.TemporaryDirectory(prefix="cvdp-volume-ownership-")
        self.addCleanup(temp.cleanup)
        self.manager = git_utils.GitRepositoryManager(temp.name)
        self.manager.get_or_create_mirror = Mock(return_value="synthetic-mirror")
        self.manager._prepare_patch_files = Mock()
        self.manager._fix_volume_ownership = Mock()

    def test_same_datapoint_gets_distinct_workspaces_and_independent_cleanup(self):
        names = [
            git_utils.new_workspace_volume_name("cvdp_agentic_heavy_synthetic_1")
            for _ in range(2)
        ]
        self.assertNotEqual(*names)
        self.manager._run_patch_container = Mock(return_value=True)
        for name in names:
            self.assertTrue(
                self.manager.create_volume_with_checkout("synthetic", "commit", name)
            )
        self.assertNotEqual(*(self.manager.volume_owners[name] for name in names))
        self.assertTrue(self.manager.cleanup_volume(names[0]))
        self.assertNotIn(names[0], self.docker.volumes)
        self.assertIn(names[1], self.docker.volumes)

    def test_existing_unlabelled_volume_is_never_written_or_removed(self):
        self.docker.volumes["existing"] = {"owner": None, "content": "user files"}
        self.manager._run_patch_container = Mock()
        self.assertFalse(
            self.manager.create_volume_with_checkout("synthetic", "commit", "existing")
        )
        self.manager._run_patch_container.assert_not_called()
        self.assertEqual(
            self.docker.volumes["existing"], {"owner": None, "content": "user files"}
        )
        self.assertFalse(any(call[2] in ("create", "rm") for call in self.docker.calls))
        self.assertNotIn("existing", self.manager.volume_owners)

    def test_creation_race_does_not_adopt_foreign_volume(self):
        self.docker.claim_before_create = True
        self.manager._run_patch_container = Mock()
        self.assertFalse(
            self.manager.create_volume_with_checkout("synthetic", "commit", "raced")
        )
        self.manager._run_patch_container.assert_not_called()
        self.assertEqual(
            self.docker.volumes["raced"], {"owner": "foreign", "content": "user files"}
        )
        self.assertFalse(any(call[2] == "rm" for call in self.docker.calls))

    def test_failed_partial_checkout_removes_only_its_owned_volume(self):
        self.docker.volumes["other"] = {"owner": "foreign", "content": "user files"}

        def partial(*args):
            self.docker.volumes["partial"]["content"] = "partial checkout"
            return False

        self.manager._run_patch_container = Mock(side_effect=partial)
        self.assertFalse(
            self.manager.create_volume_with_checkout("synthetic", "commit", "partial")
        )
        self.assertNotIn("partial", self.docker.volumes)
        self.assertNotIn("partial", self.manager.volume_owners)
        self.assertEqual(self.docker.volumes["other"]["content"], "user files")

    def test_preparation_exception_cleans_owned_partial_volume(self):
        self.manager._prepare_patch_files.side_effect = OSError(
            "synthetic write failure"
        )
        self.manager._run_patch_container = Mock()
        self.assertFalse(
            self.manager.create_volume_with_checkout("synthetic", "commit", "partial")
        )
        self.manager._run_patch_container.assert_not_called()
        self.assertNotIn("partial", self.docker.volumes)

    def test_cleanup_refuses_foreign_and_replacement_volumes(self):
        self.manager._run_patch_container = Mock(return_value=True)
        self.assertTrue(
            self.manager.create_volume_with_checkout("synthetic", "commit", "owned")
        )
        owner = self.manager.volume_owners["owned"]
        self.docker.volumes["owned"] = {
            "owner": "replacement",
            "content": "new user files",
        }
        self.assertFalse(self.manager.cleanup_volume("owned"))
        self.assertFalse(git_utils.cleanup_owned_volume("owned", None))
        self.assertFalse(git_utils.cleanup_owned_volume("owned", owner))
        self.assertEqual(self.docker.volumes["owned"]["content"], "new user files")
        self.assertFalse(any(call[2] == "rm" for call in self.docker.calls))

    def test_cleanup_does_not_force_remove_an_in_use_volume(self):
        git_utils.create_owned_volume("active", "owner")
        self.docker.in_use.add("active")
        self.assertFalse(git_utils.cleanup_owned_volume("active", "owner"))
        self.assertIn("active", self.docker.volumes)
        removals = [call for call in self.docker.calls if call[2] == "rm"]
        self.assertEqual(removals, [["docker", "volume", "rm", "active"]])

    def test_repository_cleanup_requires_matching_owner(self):
        repo = AgenticRepository.__new__(AgenticRepository)
        repo.volume_name = "foreign"
        repo.volume_owner = "wrong-owner"
        self.docker.volumes["foreign"] = {
            "owner": "real-owner",
            "content": "user files",
        }
        repo.clean_up()
        self.assertEqual(self.docker.volumes["foreign"]["content"], "user files")
        self.assertFalse(any(call[2] == "rm" for call in self.docker.calls))

    def test_snapshot_failure_removes_only_its_owned_volume(self):
        processor = AgenticProcessor.__new__(AgenticProcessor)
        self.docker.volumes["workspace"] = {
            "owner": "workspace-owner",
            "content": "source files",
        }

        def fail_copy(command, **kwargs):
            if command[:2] == ["docker", "run"]:
                raise subprocess.CalledProcessError(1, command)
            return self.docker.run(command, **kwargs)

        with (
            patch("src.git_utils.subprocess.run", side_effect=fail_copy),
            patch("atexit.register"),
        ):
            self.assertEqual(
                processor._create_before_snapshot_volume("workspace", "/unused"),
                (None, None),
            )
        self.assertEqual(
            self.docker.volumes,
            {
                "workspace": {"owner": "workspace-owner", "content": "source files"},
            },
        )

    def test_snapshot_exit_cleanup_refuses_a_foreign_replacement(self):
        processor = AgenticProcessor.__new__(AgenticProcessor)

        def copy(command, **kwargs):
            if command[:2] == ["docker", "run"]:
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            return self.docker.run(command, **kwargs)

        with (
            patch("src.git_utils.subprocess.run", side_effect=copy),
            patch("atexit.register") as register,
        ):
            first, owner = processor._create_before_snapshot_volume(
                "workspace", "/unused"
            )
            second, second_owner = processor._create_before_snapshot_volume(
                "workspace", "/unused"
            )
        self.assertNotEqual(first, second)
        self.assertNotEqual(owner, second_owner)
        cleanup, name, saved_owner = register.call_args_list[0].args
        self.assertEqual((name, saved_owner), (first, owner))
        self.docker.volumes[first] = {"owner": "replacement", "content": "user files"}
        self.assertFalse(cleanup(name, saved_owner))
        self.assertEqual(self.docker.volumes[first]["content"], "user files")
        self.assertTrue(git_utils.cleanup_owned_volume(second, second_owner))

    def test_harness_preparation_failure_keeps_registered_ownership_cleanup(self):
        processor = AgenticProcessor.__new__(AgenticProcessor)
        datapoint = "cvdp_agentic_heavy_synthetic_0001"
        processor.prefix = self.manager.cache_dir
        processor.golden = False
        processor.disable_patch = False
        processor.context = {
            datapoint: {"context": {"repo": "synthetic", "commit": "commit"}}
        }
        processor.extract_datapoint = Mock(return_value=({}, "synthetic", 1, {}))
        processor.create_repository = Mock(
            side_effect=OSError("synthetic harness failure")
        )
        self.manager._run_patch_container = Mock(return_value=True)
        with (
            patch("src.dataset_processor.config.get", return_value=None),
            patch(
                "src.dataset_processor.git_utils.get_git_manager",
                return_value=self.manager,
            ),
            patch("atexit.register") as register,
        ):
            with self.assertRaisesRegex(PreparationError, "synthetic harness failure"):
                processor.create_repo(datapoint)
        register.assert_called_once()
        cleanup, name = register.call_args.args
        self.assertIn(name, self.docker.volumes)
        self.assertTrue(cleanup(name))
        self.assertNotIn(name, self.docker.volumes)

    def test_agent_mounts_prepared_unique_workspace_and_rejects_missing_repository(
        self,
    ):
        processor = AgenticProcessor.__new__(AgenticProcessor)
        datapoint = "cvdp_agentic_heavy_synthetic_0001"
        issue = (
            Path(self.manager.cache_dir)
            / "cvdp_agentic_heavy_synthetic"
            / "harness"
            / "1"
        )
        issue.mkdir(parents=True)
        processor.context = {
            datapoint: {"context": {"repo": "synthetic", "commit": "commit"}}
        }
        volume = git_utils.new_workspace_volume_name(datapoint)
        repo = Mock(issue_path=str(issue), volume_name=volume)
        processor.runs = {datapoint: {"repo": repo}}
        processor._get_agent_environment = Mock(return_value={})
        processor._get_agent_mounts = Mock(return_value=[])
        processor._create_before_snapshot_volume = Mock(
            side_effect=RuntimeError("stop before launch")
        )
        with patch("src.dataset_processor.subprocess.Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "stop before launch"):
                processor.agent_run(str(issue), "synthetic-agent", data_id=datapoint)
            launch.assert_not_called()
        compose = yaml.safe_load((issue / "docker-compose-agent.yml").read_text())
        self.assertIn(f"{volume}:/code", compose["services"]["agent"]["volumes"])
        self.assertEqual(
            compose["volumes"], {volume: {"external": True, "name": volume}}
        )
        processor._create_before_snapshot_volume.assert_called_once_with(
            volume, str(issue)
        )

        processor.runs = {}
        processor._create_before_snapshot_volume.reset_mock()
        (issue / "docker-compose-agent.yml").unlink()
        with patch("src.dataset_processor.subprocess.Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "No prepared git workspace"):
                processor.agent_run(str(issue), "synthetic-agent", data_id=datapoint)
            launch.assert_not_called()
        processor._create_before_snapshot_volume.assert_not_called()
        self.assertFalse((issue / "docker-compose-agent.yml").exists())

    def test_replay_scripts_cannot_be_generated_for_unowned_volume(self):
        repo = Repository.__new__(Repository)
        repo.id = 1
        repo.volume_name = "foreign"
        repo.volume_owner = None
        with (
            tempfile.TemporaryDirectory() as root,
            self.assertRaisesRegex(ValueError, "owned volume"),
        ):
            repo.create_workspace_volume_script(root, "synthetic", "commit")


if __name__ == "__main__":
    unittest.main()
