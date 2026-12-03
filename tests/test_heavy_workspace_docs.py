# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic checkout/copy regressions; Docker is replaced by a local test stub."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import Mock, patch

from src.dataset_processor import AgenticProcessor
from src.git_utils import GitRepositoryManager, workspace_copy_command
from src.repository import Repository
from src.preparation import PreparationError


# Execute only the host-local checkout/copy portion of the production commands.
# The stub never invokes Docker, changes ownership, or reads any real dataset.
FAKE_DOCKER = r"""
import json, os, pathlib, shutil, subprocess, sys, tempfile
args = sys.argv[1:]
state = pathlib.Path(os.environ["CVDP_TEST_DOCKER_ROOT"])
volumes = state / "volumes"
volumes.mkdir(exist_ok=True)
if args[:3] == ["images", "-q", "patch_image"]:
    print("synthetic-image"); sys.exit(0)
if args[:2] == ["image", "inspect"]:
    sys.exit(0)
if args[0] == "volume":
    labels_file = state / "volume-labels.json"
    labels = json.loads(labels_file.read_text()) if labels_file.exists() else {}
    if args[1] == "ls":
        print("\n".join(sorted(path.name for path in volumes.iterdir())))
        sys.exit(0)
    target = volumes / args[-1]
    if args[1] == "inspect":
        if not target.exists(): sys.exit(1)
        if "--format" in args: print(labels.get(target.name, ""))
        sys.exit(0)
    if args[1] == "create":
        if not target.exists():
            target.mkdir()
            if "--label" in args:
                label = args[args.index("--label") + 1]
                labels[target.name] = label.split("=", 1)[1]
                labels_file.write_text(json.dumps(labels))
        sys.exit(0)
    if args[1] == "rm":
        shutil.rmtree(target, ignore_errors=True)
        labels.pop(target.name, None)
        labels_file.write_text(json.dumps(labels))
        sys.exit(0)
    raise AssertionError(args)
assert args[0] == "run", args
mounts = {}
i = 1
while i < len(args):
    if args[i] == "--rm": i += 1; continue
    if args[i] == "-v":
        source, dest, *options = args[i+1].split(":")
        source = pathlib.Path(source) if source.startswith("/") else volumes / source
        mounts[dest] = str(source)
        i += 2; continue
    image = args[i]; command = args[i+1:]; break
if image == "ubuntu:22.04" and command[:1] == ["chown"]: sys.exit(0)
assert image == "patch_image" and command[:2] == ["bash", "-c"], args
container = pathlib.Path(tempfile.mkdtemp(prefix="container-", dir=state))
script = command[2]
for dest, source in mounts.items(): script = script.replace(dest, source)
script = script.replace("/rundir", str(container / "rundir"))
env = os.environ.copy()
env["GIT_CONFIG_GLOBAL"] = str(container / "gitconfig")
sys.exit(subprocess.run(["bash", "-c", script], env=env).returncode)
"""


class HeavyWorkspaceDocumentationTests(unittest.TestCase):
    def setUp(self):
        if not shutil.which("git") or not shutil.which("bash"):
            self.skipTest("git and bash are required")
        temp = tempfile.TemporaryDirectory(prefix="cvdp-heavy-docs-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.workspace = self.root / "workspace's copy"
        self.workspace.mkdir()

    def write(self, name, content):
        target = self.source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    def copy(self, root="external"):
        return subprocess.run(
            ["bash", "-ec", workspace_copy_command(root, str(self.workspace))],
            cwd=self.source,
            capture_output=True,
            text=True,
        )

    def test_merges_public_docs_and_preserves_external_docs(self):
        self.write("external/rtl/design.sv", "synthetic RTL")
        self.write("external/docs/tool.txt", "upstream tool docs")
        self.write("docs/task notes.txt", "public task specification")
        self.write("docs/same.txt", "identical")
        self.write("external/docs/same.txt", "identical")
        self.write("src/private-test.py", "SYNTHETIC HIDDEN SENTINEL")
        self.write("patches/reference.patch", "SYNTHETIC REFERENCE SENTINEL")
        self.write("private.txt", "SYNTHETIC WRAPPER SENTINEL")
        result = self.copy()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.workspace / "docs/task notes.txt").read_text(),
            "public task specification",
        )
        self.assertEqual(
            (self.workspace / "docs/tool.txt").read_text(), "upstream tool docs"
        )
        self.assertEqual(
            (self.workspace / "rtl/design.sv").read_text(), "synthetic RTL"
        )
        self.assertEqual(
            sorted(p.name for p in self.workspace.iterdir()), ["docs", "rtl"]
        )

    def test_missing_root_docs_preserves_existing_workspace_layout(self):
        self.write("external/docs/tool.txt", "existing docs")
        result = self.copy()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.workspace / "docs/tool.txt").read_text(), "existing docs"
        )

    def test_conflicting_docs_fail_without_overwriting_external_content(self):
        self.write("external/docs/spec.md", "external version")
        self.write("docs/spec.md", "different wrapper version")
        result = self.copy()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("conflicts with the external tree", result.stderr)
        self.assertEqual(
            (self.workspace / "docs/spec.md").read_text(), "external version"
        )

    def test_symlink_source_docs_are_rejected(self):
        self.write("external/rtl/design.sv", "synthetic RTL")
        self.write("private/spec.md", "SYNTHETIC PRIVATE SENTINEL")
        (self.source / "docs").symlink_to("private", target_is_directory=True)
        result = self.copy()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be a real directory", result.stderr)
        self.assertFalse((self.workspace / "docs").exists())

    def test_nested_doc_symlinks_cannot_expose_wrapper_files(self):
        self.write("external/rtl/design.sv", "synthetic RTL")
        self.write("docs/spec.md", "public")
        self.write("private.txt", "SYNTHETIC PRIVATE SENTINEL")
        (self.source / "docs/leak.txt").symlink_to("../private.txt")
        result = self.copy()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot contain symlinks", result.stderr)
        self.assertFalse((self.workspace / "docs").exists())

    def test_destination_doc_symlink_cannot_redirect_copy(self):
        self.write("external/rtl/design.sv", "synthetic RTL")
        self.write("docs/subdir/spec.md", "public")
        (self.source / "external/docs").mkdir()
        (self.source / "external/docs/subdir").symlink_to(
            "../rtl", target_is_directory=True
        )
        result = self.copy()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is a symlink", result.stderr)
        self.assertFalse((self.workspace / "rtl/spec.md").exists())

    def test_external_root_symlink_is_rejected(self):
        self.write("private.txt", "SYNTHETIC PRIVATE SENTINEL")
        (self.source / "external").symlink_to(".", target_is_directory=True)
        result = self.copy()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list(self.workspace.iterdir()), [])

    def test_unwrapped_repo_still_uses_its_existing_root(self):
        self.write("rtl/design.sv", "synthetic RTL")
        self.write("docs/spec.md", "already at repo root")
        result = self.copy(root=None)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.workspace / "docs/spec.md").read_text(), "already at repo root"
        )

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.source), *args], stderr=subprocess.PIPE, text=True
        ).strip()

    def test_failed_git_preparation_never_falls_back_to_json_context(self):
        datapoint = "cvdp_agentic_heavy_synthetic_0001"
        commit = "0123456789abcdef"
        synthetic_patch = {"rtl/design.sv": "synthetic test patch"}
        for golden in (False, True):
            for repo_name in ("cvdp_synthetic", "cvdp_synthetic.bundle"):
                with self.subTest(golden=golden, repo=repo_name):
                    processor = AgenticProcessor.__new__(AgenticProcessor)
                    processor.prefix = str(self.root / "work")
                    processor.golden = golden
                    processor.disable_patch = False
                    source = str(self.root / repo_name)
                    processor.context = {
                        datapoint: {
                            "context": {"repo": source, "commit": commit},
                            "patch": synthetic_patch,
                        }
                    }
                    processor.extract_datapoint = Mock(
                        return_value=({}, "synthetic", 1, {})
                    )
                    processor.create_repository = Mock()
                    processor.create_context = Mock()
                    processor.files = {}
                    processor.agent_results = {}
                    manager = Mock()
                    manager.create_volume_with_checkout.return_value = False
                    with (
                        patch(
                            "src.dataset_processor.git_utils.get_git_manager",
                            return_value=manager,
                        ),
                        patch("src.dataset_processor.config.get", return_value=None),
                    ):
                        with self.assertRaises(PreparationError) as raised:
                            processor.create_repo(datapoint)
                    message = str(raised.exception)
                    self.assertIn("Failed to prepare requested git workspace", message)
                    self.assertIn(datapoint, message)
                    self.assertIn(source, message)
                    self.assertIn(commit, message)
                    self.assertIn("external/docs path conflicts", message)
                    manager.create_volume_with_checkout.assert_called_once()
                    volume_name = manager.create_volume_with_checkout.call_args.kwargs[
                        "volume_name"
                    ]
                    self.assertRegex(
                        volume_name, rf"^{datapoint}_workspace_[0-9a-f]{{32}}$"
                    )
                    manager.create_volume_with_checkout.assert_called_once_with(
                        repo_url=source,
                        commit_hash=commit,
                        volume_name=volume_name,
                        patches=synthetic_patch if golden else {},
                        root_dir="external",
                    )
                    processor.create_repository.assert_not_called()
                    processor.create_context.assert_not_called()
                    self.assertEqual(processor.files, {})

    def test_datapoint_without_git_context_keeps_json_preparation(self):
        datapoint = "cvdp_agentic_synthetic_0001"
        processor = AgenticProcessor.__new__(AgenticProcessor)
        processor.context = {datapoint: {"context": {}}}
        processor.extract_datapoint = Mock(return_value=({}, "synthetic", 1, {}))
        processor.golden = False
        processor.files = {}
        processor.agent_results = {}
        processor.create_context = Mock(return_value={"design.sv": "synthetic RTL"})
        processor.create_repository = Mock(return_value=(True, "synthetic repo"))
        with (
            patch("src.dataset_processor.git_utils.get_git_manager") as manager,
            patch("src.dataset_processor.config.get", return_value=None),
        ):
            self.assertEqual(processor.create_repo(datapoint), (True, "synthetic repo"))
        manager.assert_not_called()
        processor.create_context.assert_called_once_with(datapoint, None)
        processor.create_repository.assert_called_once_with(
            datapoint, {}, "synthetic", 1, {}
        )
        self.assertEqual(processor.files[datapoint], {"design.sv": "synthetic RTL"})

    def test_directory_and_bundle_use_requested_commit_in_normal_and_replay_paths(self):
        self.git("init")
        self.git("config", "user.name", "Synthetic Test")
        self.git("config", "user.email", "synthetic@example.invalid")
        self.write("external/rtl/design.sv", "old synthetic RTL")
        self.write("docs/task notes.txt", "old public specification")
        self.write("src/private-test.py", "SYNTHETIC HIDDEN SENTINEL")
        self.write("patches/reference.patch", "SYNTHETIC REFERENCE SENTINEL")
        self.git("add", ".")
        self.git("commit", "-m", "synthetic initial context")
        initial = self.git("rev-parse", "HEAD")
        self.write("docs/task notes.txt", "later public specification")
        self.write("external/rtl/design.sv", "later synthetic RTL")
        self.git("commit", "-am", "synthetic later context")
        bundle = self.root / "synthetic.bundle"
        self.git("bundle", "create", str(bundle), "--all")
        stub_dir = self.root / "bin"
        stub_dir.mkdir()
        stub = stub_dir / "docker"
        stub.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE_DOCKER))
        stub.chmod(0o755)
        docker_state = self.root / "docker"
        docker_state.mkdir()
        with patch.dict(
            os.environ,
            {
                "PATH": str(stub_dir) + os.pathsep + os.environ["PATH"],
                "CVDP_TEST_DOCKER_ROOT": str(docker_state),
            },
        ):
            for ordinal, source in enumerate((self.source, bundle)):
                with self.subTest(source=source.name):
                    work = self.root / f"work-{ordinal}"
                    manager = GitRepositoryManager(str(work / "git_cache"))
                    volume = f"synthetic-{ordinal}"
                    self.assertTrue(
                        manager.create_volume_with_checkout(
                            str(source), initial, volume, root_dir="external"
                        )
                    )
                    files = docker_state / "volumes" / volume
                    expected = {
                        "rtl/design.sv": "old synthetic RTL",
                        "docs/task notes.txt": "old public specification",
                    }

                    def contents():
                        return {
                            str(p.relative_to(files)): p.read_text()
                            for p in files.rglob("*")
                            if p.is_file()
                        }

                    self.assertEqual(contents(), expected)
                    self.assertFalse((files / ".git").exists())
                    scripts = work / "cvdp_synthetic" / "harness" / "1"
                    scripts.mkdir(parents=True)
                    repo = Repository.__new__(Repository)
                    repo.volume_name = volume
                    repo.volume_owner = manager.volume_owners[volume]
                    repo.id = 1
                    repo.create_workspace_volume_script(
                        str(scripts), str(source), initial, root_dir="external"
                    )
                    script = scripts / "create_workspace_volume.sh"
                    subprocess.run(["bash", "-n", str(script)], check=True)
                    completed = subprocess.run(
                        ["bash", str(script)], capture_output=True, text=True
                    )
                    self.assertEqual(
                        completed.returncode, 0, completed.stdout + completed.stderr
                    )
                    self.assertEqual(contents(), expected)

                    # A saved replay script must not write to or destroy a
                    # replacement volume created by another run/user.
                    labels_path = docker_state / "volume-labels.json"
                    labels = json.loads(labels_path.read_text())
                    labels[volume] = "different-owner"
                    labels_path.write_text(json.dumps(labels))
                    (files / "user-sentinel.txt").write_text(
                        "preserve foreign contents"
                    )
                    before = contents()
                    for filename in (
                        "create_workspace_volume.sh",
                        "destroy_workspace_volume.sh",
                    ):
                        rejected = subprocess.run(
                            ["bash", str(scripts / filename)],
                            capture_output=True,
                            text=True,
                        )
                        self.assertNotEqual(rejected.returncode, 0)
                        self.assertIn("foreign workspace volume", rejected.stderr)
                        self.assertEqual(contents(), before)
                        self.assertEqual(
                            json.loads(labels_path.read_text())[volume],
                            "different-owner",
                        )

                    # A replay that fails after creating its own volume must
                    # remove that partial workspace without touching others.
                    labels[volume] = repo.volume_owner
                    labels_path.write_text(json.dumps(labels))
                    foreign = docker_state / "volumes" / f"unrelated-{ordinal}"
                    foreign.mkdir()
                    (foreign / "sentinel.txt").write_text("unrelated user files")
                    mirror = Path(manager.get_or_create_mirror(str(source)))
                    mirror.rename(mirror.with_name(mirror.name + "-unavailable"))
                    failed = subprocess.run(
                        ["bash", str(script)], capture_output=True, text=True
                    )
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertIn("Expected git cache mirror not found", failed.stdout)
                    self.assertFalse(files.exists())
                    self.assertEqual(
                        (foreign / "sentinel.txt").read_text(), "unrelated user files"
                    )


if __name__ == "__main__":
    unittest.main()
