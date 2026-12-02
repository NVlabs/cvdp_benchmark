# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workspace failures must be explicit and must not produce functional scores."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.dataset_processor import AgenticProcessor, CopilotProcessor
from src.preparation import PreparationError, validate_datapoint_files
from src.repository import Repository
from src.git_utils import GitRepositoryManager


class PreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.identifier = "cvdp_copilot_synthetic_0001"
        self.row = {
            "id": self.identifier,
            "categories": ["cid003", "easy"],
            "input": {
                "prompt": "Synthetic task.",
                "context": {"rtl/dut.sv": "ORIGINAL"},
            },
            "output": {"context": {"rtl/dut.sv": None}},
            "harness": {},
        }

    def processor(self, row=None, *, golden=False):
        dataset = self.root / "dataset.jsonl"
        dataset.write_text(json.dumps(row or self.row) + "\n")
        processor = CopilotProcessor(
            str(dataset), golden=golden, prefix=str(self.root / "run")
        )
        processor.process_json()
        return processor

    def repository(self):
        repo = Repository.__new__(Repository)
        repo.name = str(self.root / "workspace")
        repo.id = 1
        repo.requires_eda_license = False
        repo.network_name = None
        return repo

    def test_required_null_or_nontext_context_is_rejected_before_model(self):
        for invalid in (None, 42, [], {}):
            with self.subTest(value=invalid):
                self.row["input"]["context"]["docs/spec.md"] = invalid
                processor = self.processor()
                with patch.object(processor, "create_context") as generate:
                    with self.assertRaisesRegex(PreparationError, "docs/spec.md"):
                        processor.prepare(self.identifier)
                    generate.assert_not_called()
                self.assertFalse((self.root / "run").exists())

    def test_harness_null_cannot_hide_behind_an_output_placeholder(self):
        self.row["harness"] = {"rtl/dut.sv": None}
        with self.assertRaisesRegex(PreparationError, "harness"):
            validate_datapoint_files(self.row)

    def test_declared_null_output_is_absent_and_empty_text_is_a_file(self):
        repo = self.repository()
        repo.restore_files(
            {"rtl/new.sv": None, "docs/empty.md": ""}, nullable={"rtl/new.sv"}
        )
        self.assertFalse((Path(repo.name) / "harness/1/rtl/new.sv").exists())
        self.assertEqual((Path(repo.name) / "harness/1/docs/empty.md").read_text(), "")

    def test_whole_map_is_validated_before_writes(self):
        repo = self.repository()
        with self.assertRaisesRegex(PreparationError, "missing.md"):
            repo.restore_files({"docs/first.md": "valid", "docs/missing.md": None})
        self.assertFalse(Path(repo.name).exists())

    def test_absent_output_never_reuses_old_file(self):
        repo = self.repository()
        target = Path(repo.name) / "harness/1/rtl/dut.sv"
        target.parent.mkdir(parents=True)
        target.write_text("OLD")
        with self.assertRaisesRegex(PreparationError, "stale workspace"):
            repo.restore_files({"rtl/dut.sv": None}, nullable={"rtl/dut.sv"})
        self.assertEqual(target.read_text(), "OLD")

    def test_write_failure_preserves_existing_file_and_propagates(self):
        repo = self.repository()
        target = Path(repo.name) / "harness/1/rtl/dut.sv"
        target.parent.mkdir(parents=True)
        target.write_text("OLD")
        with patch(
            "src.repository.os.replace",
            side_effect=PermissionError("synthetic denied write"),
        ):
            with self.assertRaisesRegex(PreparationError, "cannot write"):
                repo.write_file("harness/1/rtl/dut.sv", "NEW")
        self.assertEqual(target.read_text(), "OLD")
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_invalid_contents_do_not_truncate_existing_file(self):
        repo = self.repository()
        target = Path(repo.name) / "harness/1/rtl/dut.sv"
        target.parent.mkdir(parents=True)
        target.write_text("OLD")
        with self.assertRaises(PreparationError):
            repo.write_file("harness/1/rtl/dut.sv", None)
        self.assertEqual(target.read_text(), "OLD")

    def test_new_file_respects_umask_and_overwrite_preserves_executable_mode(self):
        # Isolate umask changes from worker threads in the test process.
        script = """
import os, sys
from pathlib import Path
from src.repository import Repository
os.umask(int(sys.argv[2], 8))
repo = Repository.__new__(Repository)
repo.name, repo.id = sys.argv[1], 1
repo.write_file('harness/1/check.sh', 'first')
path = Path(repo.name) / 'harness/1/check.sh'
assert path.stat().st_mode & 0o777 == int(sys.argv[3], 8)
path.chmod(0o751)
repo.write_file('harness/1/check.sh', 'second')
assert path.stat().st_mode & 0o777 == 0o751
"""
        for mask, expected in (("022", "644"), ("077", "600")):
            result = subprocess.run(
                [sys.executable, "-c", script, str(self.root / mask), mask, expected],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_symlink_cannot_write_outside_workspace(self):
        repo = self.repository()
        Path(repo.name).mkdir()
        (Path(repo.name) / "escape").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(PreparationError, "escapes workspace"):
            repo.write_file("escape/not-created", "synthetic")
        self.assertFalse((self.root / "not-created").exists())

    def test_directory_creation_failure_is_not_swallowed(self):
        repo = self.repository()
        with patch(
            "src.repository.os.makedirs",
            side_effect=PermissionError("synthetic denied mkdir"),
        ):
            with self.assertRaisesRegex(PreparationError, "cannot create directory"):
                repo.try_create_dir(str(self.root / "denied"))

    def test_worker_write_error_aborts_before_replay_file_or_grading(self):
        processor = self.processor()
        with (
            patch.object(
                processor, "create_context", return_value={"rtl/dut.sv": "CANDIDATE"}
            ),
            patch.object(
                Repository,
                "write_file",
                side_effect=PreparationError("synthetic failed write"),
            ),
        ):
            with self.assertRaisesRegex(PreparationError, "synthetic failed write"):
                processor.all_prepare()
        self.assertFalse((self.root / "run/prompt_response.jsonl").exists())
        with patch.object(processor, "th_run") as grade:
            with self.assertRaises(PreparationError):
                processor.all_run()
            grade.assert_not_called()

    def test_missing_worker_completion_aborts(self):
        processor = self.processor()
        with patch.object(processor, "th_prepare"):
            with self.assertRaisesRegex(PreparationError, "did not finish"):
                processor.all_prepare()

    def test_prompt_directory_failure_is_preparation_not_generation(self):
        processor = self.processor()
        model = SimpleNamespace(
            prompt=lambda *args, **kwargs: self.fail("No generation")
        )
        with patch(
            "src.dataset_processor.os.makedirs",
            side_effect=PermissionError("synthetic prompt directory"),
        ):
            processor.th_prepare(self.identifier, model)
        self.assertTrue(processor.runs[self.identifier]["preparation_error"])
        with self.assertRaises(PreparationError):
            processor.all_run()

    def test_cold_patch_image_is_built_once_across_workers_and_failure_propagates(self):
        managers = [
            GitRepositoryManager.__new__(GitRepositoryManager) for _ in range(2)
        ]
        for manager in managers:
            manager.cache_dir = str(self.root)
        builds = []

        def docker(command, **kwargs):
            if command[1] == "images":
                return SimpleNamespace(stdout="synthetic-image" if builds else "")
            if command[1] == "build":
                builds.append(command)
                return SimpleNamespace(stdout="")
            self.fail("Unexpected subprocess")

        with (
            patch("src.git_utils.subprocess.run", side_effect=docker),
            ThreadPoolExecutor(2) as pool,
        ):
            list(pool.map(lambda manager: manager._ensure_patch_image(), managers))
        self.assertEqual(len(builds), 1)
        with patch(
            "src.git_utils.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, ["synthetic"]),
        ):
            with self.assertRaisesRegex(RuntimeError, "Unable to prepare patch_image"):
                managers[0]._ensure_patch_image()

    def test_withheld_reference_is_not_applied(self):
        processor = self.processor(golden=True)
        with self.assertRaisesRegex(PreparationError, "reference contents unavailable"):
            processor.prepare(self.identifier)
        processor.disable_patch = True
        _, _, repo = processor.prepare(self.identifier)
        self.assertEqual((Path(repo.issue_path) / "rtl/dut.sv").read_text(), "ORIGINAL")

    def test_heavy_withheld_reference_stops_before_checkout(self):
        identifier = "cvdp_agentic_heavy_synthetic_0001"
        row = {
            "id": identifier,
            "categories": ["cid003", "easy"],
            "prompt": "Synthetic task.",
            "context": {"repo": "synthetic.bundle", "commit": "0" * 40},
            "patch": {"rtl/dut.sv": None},
            "harness": {},
        }
        dataset = self.root / "heavy.jsonl"
        dataset.write_text(json.dumps(row) + "\n")
        processor = AgenticProcessor(
            str(dataset), golden=True, prefix=str(self.root / "run")
        )
        processor.process_json()
        with patch("src.dataset_processor.git_utils.get_git_manager") as manager:
            with self.assertRaisesRegex(
                PreparationError, "reference patches.*must contain text"
            ):
                processor.prepare(identifier)
            manager.assert_not_called()

    def test_agentic_patch_can_create_declared_absent_file(self):
        processor = AgenticProcessor.__new__(AgenticProcessor)
        processor.golden = True
        processor.disable_patch = False
        result = processor.result_context(
            1, {"rtl/new.sv": None}, {"rtl/new.sv": "@@ -0,0 +1 @@\n+SYNTHETIC\n"}
        )
        self.assertEqual(result["rtl/new.sv"].strip(), "SYNTHETIC")
        with self.assertRaisesRegex(PreparationError, "Reference patch unavailable"):
            processor.result_context(1, {"rtl/new.sv": None}, {"rtl/new.sv": None})


if __name__ == "__main__":
    unittest.main()
