# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workspace failures must be explicit and must not produce functional scores."""

from contextlib import redirect_stdout
import io
import json
import copy
import runpy
from pathlib import Path
import tempfile
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.dataset_processor import AgenticProcessor, CopilotProcessor
from src.data_transformer import DataTransformer
from src.preparation import (
    PreparationError,
    normalize_harness_files,
    validate_datapoint_files,
    validate_golden_references,
)
from src.repository import Repository, AgenticRepository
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

    def test_generated_bytecode_is_omitted_without_changing_dataset(self):
        cache = "src/__pycache__/test_synthetic.cpython-39-pytest-8.3.2.pyc"
        files = {cache: None, "src/test_synthetic.py": "# synthetic source\n"}
        for wrapped in (False, True):
            harness = {"files": files} if wrapped else files
            self.row["harness"] = harness
            original = copy.deepcopy(self.row)
            validate_datapoint_files(self.row)
            for cls in (Repository, AgenticRepository):
                with self.subTest(wrapped=wrapped, repository=cls.__name__):
                    repo = cls(
                        str(self.root / f"{cls.__name__}-{wrapped}"),
                        1,
                        {},
                        harness,
                        {},
                        manage_network=False,
                    )
                    self.assertFalse((Path(repo.issue_path) / cache).exists())
                    self.assertEqual(
                        (Path(repo.issue_path) / "src/test_synthetic.py").read_text(),
                        files["src/test_synthetic.py"],
                    )
            self.assertEqual(self.row, original)

    def test_missing_bytecode_requires_safe_path_and_available_source(self):
        for cache, source, text in (
            ("src/__pycache__/test.cpython-39.pyc", "src/test.py", None),
            ("src/__pycache__/test.cpython-39.pyc", "src/test.py", ""),
            ("src/__pycache__/test.cpython-39.pyc", "src/other.py", "# source"),
            ("src/__pycache__/test.pyc", "src/test.py", "# source"),
            ("src/test.cpython-39.pyc", "src/test.py", "# source"),
            ("../__pycache__/test.cpython-39.pyc", "../test.py", "# source"),
            ("/src/__pycache__/test.cpython-39.pyc", "/src/test.py", "# source"),
        ):
            with self.subTest(cache=cache, source=source, text=text):
                with self.assertRaises(PreparationError):
                    normalize_harness_files({cache: None, source: text}, "harness")

    def test_cache_omission_does_not_mask_required_source_failure(self):
        self.row["harness"] = {
            "src/__pycache__/test.cpython-312.pyc": None,
            "src/test.py": "# source",
            "rtl/required.sv": None,
        }
        with self.assertRaisesRegex(PreparationError, "required.sv"):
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

    def test_all_empty_copilot_references_are_withheld_but_no_patch_works(self):
        for files in ({}, {"rtl/dut.sv": ""}, {"rtl/dut.sv": " \n\t"}):
            with self.subTest(files=files):
                self.row["output"]["context"] = files
                processor = self.processor(golden=True)
                with self.assertRaisesRegex(
                    PreparationError, "reference contents unavailable"
                ):
                    processor.prepare(self.identifier)
                processor.disable_patch = True
                _, _, repo = processor.prepare(self.identifier)
                self.assertEqual(
                    (Path(repo.issue_path) / "rtl/dut.sv").read_text(), "ORIGINAL"
                )

    def test_mixed_golden_replacements_preserve_intentionally_empty_file(self):
        self.row["output"]["context"] = {"rtl/dut.sv": "SYNTHETIC", "docs/empty.md": ""}
        processor = self.processor(golden=True)
        _, _, repo = processor.prepare(self.identifier)
        self.assertEqual((Path(repo.issue_path) / "docs/empty.md").read_text(), "")
        self.assertEqual(
            (Path(repo.issue_path) / "rtl/dut.sv").read_text(), "SYNTHETIC"
        )

    def test_response_only_comprehension_still_prepares(self):
        self.row["categories"] = ["cid006", "easy"]
        self.row["output"] = {"context": {}, "response": "Synthetic explanation."}
        processor = self.processor(golden=True)
        self.assertEqual(
            processor.create_context(self.identifier)["subjective.txt"],
            "Synthetic explanation.",
        )

        row = {
            "id": "cvdp_agentic_synthetic_0001",
            "categories": ["cid006", "easy"],
            "prompt": "Explain.",
            "context": {"rtl/dut.sv": "STARTER"},
            "patch": {},
            "harness": {},
            "response": "Synthetic explanation.",
        }
        dataset = self.root / "comprehension.jsonl"
        dataset.write_text(json.dumps(row) + "\n")
        agentic = AgenticProcessor(
            str(dataset), golden=True, prefix=str(self.root / "comp")
        )
        agentic.process_json()
        self.assertEqual(agentic.create_context(row["id"])["rtl/dut.sv"], "STARTER")

    def test_golden_batch_missing_references_fail_before_workers(self):
        processor = self.processor(golden=True)
        self.row["output"]["context"] = {"rtl/dut.sv": ""}
        processor.context[self.identifier] = copy.deepcopy(self.row)
        with patch(
            "src.parallel_executor.ParallelExecutor.execute_parallel_simple"
        ) as workers:
            with self.assertRaisesRegex(
                PreparationError, "reference contents unavailable"
            ):
                processor.all_prepare()
            workers.assert_not_called()

    def test_agentic_all_empty_refs_rejected_but_candidate_and_no_patch_work(self):
        processor = AgenticProcessor.__new__(AgenticProcessor)
        for refs in ({}, {"rtl/dut.sv": ""}, {"rtl/dut.sv": " \n"}):
            with self.subTest(refs=refs):
                processor.golden, processor.disable_patch = True, False
                with self.assertRaisesRegex(
                    PreparationError, "reference contents unavailable"
                ):
                    processor.result_context(1, {"rtl/dut.sv": "STARTER"}, refs)
                for golden, disabled in ((True, True), (False, False)):
                    processor.golden, processor.disable_patch = golden, disabled
                    self.assertEqual(
                        processor.result_context(1, {"rtl/dut.sv": "STARTER"}, refs),
                        {"rtl/dut.sv": "STARTER"},
                    )

    def test_forced_golden_conversion_cannot_turn_withheld_refs_into_content(self):
        for force, agentic in (("--force-agentic", False), ("--force-copilot", True)):
            row = copy.deepcopy(self.row)
            row["output"]["context"] = {"rtl/dut.sv": ""}
            if agentic:
                row["id"] = "cvdp_agentic_synthetic_0001"
                row["context"] = row.pop("input")["context"]
                row["patch"] = row.pop("output")["context"]
                row["prompt"] = "Synthetic task."
            dataset = self.root / f"forced-{agentic}.jsonl"
            dataset.write_text(json.dumps(row) + "\n")
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "run_benchmark.py",
                        "-f",
                        str(dataset),
                        "-p",
                        str(self.root / "forced"),
                        force,
                    ],
                ),
                patch("src.wrapper.AgenticWrapper") as convert,
                patch("src.network_util.create_docker_network") as network,
            ):
                with self.assertRaisesRegex(
                    PreparationError, "reference contents unavailable"
                ):
                    runpy.run_path(
                        str(Path(__file__).resolve().parents[1] / "run_benchmark.py"),
                        run_name="__main__",
                    )
                convert.assert_not_called()
                network.assert_not_called()
            self.assertEqual(list(self.root.glob(f"forced-{agentic}*")), [dataset])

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
                PreparationError, "reference contents unavailable.*must contain text"
            ):
                processor.prepare(identifier)
            manager.assert_not_called()

        for refs in ({}, {"rtl/dut.sv": ""}, {"rtl/dut.sv": " \n"}):
            processor.context[identifier]["patch"] = refs
            with patch("src.dataset_processor.git_utils.get_git_manager") as manager:
                with self.assertRaisesRegex(
                    PreparationError, "reference contents unavailable"
                ):
                    processor.prepare(identifier)
                manager.assert_not_called()

        del processor.context[identifier]["patch"]
        with patch("src.dataset_processor.git_utils.get_git_manager") as manager:
            with self.assertRaisesRegex(
                PreparationError, "reference contents unavailable"
            ):
                processor.prepare(identifier)
            manager.assert_not_called()

    def test_forced_conversion_checks_only_selected_golden_inputs(self):
        class ConversionReached(Exception):
            pass

        for force, agentic in (("--force-agentic", False), ("--force-copilot", True)):
            rows = []
            for n, reference in ((1, ""), (2, "SYNTHETIC REFERENCE")):
                row = copy.deepcopy(self.row)
                row["id"] = (
                    f"cvdp_{'agentic' if agentic else 'copilot'}_synthetic_{n:04}"
                )
                row["output"]["context"] = {"rtl/dut.sv": reference}
                if agentic:
                    row["context"] = row.pop("input")["context"]
                    row["patch"] = row.pop("output")["context"]
                    row["prompt"] = "Synthetic task."
                rows.append(row)
            dataset = self.root / f"selected-{agentic}.jsonl"
            dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
            for flags in (["-i", rows[1]["id"]], ["--no-patch"], ["--llm"]):
                with (
                    self.subTest(force=force, flags=flags),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "run_benchmark.py",
                            "-f",
                            str(dataset),
                            "-p",
                            str(self.root / "selected"),
                            force,
                            *flags,
                        ],
                    ),
                    patch("src.wrapper.AgenticWrapper", side_effect=ConversionReached),
                ):
                    with self.assertRaises(ConversionReached):
                        runpy.run_path(
                            str(
                                Path(__file__).resolve().parents[1] / "run_benchmark.py"
                            ),
                            run_name="__main__",
                        )
            for cached in (False, True):
                prefix = self.root / f"report-{agentic}-{cached}"
                if cached:
                    prefix.mkdir()
                    (prefix / "raw_result.json").write_text("{}")
                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "run_benchmark.py",
                            "-f",
                            str(dataset),
                            "-p",
                            str(prefix),
                            force,
                            "--regenerate-report",
                        ],
                    ),
                    patch("src.wrapper.AgenticWrapper", side_effect=ConversionReached),
                ):
                    expected = ConversionReached if cached else PreparationError
                    with self.assertRaises(expected):
                        runpy.run_path(
                            str(
                                Path(__file__).resolve().parents[1] / "run_benchmark.py"
                            ),
                            run_name="__main__",
                        )

    def test_converted_sidecars_preserve_withheld_references_across_round_trips(self):
        transformer = DataTransformer()
        for reference in ("", " \n", None):
            with self.subTest(reference=reference):
                row = copy.deepcopy(self.row)
                row["output"]["context"] = {"rtl/dut.sv": reference}
                dataset = self.root / "sidecar.jsonl"
                original = json.dumps(row) + "\n"
                dataset.write_text(original)
                agentic_path = transformer.transform_dataset_to_agentic(str(dataset))
                agentic = json.loads(Path(agentic_path).read_text())
                self.assertEqual(agentic["patch"], row["output"]["context"])
                with self.assertRaises(PreparationError):
                    validate_golden_references(agentic)
                copilot_path = transformer.transform_dataset_to_copilot(agentic_path)
                copilot = json.loads(Path(copilot_path).read_text())
                self.assertEqual(copilot["output"]["context"], row["output"]["context"])
                with self.assertRaises(PreparationError):
                    validate_golden_references(copilot)
                self.assertEqual(dataset.read_text(), original)

    def test_mixed_reference_conversion_preserves_empty_and_null_values(self):
        transformer = DataTransformer()
        row = copy.deepcopy(self.row)
        row["input"]["context"] = {"rtl/dut.sv": "OLD\n", "docs/empty.md": ""}
        row["output"]["context"] = {"rtl/dut.sv": "NEW\n", "docs/empty.md": ""}
        agentic = transformer.transform_datapoint_to_agentic(row)
        validate_golden_references(agentic)
        copilot = transformer.transform_datapoint_to_copilot(agentic)
        validate_golden_references(copilot)
        self.assertEqual(copilot["output"]["context"]["docs/empty.md"], "")
        self.assertEqual(copilot["output"]["context"]["rtl/dut.sv"], "NEW\n")
        # A genuine empty replacement in a mixed map still produces a deletion
        # patch; it must not be mistaken for a withheld empty placeholder.
        row["input"]["context"]["docs/empty.md"] = "OLD\n"
        deletion = transformer.transform_datapoint_to_agentic(row)
        self.assertIn("-OLD", deletion["patch"]["docs/empty.md"])
        validate_golden_references(deletion)
        row["output"]["context"]["docs/empty.md"] = None
        agentic = transformer.transform_datapoint_to_agentic(row)
        copilot = transformer.transform_datapoint_to_copilot(agentic)
        self.assertIsNone(copilot["output"]["context"]["docs/empty.md"])
        with self.assertRaises(PreparationError):
            validate_golden_references(copilot)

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
