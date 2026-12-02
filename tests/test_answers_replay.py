# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Legacy replay regressions with real file restoration and synthetic grading."""

import argparse
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_samples
from run_benchmark import AgenticBenchmark, CopilotBenchmark, detect_dataset_format
from src.answers import load_answers, preflight_answers
from src.commercial_eda import validate_commercial_eda_setup
from src.preparation import read_dataset
from src.argparse_common import add_common_arguments
from src.dataset_processor import CopilotProcessor
from src.repository import Repository
from src.wrapper import AgenticWrapper, CopilotWrapper


ROOT = Path(__file__).resolve().parents[1]


class AnswersReplayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(
            patch(
                "src.llm_lib.model_factory.ModelFactory.create_model",
                side_effect=AssertionError(
                    "No generation or judge for objective replay"
                ),
            )
        )

    def fixture(self, agentic=False, *, records=2):
        kind = "agentic" if agentic else "copilot"
        rows = []
        answers = []
        for number in (1, 2):
            identifier = f"cvdp_{kind}_synthetic_{number:04}"
            inputs = {"rtl/dut.sv": "ORIGINAL", "docs/spec.md": "KEEP"}
            row = {
                "id": identifier,
                "categories": ["cid003", "easy"],
                "harness": {"src/check.py": "# synthetic grader"},
                "prompt": "Write a synthetic result.",
            }
            if agentic:
                row.update(context=inputs, patch={"rtl/dut.sv": None})
            else:
                row.update(
                    input={"context": inputs, "prompt": row["prompt"]},
                    output={"context": {"rtl/dut.sv": None}},
                )
            rows.append(row)
            answers.append(
                {
                    identifier: {
                        "input": dict(inputs),
                        "output": {"rtl/dut.sv": f"CANDIDATE {number}"},
                        "obj": True,
                    }
                }
            )
        dataset = self.root / f"{kind}.jsonl"
        dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
        saved = self.root / f"{kind}-answers.jsonl"
        if saved.exists():
            saved.chmod(0o600)
        saved.write_text("".join(json.dumps(row) + "\n" for row in answers[:records]))
        saved.chmod(0o444)
        return dataset, saved, rows, answers

    @staticmethod
    def grade(repo, *args):
        directory = Path(repo.issue_path)
        candidate = (directory / "rtl/dut.sv").read_text()
        if (directory / "docs/spec.md").read_text() != "KEEP":
            raise AssertionError("Replay lost unmodified input")
        passed = candidate == f"CANDIDATE {repo.id}"
        return ([{"result": 0 if passed else 1, "execution": 0.0, "log": None}], 0)

    def test_batch_and_wrapper_replay_only_supplied_tasks(self):
        for cls in (CopilotBenchmark, CopilotWrapper, AgenticBenchmark, AgenticWrapper):
            with self.subTest(cls=cls.__name__):
                dataset, saved, rows, _ = self.fixture(
                    "Agentic" in cls.__name__, records=1
                )
                before = (dataset.read_bytes(), saved.read_bytes())
                benchmark = cls(str(dataset), prefix=str(self.root / cls.__name__))
                with patch.object(Repository, "obj", self.grade):
                    result = benchmark.benchmark(runs_file=str(saved))
                self.assertEqual(set(result), {rows[0]["id"]})
                self.assertEqual(result[rows[0]["id"]]["tests"][0]["result"], 0)
                self.assertFalse(result[rows[0]["id"]]["metadata"]["golden_mode"])
                self.assertEqual(before, (dataset.read_bytes(), saved.read_bytes()))

    def test_selected_replay_persists_only_selected_result(self):
        for cls in (CopilotBenchmark, AgenticBenchmark):
            dataset, saved, rows, _ = self.fixture(cls is AgenticBenchmark)
            prefix = self.root / cls.__name__
            benchmark = cls(str(dataset), prefix=str(prefix))
            with patch.object(Repository, "obj", self.grade):
                result = benchmark.execute_single(rows[1]["id"], runs_file=str(saved))
            self.assertEqual(result["tests"][0]["result"], 0)
            raw = json.loads((prefix / "raw_result.json").read_text())
            self.assertEqual(set(raw), {rows[1]["id"]})
            self.assertFalse((prefix / "cvdp_copilot_synthetic/harness/1").exists())

    def test_invalid_records_rejected_before_any_workspace(self):
        dataset, _, rows, entries = self.fixture()
        mapping = {row["id"]: row for row in rows}
        identifier = rows[0]["id"]
        variants = [
            [],
            {},
            {"unknown": entries[0][identifier]},
            {identifier: {"input": {}, "output": {"rtl/dut.sv": None}}},
            {identifier: {"input": {}, "output": {"../escape": "bad"}}},
            {identifier: {"input": {}, "output": []}},
            {identifier: {"input": {}}},
        ]
        path = self.root / "invalid.jsonl"
        for entry in variants:
            with self.subTest(entry=entry):
                path.write_text(json.dumps(entry) + "\n")
                with self.assertRaises(ValueError):
                    load_answers(path, mapping)
        path.write_text(json.dumps(entries[0]) + "\n" + json.dumps(entries[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_answers(path, mapping)
        path.write_text(json.dumps(entries[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "no answer"):
            load_answers(path, mapping, rows[1]["id"])
        self.assertTrue(dataset.exists())

    def test_heavy_records_rejected(self):
        identifier = "cvdp_agentic_heavy_synthetic_0001"
        path = self.root / "heavy.jsonl"
        path.write_text(json.dumps({identifier: {"input": {}, "output": {}}}) + "\n")
        with self.assertRaisesRegex(ValueError, "repository snapshot"):
            load_answers(path, {identifier: {"id": identifier}})

    def test_repository_metadata_and_cli_overrides_are_rejected(self):
        dataset, saved, rows, _ = self.fixture(records=1)
        rows[0]["context"] = {"repo": "synthetic.bundle", "commit": "0" * 40}
        with self.assertRaisesRegex(ValueError, "repository snapshot"):
            load_answers(saved, {row["id"]: row for row in rows})
        parser = argparse.ArgumentParser()
        add_common_arguments(parser)
        for flag in ("--repo-url", "--commit-hash"):
            args = parser.parse_args(
                ["-f", str(dataset), "--answers", str(saved), flag, "synthetic"]
            )
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                preflight_answers(args)

    def test_dataset_index_rejects_duplicates_and_bad_ids_and_skips_blanks(self):
        dataset, saved, rows, _ = self.fixture(records=1)
        dataset.write_text("\n" + json.dumps(rows[0]) + "\n\n")
        self.assertEqual(list(read_dataset(dataset)), [rows[0]["id"]])
        benchmark = CopilotBenchmark(str(dataset), prefix=str(self.root / "index"))
        benchmark.repo.process_json()
        for identifier in (
            rows[0]["id"],
            "cvdp_copilot_synthetic_1",
            "cvdp_copilot_synthetic_bad",
            "cvdp_copilot_a/escape_0001",
        ):
            invalid = copy.deepcopy(rows[0])
            invalid["id"] = identifier
            dataset.write_text(json.dumps(rows[0]) + "\n" + json.dumps(invalid) + "\n")
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                benchmark.benchmark(str(saved))

    def test_missing_required_starter_file_is_rejected(self):
        _, saved, rows, entries = self.fixture(records=1)
        record = entries[0][rows[0]["id"]]
        del record["input"]["docs/spec.md"]
        saved.chmod(0o600)
        saved.write_text(json.dumps(entries[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "missing starter files.*docs/spec.md"):
            load_answers(saved, {row["id"]: row for row in rows})

    def test_null_answer_cannot_delete_a_text_starter(self):
        _, saved, rows, entries = self.fixture(records=1)
        record = entries[0][rows[0]["id"]]
        record["input"]["rtl/dut.sv"] = None
        record["output"] = {}
        saved.chmod(0o600)
        saved.write_text(json.dumps(entries[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "rtl/dut.sv.*must contain text"):
            load_answers(saved, {row["id"]: row for row in rows})

    def test_format_detection_accepts_leading_blank_lines(self):
        for agentic in (False, True):
            dataset, _, _, _ = self.fixture(agentic)
            dataset.write_text("\n  \n" + dataset.read_text())
            self.assertEqual(detect_dataset_format(dataset), agentic)

    def test_eda_validation_uses_replayed_tasks_only(self):
        dataset, _, rows, _ = self.fixture(records=1)
        rows[1]["categories"] = ["cid012", "easy"]
        dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with patch(
            "src.commercial_eda.check_docker_image_exists",
            side_effect=AssertionError("Unselected EDA task"),
        ):
            result = validate_commercial_eda_setup(
                str(dataset), task_ids=[rows[0]["id"]]
            )
        self.assertFalse(result["required"])

    def test_replay_cache_cannot_be_relabelled_by_later_golden_or_model_run(self):
        dataset, saved, rows, _ = self.fixture(records=1)
        prefix = self.root / "cache"
        benchmark = CopilotBenchmark(str(dataset), prefix=str(prefix))
        with patch.object(Repository, "obj", self.grade):
            benchmark.benchmark(str(saved))
        before = (prefix / "raw_result.json").read_bytes()
        for selected in (False, True):
            with self.assertRaisesRegex(ValueError, "contains answers replay"):
                if selected:
                    benchmark.execute_single(rows[0]["id"])
                else:
                    benchmark.benchmark()
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "run_benchmark.py"),
                "-f",
                str(dataset),
                "-p",
                str(prefix),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("contains answers replay", result.stderr)
        self.assertEqual((prefix / "raw_result.json").read_bytes(), before)

    def test_empty_replacement_is_real_and_input_is_not_mutated(self):
        dataset, _, rows, entries = self.fixture()
        benchmark = CopilotBenchmark(str(dataset), prefix=str(self.root / "empty"))
        benchmark.repo.process_json()
        identifier = rows[0]["id"]
        record = copy.deepcopy(entries[0][identifier])
        record["output"]["rtl/dut.sv"] = ""
        before = copy.deepcopy(record)
        _, repository = benchmark.repo.set_repo(identifier, record)
        self.assertEqual((Path(repository.issue_path) / "rtl/dut.sv").read_text(), "")
        self.assertEqual(record, before)

    def test_old_reports_and_workspaces_are_not_replayed(self):
        dataset, saved, _, _ = self.fixture(records=1)
        for old in (
            "raw_result.json",
            "report.json",
            "cvdp_copilot_synthetic/harness/1/rtl/extra.sv",
        ):
            prefix = self.root / ("old-" + old.split("/")[0])
            path = prefix / old
            path.parent.mkdir(parents=True)
            path.write_text("{}")
            benchmark = CopilotBenchmark(str(dataset), prefix=str(prefix))
            with patch.object(
                Repository,
                "obj",
                side_effect=AssertionError("Must not grade stale files"),
            ):
                with self.assertRaisesRegex(ValueError, "fresh"):
                    benchmark.benchmark(str(saved))
            self.assertEqual(path.read_text(), "{}")

    def test_answer_writer_records_replacements_deterministically(self):
        dataset, _, rows, _ = self.fixture(records=1)
        processor = CopilotProcessor(
            str(dataset), golden=False, prefix=str(self.root / "writer")
        )
        processor.process_json()
        identifier = rows[0]["id"]
        replacement = {"rtl/dut.sv": "CANDIDATE 1", "docs/spec.md": "KEEP"}
        with patch.object(processor, "create_context", return_value=replacement):
            processor.th_prepare(identifier, None)
        self.assertEqual(
            processor.runs[identifier]["output"], {"rtl/dut.sv": "CANDIDATE 1"}
        )

    def test_cli_replay_writes_reports_without_generation(self):
        dataset, saved, rows, _ = self.fixture(records=1)
        prefix = self.root / "cli"
        argv = [
            "run_benchmark.py",
            "-f",
            str(dataset),
            "--answers",
            str(saved),
            "--llm",
            "--model",
            "unused-label",
            "--external-network",
            "--network-name",
            "synthetic-unused",
            "-i",
            rows[0]["id"],
            "-p",
            str(prefix),
        ]
        validation = {"required": False, "validation_passed": True}
        with (
            patch.object(sys, "argv", argv),
            patch("atexit.register"),
            patch("src.logging_util.setup_logging"),
            patch("src.logging_util.cleanup_logging"),
            patch(
                "src.commercial_eda.validate_commercial_eda_setup",
                return_value=validation,
            ),
            patch("src.commercial_eda.print_commercial_eda_info"),
            patch(
                "src.network_util.create_docker_network",
                side_effect=AssertionError("No Docker setup"),
            ),
            patch.object(Repository, "obj", self.grade),
        ):
            runpy.run_path(str(ROOT / "run_benchmark.py"), run_name="__main__")
        raw = json.loads((prefix / "raw_result.json").read_text())
        report = json.loads((prefix / "report.json").read_text())
        self.assertEqual(raw[rows[0]["id"]]["tests"][0]["result"], 0)
        self.assertFalse(report["metadata"]["golden_mode"])
        self.assertEqual(report["metadata"]["model_agent"], "answers_replay")

    def test_invalid_cli_replay_stops_before_output_or_docker(self):
        dataset, saved, _, _ = self.fixture(records=1)
        for script in ("run_benchmark.py", "run_samples.py"):
            prefix = self.root / script
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / script),
                    "-f",
                    str(dataset),
                    "--answers",
                    str(saved),
                    "-i",
                    "missing",
                    "-p",
                    str(prefix),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("no answer record", result.stderr)
            self.assertFalse(prefix.exists())

    def test_failed_sample_does_not_combine_old_reports(self):
        parser = argparse.ArgumentParser()
        add_common_arguments(parser)
        args = parser.parse_args(
            ["-f", "synthetic.jsonl", "-p", str(self.root / "samples")]
        )
        validation = {"required": False, "validation_passed": True}
        with (
            patch(
                "src.commercial_eda.validate_commercial_eda_setup",
                return_value=validation,
            ),
            patch("src.commercial_eda.print_commercial_eda_info"),
            patch("src.network_util.create_docker_network", return_value=False),
            patch("src.network_util.generate_network_name", return_value="synthetic"),
            patch.object(
                run_samples.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(2, ["synthetic"]),
            ),
            patch.object(run_samples, "combine_reports") as combine,
        ):
            with self.assertRaisesRegex(RuntimeError, "stale reports"):
                run_samples.run_samples(args, 1, 1)
            combine.assert_not_called()


if __name__ == "__main__":
    unittest.main()
