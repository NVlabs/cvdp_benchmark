# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runner identity checks use tiny synthetic Git repositories only."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.report import Report
from src import runner_provenance


class RunnerProvenanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="runner-provenance-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.git("init", "--quiet")
        self.git("config", "user.name", "Synthetic Test")
        self.git("config", "user.email", "synthetic@example.invalid")
        (self.root / "run_benchmark.py").write_text("# synthetic runner\n")
        (self.root / ".gitignore").write_text("work*/\n*.json\n*.jsonl\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Synthetic initial revision")

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.root), *args], text=True
        ).strip()

    def test_tagged_checkout_and_dirty_code_have_distinct_identities(self):
        self.git("tag", "v0.0.1-test")
        clean = runner_provenance._collect_runner_provenance(self.root)
        self.assertEqual(clean["runner_version"], "v0.0.1-test")
        self.assertEqual(clean["runner_commit"], self.git("rev-parse", "HEAD"))
        self.assertIs(clean["runner_dirty"], False)
        (self.root / "run_benchmark.py").write_text("# changed synthetic runner\n")
        dirty = runner_provenance._collect_runner_provenance(self.root)
        self.assertEqual(dirty["runner_version"], "v0.0.1-test-dirty")
        self.assertIs(dirty["runner_dirty"], True)
        self.assertEqual(clean["runner_commit"], dirty["runner_commit"])

    def test_untagged_checkout_is_identified_by_commit_without_inventing_version(self):
        result = runner_provenance._collect_runner_provenance(self.root)
        self.assertEqual(
            result["runner_version"], "git-" + self.git("rev-parse", "HEAD")[:12]
        )
        self.assertEqual(result["runner_provenance"], "git")

    def test_generated_results_do_not_mark_runner_dirty_but_new_source_does(self):
        output = self.root / "work_synthetic"
        output.mkdir()
        (output / "generated.py").write_text("# ignored generated artifact\n")
        (self.root / "report.json").write_text('{"synthetic": true}\n')
        (self.root / "temporary-report.txt").write_text("synthetic report\n")
        self.assertIs(
            runner_provenance._collect_runner_provenance(self.root)["runner_dirty"],
            False,
        )
        (self.root / "new_runner.py").write_text(
            "# untracked source affects runner identity\n"
        )
        self.assertIs(
            runner_provenance._collect_runner_provenance(self.root)["runner_dirty"],
            True,
        )

    def test_source_archive_does_not_inherit_an_enclosing_repository_identity(self):
        archive = self.root / "unpacked-runner"
        archive.mkdir()
        result = runner_provenance._collect_runner_provenance(archive)
        self.assertEqual(result["runner_provenance"], "unavailable")
        self.assertEqual(result["runner_version"], "unknown")
        self.assertIsNone(result["runner_commit"])

    def test_git_unavailable_is_explicit_and_nonfatal(self):
        with patch.object(
            runner_provenance.subprocess, "run", side_effect=FileNotFoundError
        ):
            result = runner_provenance._collect_runner_provenance(self.root)
        self.assertEqual(result["runner_version"], "unknown")
        self.assertIsNone(result["runner_commit"])
        self.assertIsNone(result["runner_dirty"])

    def test_process_snapshot_is_cached_and_callers_cannot_mutate_it(self):
        runner_provenance._cached_runner_provenance.cache_clear()
        self.addCleanup(runner_provenance._cached_runner_provenance.cache_clear)
        expected = {"runner_version": "synthetic", "runner_commit": "synthetic-sha"}
        with patch.object(
            runner_provenance, "_collect_runner_provenance", return_value=expected
        ) as collect:
            first = runner_provenance.get_runner_provenance()
            first["runner_commit"] = "caller-mutated"
            second = runner_provenance.get_runner_provenance()
        collect.assert_called_once()
        self.assertEqual(second, expected)

    def test_report_metadata_does_not_change_scores_and_read_preserves_recorded_identity(
        self,
    ):
        raw = {
            "synthetic_task": {
                "category": "cid003",
                "difficulty": "easy",
                "errors": 0,
                "tests": [
                    {"result": 0, "execution": 0.1, "log": None, "error_msg": None}
                ],
            }
        }
        provenance = runner_provenance._collect_runner_provenance(self.root)
        with patch("src.report.get_runner_provenance", return_value=provenance):
            report = Report(raw)
        self.assertEqual(report.categories["cid003"]["easy"]["Passed Problems"], 1)
        self.assertEqual(
            report.categories["metadata"]["runner_commit"], provenance["runner_commit"]
        )
        self.assertEqual(
            report.categories["metadata"]["runner_identity_scope"], "report_generation"
        )
        path = self.root / "report.json"
        path.write_text(json.dumps(report.categories))
        with patch(
            "src.report.get_runner_provenance",
            side_effect=AssertionError("Must not relabel saved reports"),
        ):
            loaded = Report()
            loaded.read_report(path)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                loaded.report_header()
        self.assertEqual(loaded.categories, report.categories)
        self.assertIn(provenance["runner_commit"], output.getvalue())

    def test_native_composite_records_combining_runner_and_preserves_sample_identity(
        self,
    ):
        from run_samples import combine_reports

        sample = self.root / "sample_1"
        sample.mkdir()
        original_metadata = {
            "runner_commit": "original-report-commit",
            "dataset_path": "synthetic.jsonl",
        }
        (sample / "report.json").write_text(json.dumps({"metadata": original_metadata}))
        output = self.root / "combined"
        provenance = runner_provenance._collect_runner_provenance(self.root)
        with (
            patch("run_samples.get_runner_provenance", return_value=provenance),
            patch("src.report.auto_generate_text_report"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            combine_reports([str(sample)], str(output), 1, 1)
        combined = json.loads((output / "composite_report.json").read_text())
        self.assertEqual(
            combined["metadata"]["runner_commit"], provenance["runner_commit"]
        )
        self.assertEqual(
            combined["metadata"]["runner_identity_scope"], "report_generation"
        )
        self.assertEqual(combined["samples"][0]["metadata"], original_metadata)


if __name__ == "__main__":
    unittest.main()
