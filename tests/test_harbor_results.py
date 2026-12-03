# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline Harbor import tests using synthetic task metadata and trial files."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from run_reporter import ResultParser
from src.adapters.harbor.results import (
    build_raw_results_from_harbor_job,
    import_harbor_jobs,
)
from src.report import Report


class HarborResultsTest(unittest.TestCase):
    """Check failure accounting, repeated attempts, provenance, and reporting."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "synthetic.jsonl"
        self.ids = ["cvdp_agentic_widget", "cvdp_agentic_other"]
        self.write_dataset(self.ids)

    def write_dataset(self, ids: list[str], category: str = "cid003") -> None:
        """Only public metadata is needed; no source or solution payload exists."""
        rows = [{"id": task_id, "categories": [category, "easy"]} for task_id in ids]
        self.dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def trial(
        self,
        task: str = "widget",
        identity: str = "attempt-a",
        reward: object = 1,
        job: str = "job",
        **fields: object,
    ) -> Path:
        """Write one trial with explicit identity and complete synthetic metadata."""
        trial = self.root / job / f"{task}__{identity}"
        trial.mkdir(parents=True)
        result = {
            "id": identity,
            "task_name": task,
            "trial_name": trial.name,
            "task_id": {"path": f"tasks/cid003/{task}"},
            "verifier_result": {"rewards": {"reward": reward}},
            "verifier": {
                "started_at": "2026-01-01T00:00:00Z",
                "finished_at": "2026-01-01T00:00:03Z",
            },
            "exception_info": None,
            "agent_info": {"name": "synthetic-agent", "version": "test"},
        }
        result.update(fields)
        (trial / "result.json").write_text(json.dumps(result))
        return trial

    def import_job(self, **kwargs: object):
        """Import the default fixture job."""
        return import_harbor_jobs([self.root / "job"], self.dataset, **kwargs)

    def test_single_attempt_has_standard_raw_result_and_report(self) -> None:
        self.trial()
        result = self.import_job(expected_ids=[self.ids[0]], expected_attempts=1)
        raw = result.samples[0]
        test = raw[self.ids[0]]["tests"][0]
        self.assertEqual(test["result"], 0)
        self.assertEqual(test["execution"], 3.0)
        self.assertEqual(result.trials[0]["sample_index"], 0)
        self.assertEqual(
            result.trials[0]["trial_result"]["agent_info"]["name"], "synthetic-agent"
        )
        self.assertEqual(Report(raw).categories["cid003"]["easy"]["Passed Problems"], 1)
        self.assertEqual(
            build_raw_results_from_harbor_job(self.root / "job", self.dataset), raw
        )

    def test_all_attempts_survive_and_feed_composite_pass_at_k(self) -> None:
        for ordinal, reward in enumerate((1, 0, 0)):
            self.trial(identity=f"widget-{ordinal}", reward=reward)
            self.trial(task="other", identity=f"other-{ordinal}", reward=0)
        result = self.import_job(expected_ids=self.ids, expected_attempts=3)
        self.assertEqual(len(result.samples), 3)
        self.assertEqual(len(result.trials), 6)
        self.assertEqual(
            sum(sample[self.ids[0]]["errors"] == 0 for sample in result.samples), 1
        )
        composite = {
            "metadata": {"composite": True, "n_samples": 3, "k_threshold": 2},
            "samples": [Report(sample).categories for sample in result.samples],
        }
        path = self.root / "composite.json"
        path.write_text(json.dumps(composite))
        parser = ResultParser(str(path))
        with contextlib.redirect_stdout(io.StringIO()):
            parser.load_results()
            parser.parse_results()
        problems = parser.raw_results["pass_at_k"]["problems"]
        self.assertAlmostEqual(problems[self.ids[0]]["pass_probability"], 2 / 3)
        self.assertEqual(problems[self.ids[1]]["pass_probability"], 0)
        with self.assertRaisesRegex(ValueError, "Multiple Harbor attempts"):
            build_raw_results_from_harbor_job(self.root / "job", self.dataset)

    def test_nullable_sections_allow_reward_file_fallback(self) -> None:
        trial = self.trial(verifier_result=None, verifier=None, exception_info=None)
        (trial / "verifier").mkdir()
        (trial / "verifier" / "reward.json").write_text(
            '{"reward": 1, "extra": "retained"}'
        )
        result = self.import_job()
        test = result.samples[0][self.ids[0]]["tests"][0]
        self.assertEqual(test["result"], 0)
        self.assertEqual(test["execution"], 0)
        self.assertEqual(test["harbor_rewards"]["extra"], "retained")

    def test_missing_rewards_are_explicit_failures(self) -> None:
        self.trial(verifier_result=None, verifier=None)
        result = self.import_job()
        test = result.samples[0][self.ids[0]]["tests"][0]
        self.assertEqual(test["result"], 1)
        self.assertIsNone(test["harbor_score"])
        self.assertIn("reward", test["error_msg"])
        self.assertTrue(result.trials[0]["diagnostics"])

    def test_malformed_and_out_of_range_rewards_fail_without_crashing(self) -> None:
        rewards = [
            None,
            "1",
            "broken",
            True,
            [],
            {},
            float("nan"),
            float("inf"),
            -1,
            1.01,
            10**999,
        ]
        for index, reward in enumerate(rewards):
            self.trial(identity=f"invalid-{index:02}", reward=reward)
        result = self.import_job()
        self.assertEqual(len(result.samples), len(rewards))
        for sample in result.samples:
            test = sample[self.ids[0]]["tests"][0]
            self.assertEqual(test["result"], 1)
            self.assertIsNone(test["harbor_score"])
            self.assertIn("reward", test["error_msg"])
        # Provenance remains valid JSON even if source JSON contained NaN/Infinity.
        json.dumps(result.trials, allow_nan=False)

    def test_bad_reward_file_preserves_original_text(self) -> None:
        trial = self.trial(verifier_result=None)
        (trial / "verifier").mkdir()
        (trial / "verifier" / "reward.json").write_text("not-json")
        result = self.import_job()
        self.assertEqual(result.samples[0][self.ids[0]]["errors"], 1)
        self.assertEqual(result.trials[0]["reward_json"], "not-json")
        self.assertIn(
            "Malformed reward.json", " ".join(result.trials[0]["diagnostics"])
        )

    def test_exception_overrides_positive_reward_and_preserves_details(self) -> None:
        exception = {
            "exception_type": "VerifierTimeoutError",
            "exception_message": "timed out",
            "exception_traceback": "trace",
        }
        self.trial(exception_info=exception)
        result = self.import_job()
        test = result.samples[0][self.ids[0]]["tests"][0]
        self.assertEqual(test["result"], 1)
        self.assertEqual(test["harbor_score"], 1)
        self.assertIn("VerifierTimeoutError", test["error_msg"])
        self.assertEqual(result.trials[0]["trial_result"]["exception_info"], exception)

    def test_agent_timeout_keeps_verifier_score_and_warning(self) -> None:
        exception = {
            "exception_type": "AgentTimeoutError",
            "exception_message": "agent timed out",
        }
        for identity, reward in (("pass", 1), ("fail", 0), ("missing", None)):
            self.trial(identity=identity, reward=reward, exception_info=exception)
        result = self.import_job()
        records = {record["identity"]: record for record in result.trials}
        self.assertFalse(records["pass"]["failed"])
        self.assertTrue(records["fail"]["failed"])
        self.assertTrue(records["missing"]["failed"])
        for record in records.values():
            self.assertIn("AgentTimeoutError", record["warnings"][0])
            self.assertEqual(record["trial_result"]["exception_info"], exception)
            test = result.samples[record["sample_index"]][self.ids[0]]["tests"][0]
            self.assertIn("agent timed out", test["error_msg"])
            report = Report(result.samples[record["sample_index"]]).categories
            self.assertEqual(report["agent_details"]["status_counts"], {"timeout": 1})
            self.assertIn(
                "agent timed out", report["agent_details"]["runs"][0]["error_msg"]
            )

    def test_agent_timeout_cannot_mask_failed_verification_with_positive_reward_file(
        self,
    ) -> None:
        exception = {
            "exception_type": "AgentTimeoutError",
            "exception_message": "agent timed out",
        }
        for index, verifier_result in enumerate((None, {}, {"rewards": None})):
            trial = self.trial(
                identity=f"incomplete-{index}",
                verifier_result=verifier_result,
                exception_info=exception,
            )
            (trial / "verifier").mkdir()
            (trial / "verifier/reward.json").write_text('{"reward": 1}')
        result = self.import_job()
        for sample in result.samples:
            outcome = sample[self.ids[0]]
            self.assertEqual(outcome["errors"], 1)
            self.assertEqual(outcome["agent_status"], "timeout")
            self.assertEqual(outcome["tests"][0]["harbor_score"], 1)
            self.assertIn("verifier did not complete", outcome["tests"][0]["error_msg"])

    def test_malformed_nullable_sections_become_failed_outcomes(self) -> None:
        for i, fields in enumerate(
            (
                {"verifier": "bad"},
                {"verifier_result": []},
                {"config": 42},
                {"exception_info": []},
            )
        ):
            self.trial(identity=f"bad-{i}", **fields)
        result = self.import_job()
        self.assertTrue(
            all(sample[self.ids[0]]["errors"] == 1 for sample in result.samples)
        )

    def test_missing_or_malformed_trial_results_are_not_dropped(self) -> None:
        absent = self.trial(identity="absent")
        (absent / "result.json").unlink()
        malformed = self.trial(identity="malformed")
        (malformed / "result.json").write_text("invalid-result")
        result = self.import_job()
        self.assertEqual(len(result.samples), 2)
        self.assertTrue(
            all(sample[self.ids[0]]["errors"] == 1 for sample in result.samples)
        )
        self.assertEqual(
            {record["result_json"] for record in result.trials},
            {None, "invalid-result"},
        )

    def test_truncated_directory_uses_saved_config_when_result_missing(self) -> None:
        name = "long_task_name_" + "x" * 45
        self.write_dataset(["cvdp_agentic_" + name])
        trial = self.root / "job" / (name[:32] + "__Abc1234")
        trial.mkdir(parents=True)
        (trial / "config.json").write_text(
            json.dumps({"task": {"path": "tasks/" + name}})
        )
        result = self.import_job()
        self.assertEqual(result.trials[0]["task_id"], "cvdp_agentic_" + name)
        self.assertTrue(result.trials[0]["failed"])

    def test_truncated_directory_fallback_requires_unique_expected_selection(
        self,
    ) -> None:
        names = ["task_" + "x" * 35 + suffix for suffix in ("a", "b")]
        ids = ["cvdp_agentic_" + name for name in names]
        self.write_dataset(ids)
        (self.root / "job" / (names[0][:32] + "__Abc1234")).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Unknown Harbor task"):
            self.import_job(expected_ids=ids)
        result = self.import_job(expected_ids=[ids[0]])
        self.assertEqual(set(result.samples[0]), {ids[0]})

    def test_unequal_attempt_counts_are_rejected(self) -> None:
        self.trial(identity="widget-a")
        self.trial(identity="widget-b")
        self.trial(task="other", identity="other-a")
        with self.assertRaisesRegex(ValueError, "Unequal Harbor attempt counts"):
            self.import_job()

    def test_expected_selection_and_attempt_count_detect_missing_or_extra_trials(
        self,
    ) -> None:
        self.trial()
        with self.assertRaisesRegex(ValueError, "task selection mismatch"):
            self.import_job(expected_ids=self.ids)
        with self.assertRaisesRegex(ValueError, "attempt count mismatch"):
            self.import_job(expected_attempts=2)
        self.trial(identity="attempt-b")
        with self.assertRaisesRegex(ValueError, "attempt count mismatch"):
            self.import_job(expected_attempts=1)
        self.trial(task="other", identity="other-a")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.import_job(expected_ids=[self.ids[0]])

    def test_same_task_different_trial_ids_across_jobs_are_preserved(self) -> None:
        self.trial(identity="attempt-b", job="job-b", reward=0)
        self.trial(identity="attempt-a", job="job-a", reward=1)
        jobs = [self.root / "job-b", self.root / "job-a"]
        first = import_harbor_jobs(jobs, self.dataset)
        second = import_harbor_jobs(reversed(jobs), self.dataset)
        self.assertEqual(first, second)
        self.assertEqual(len(first.samples), 2)
        self.assertEqual(
            [sample[self.ids[0]]["errors"] for sample in first.samples], [0, 1]
        )

    def test_cross_job_duplicate_trial_identity_is_rejected(self) -> None:
        self.trial(job="job-a")
        self.trial(job="job-b")
        with self.assertRaisesRegex(ValueError, "Duplicate Harbor trial identity"):
            import_harbor_jobs([self.root / "job-a", self.root / "job-b"], self.dataset)

    def test_different_agents_are_not_pooled_into_one_score(self) -> None:
        self.trial(identity="first", agent_info={"name": "agent-a", "version": "1"})
        self.trial(identity="second", agent_info={"name": "agent-b", "version": "1"})
        with self.assertRaisesRegex(ValueError, "different agents/models"):
            self.import_job()

    def test_unknown_and_conflicting_task_names_are_rejected(self) -> None:
        trial = self.trial(task="unknown")
        with self.assertRaisesRegex(ValueError, "Unknown Harbor task"):
            self.import_job()
        result = json.loads((trial / "result.json").read_text())
        result["task_name"] = "widget"
        (trial / "result.json").write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, "Conflicting task identities"):
            self.import_job()

    def test_dataset_canonical_collisions_are_rejected(self) -> None:
        self.trial()
        self.write_dataset(["cvdp_agentic_Widget", "cvdp_agentic_widget"])
        with self.assertRaisesRegex(ValueError, "collision|Duplicate|duplicate"):
            self.import_job()

    def test_unsupported_categories_and_heavy_inputs_are_rejected(self) -> None:
        self.trial()
        for category in (
            "cid006",
            "cid008",
            "cid009",
            "cid010",
            "cid012",
            "cid013",
            "cid014",
        ):
            with self.subTest(category=category):
                self.write_dataset([self.ids[0]], category)
                with self.assertRaises(ValueError):
                    self.import_job()
        self.write_dataset(["cvdp_agentic_heavy_widget"])
        with self.assertRaises(ValueError):
            self.import_job()

    def test_selected_supported_tasks_can_be_imported_from_mixed_dataset(self) -> None:
        self.trial()
        with self.dataset.open("a") as source:
            source.write(
                json.dumps(
                    {
                        "id": "cvdp_agentic_comprehension",
                        "categories": ["cid006", "easy"],
                    }
                )
                + "\n"
            )
        result = self.import_job(expected_ids=[self.ids[0]])
        self.assertEqual(set(result.samples[0]), {self.ids[0]})

    def test_administrative_directories_are_ignored_but_trial_files_are_not(
        self,
    ) -> None:
        self.trial()
        logs = self.root / "job" / "logs"
        logs.mkdir()
        self.assertEqual(len(self.import_job().trials), 1)
        (logs / "result.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unknown Harbor task"):
            self.import_job()

    def test_reward_threshold_and_expected_attempts_are_validated(self) -> None:
        for threshold in (None, True, 0, -1, 1.1, float("nan"), float("inf"), 10**999):
            with (
                self.subTest(threshold=threshold),
                self.assertRaisesRegex(ValueError, "reward_threshold"),
            ):
                self.import_job(reward_threshold=threshold)
        for attempts in (True, 0, -1, 1.5):
            with (
                self.subTest(attempts=attempts),
                self.assertRaisesRegex(ValueError, "expected_attempts"),
            ):
                self.import_job(expected_attempts=attempts)

    def test_fractional_reward_obeys_binary_threshold(self) -> None:
        self.trial(reward=0.75)
        self.assertEqual(self.import_job().samples[0][self.ids[0]]["errors"], 1)
        self.assertEqual(
            self.import_job(reward_threshold=0.5).samples[0][self.ids[0]]["errors"], 0
        )


if __name__ == "__main__":
    unittest.main()
