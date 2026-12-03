# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import itertools
import json
import math
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_reporter import ResultParser, main, pass_at_k, validate_k_threshold


class PassAtKTest(unittest.TestCase):
    def test_k1_is_mean_pass_rate(self):
        for n in range(1, 11):
            for c in range(0, n + 1):
                self.assertAlmostEqual(pass_at_k(n, c, 1), c / n)

    def test_k_equals_n_is_any_sample_passed(self):
        for n in range(1, 11):
            self.assertEqual(pass_at_k(n, 0, n), 0.0)
            for c in range(1, n + 1):
                self.assertEqual(pass_at_k(n, c, n), 1.0)

    def test_matches_combinatorial_definition(self):
        for n in range(1, 11):
            for k in range(1, n + 1):
                for c in range(0, n + 1):
                    draws = list(itertools.combinations(range(n), k))
                    expected = sum(
                        any(index < c for index in draw) for draw in draws
                    ) / len(draws)
                    self.assertAlmostEqual(
                        pass_at_k(n, c, k), expected, msg=f"n={n} c={c} k={k}"
                    )

    def test_known_values(self):
        self.assertAlmostEqual(pass_at_k(5, 1, 2), 0.4)
        self.assertAlmostEqual(pass_at_k(5, 3, 3), 1.0)
        self.assertAlmostEqual(
            pass_at_k(5, 1, 5), 1.0
        )  # naive 1-(4/5)^5 would give 0.672

    def test_unbiased_under_binomial_sampling(self):
        n, k = 5, 3
        for p in (0.1, 0.3, 0.5, 0.9):
            expectation = sum(
                math.comb(n, c) * p**c * (1 - p) ** (n - c) * pass_at_k(n, c, k)
                for c in range(n + 1)
            )
            self.assertAlmostEqual(expectation, 1.0 - (1.0 - p) ** k)

    def test_zero_samples(self):
        self.assertEqual(pass_at_k(0, 0, 1), 0.0)

    def test_invalid_k(self):
        for invalid_k in (0, -1, True, 1.5, "1"):
            with self.subTest(k=invalid_k), self.assertRaises(ValueError):
                validate_k_threshold(invalid_k)
        with self.assertRaises(ValueError):
            validate_k_threshold(6, 5)
        validate_k_threshold(5, 5)
        with self.assertRaises(ValueError):
            pass_at_k(5, 2, 6)


class CompositePassAtKTest(unittest.TestCase):
    """Exercise the real report aggregation using only synthetic local results."""

    @staticmethod
    def binary_sample(results: dict[str, bool]) -> dict:
        """Build one sample with explicit problem outcomes, including dotted IDs."""
        return {
            "cid002": {
                "easy": {
                    "Passed Problems": sum(results.values()),
                    "Total Problems": len(results),
                    "problems": [
                        {"id": problem_id, "tests": [{"result": 0 if passed else 1}]}
                        for problem_id, passed in results.items()
                    ],
                }
            }
        }

    def parse(
        self, samples: list[dict], k: int, declared_n: int | None = None
    ) -> ResultParser:
        """Load a composite fixture through the public parser entry points."""
        return self.parse_report(
            {
                "metadata": {
                    "composite": True,
                    "n_samples": declared_n or len(samples),
                    "k_threshold": k,
                },
                "samples": samples,
            }
        )

    def parse_report(self, report: dict, override_k: int | None = None) -> ResultParser:
        """Parse a supplied report, optionally overriding its selected k."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "composite.json"
            path.write_text(json.dumps(report))
            parser = ResultParser(str(path))
            with contextlib.redirect_stdout(io.StringIO()):
                parser.load_results()
                if override_k is not None:
                    parser.k_threshold = override_k
                parser.parse_results()
        return parser

    def test_problem_category_and_overall_probabilities(self) -> None:
        samples = [
            self.binary_sample({"fixture.H.264": i == 0, "other": i < 2})
            for i in range(5)
        ]
        parser = self.parse(samples, k=2)
        results = parser.raw_results["pass_at_k"]
        self.assertAlmostEqual(
            results["problems"]["fixture.H.264"]["pass_probability"], 0.4
        )
        self.assertAlmostEqual(results["problems"]["other"]["pass_probability"], 0.7)
        self.assertAlmostEqual(
            parser.categories["cid002"].easy.problem_pass_percentage, 55.0
        )
        self.assertAlmostEqual(
            parser.categories["cid002"].overall_problem_pass_percentage, 55.0
        )
        self.assertAlmostEqual(results["metrics"]["avg_success_probability"], 0.55)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            parser.print_pass_at_k_distribution()
        self.assertIn("40.00%", output.getvalue())
        self.assertIn("70.00%", output.getvalue())
        self.assertNotIn("36.00%", output.getvalue())

    def test_k1_preserves_aggregate_mean(self) -> None:
        parser = self.parse(
            [self.binary_sample({"one": i == 0, "two": i < 2}) for i in range(5)], k=1
        )
        self.assertAlmostEqual(
            parser.categories["cid002"].overall_problem_pass_percentage, 30.0
        )

    def test_missing_sample_reports_use_actual_sample_count(self) -> None:
        parser = self.parse(
            [self.binary_sample({"one": i == 0}) for i in range(3)], k=2, declared_n=5
        )
        self.assertEqual(parser.n_samples, 3)
        self.assertEqual(parser.raw_results["metadata"]["n_samples"], 3)
        self.assertEqual(parser.raw_results["pass_at_k"]["metrics"]["n_samples"], 3)
        self.assertAlmostEqual(
            parser.raw_results["pass_at_k"]["problems"]["one"]["pass_probability"],
            2 / 3,
        )

    def test_missing_samples_cannot_support_requested_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "k <= n_samples"):
            self.parse(
                [self.binary_sample({"one": True}) for _ in range(3)], k=4, declared_n=5
            )

    def test_absent_problem_record_keeps_existing_failure_semantics(self) -> None:
        parser = self.parse(
            [
                self.binary_sample({"one": True}),
                self.binary_sample({}),
                self.binary_sample({"one": False}),
            ],
            k=2,
        )
        problem = parser.raw_results["pass_at_k"]["problems"]["one"]
        self.assertEqual(problem["sample_results"], [True, False, False])
        self.assertAlmostEqual(problem["pass_probability"], 2 / 3)

    def test_comprehension_scores_remain_means_for_every_k(self) -> None:
        samples = []
        for score in (0.2, 0.4, 0.9):
            sample = {}
            for category in ("cid006", "cid008", "cid009", "cid010"):
                sample[category] = {
                    "easy": {
                        "Passed Problems": score,
                        "Total Problems": 1,
                        "problems": [
                            {"id": category + "_fixture", "tests": [{"result": score}]}
                        ],
                    }
                }
            samples.append(sample)
        for k in (1, 2, 3):
            with self.subTest(k=k):
                parser = self.parse(samples, k=k)
                for problem in parser.raw_results["pass_at_k"]["problems"].values():
                    self.assertTrue(problem["is_score_based"])
                    self.assertAlmostEqual(problem["pass_probability"], 0.5)
                    self.assertEqual(problem["scores_in_samples"], [0.2, 0.4, 0.9])
                self.assertAlmostEqual(
                    parser.raw_results["pass_at_k"]["metrics"][
                        "avg_success_probability"
                    ],
                    0.5,
                )

    def test_saved_results_are_recomputed_from_samples_for_k_override(self) -> None:
        parser = self.parse(
            [self.binary_sample({"one": i == 0}) for i in range(5)], k=1
        )
        updated = self.parse_report(parser.raw_results, override_k=2)
        self.assertAlmostEqual(
            updated.raw_results["pass_at_k"]["problems"]["one"]["pass_probability"], 0.4
        )
        self.assertEqual(updated.raw_results["metadata"]["k_threshold"], 2)
        self.assertAlmostEqual(
            self.parse_report(updated.raw_results)
            .categories["cid002"]
            .overall_problem_pass_percentage,
            40.0,
        )

    def test_stale_cached_probability_is_ignored_when_samples_exist(self) -> None:
        parser = self.parse(
            [self.binary_sample({"one": i == 0}) for i in range(5)], k=2
        )
        parser.raw_results["pass_at_k"] = {
            "categories": {},
            "problems": {},
            "metrics": {},
        }
        updated = self.parse_report(parser.raw_results)
        self.assertAlmostEqual(
            updated.raw_results["pass_at_k"]["problems"]["one"]["pass_probability"], 0.4
        )

    def test_legacy_cache_without_samples_is_not_reported_as_corrected(self) -> None:
        report = {
            "metadata": {"composite": True, "n_samples": 5, "k_threshold": 2},
            "pass_at_k": {"categories": {}, "problems": {}, "metrics": {}},
        }
        with self.assertRaisesRegex(ValueError, "original samples"):
            self.parse_report(report)

    def test_current_cache_can_be_read_but_cannot_override_k_without_samples(
        self,
    ) -> None:
        parser = self.parse(
            [self.binary_sample({"one": i == 0}) for i in range(5)], k=2
        )
        del parser.raw_results["samples"]
        cached = self.parse_report(parser.raw_results)
        self.assertAlmostEqual(
            cached.categories["cid002"].overall_problem_pass_percentage, 40.0
        )
        with self.assertRaisesRegex(ValueError, "original samples"):
            self.parse_report(parser.raw_results, override_k=3)

    def test_saved_fractional_counts_keep_precision_without_samples(self) -> None:
        parser = self.parse(
            [self.binary_sample({"one": i == 0}) for i in range(3)], k=1
        )
        del parser.raw_results["samples"]
        cached = self.parse_report(parser.raw_results)
        category = cached.categories["cid002"]
        self.assertAlmostEqual(category.total_passed_problems, 1 / 3)
        self.assertAlmostEqual(category.total_failed_problems, 2 / 3)
        self.assertAlmostEqual(category.overall_problem_pass_percentage, 100 / 3)
        self.assertAlmostEqual(category.easy.problem_pass_percentage, 100 / 3)

    def test_distribution_keeps_binary_and_score_groups_separate(self) -> None:
        samples = []
        for i in range(5):
            sample = self.binary_sample({"binary": i == 0})
            sample["cid006"] = {
                "easy": {
                    "Passed Problems": 0.202,
                    "Total Problems": 1,
                    "problems": [{"id": "score", "tests": [{"result": 0.202}]}],
                }
            }
            samples.append(sample)
        parser = self.parse(samples, k=2)
        with patch("run_reporter.tabulate", return_value="") as table:
            with contextlib.redirect_stdout(io.StringIO()):
                parser.print_pass_at_k_distribution()
        summary_rows = table.call_args_list[0].args[0]
        self.assertEqual(len(summary_rows), 2)
        self.assertEqual([row[1] for row in summary_rows], [1, 1])
        self.assertEqual([row[3] for row in summary_rows], ["40.00%", "20.20%"])
        detail_rows = table.call_args_list[1].args[0]
        self.assertTrue(
            any("Pass@2, n=5 Probability: 40.00%" in row for row in detail_rows)
        )
        self.assertTrue(
            any("Score-based Probability: 20.20%" in row for row in detail_rows)
        )

    def test_invalid_reporter_cli_k_exits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "composite.json"
            path.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "composite": True,
                            "n_samples": 1,
                            "k_threshold": 1,
                        },
                        "samples": [self.binary_sample({"one": True})],
                    }
                )
            )
            for k in ("0", "-1", "2"):
                with (
                    self.subTest(k=k),
                    patch("sys.argv", ["run_reporter.py", str(path), "-k", k]),
                ):
                    with (
                        contextlib.redirect_stdout(io.StringIO()),
                        contextlib.redirect_stderr(io.StringIO()),
                    ):
                        with self.assertRaises(SystemExit) as error:
                            main()
                    self.assertEqual(error.exception.code, 1)

    def test_invalid_sample_cli_options_exit_before_starting_work(self) -> None:
        script = Path(__file__).resolve().parents[1] / "run_samples.py"
        for arguments in (
            ("-n", "0"),
            ("-n", "-1"),
            ("-k", "0"),
            ("-k", "-1"),
            ("-n", "2", "-k", "3"),
        ):
            with self.subTest(arguments=arguments):
                output = io.StringIO()
                with patch("sys.argv", [str(script), "-f", "unused.jsonl", *arguments]):
                    with patch("src.logging_util.setup_logging") as setup_logging:
                        with patch(
                            "subprocess.run",
                            side_effect=AssertionError("No subprocess may start"),
                        ):
                            with (
                                contextlib.redirect_stdout(output),
                                contextlib.redirect_stderr(output),
                            ):
                                with self.assertRaises(SystemExit) as error:
                                    runpy.run_path(str(script), run_name="__main__")
                        setup_logging.assert_not_called()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("error:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
