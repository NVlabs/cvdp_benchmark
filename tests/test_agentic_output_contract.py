# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve the copilot filename contract without exposing reference contents."""

import copy
from contextlib import redirect_stdout
from functools import partial
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.data_transformer import DataTransformer
from src.dataset_processor import AgenticProcessor
from src.report import Report


REQUEST = "Implement the counter described in docs/spec.txt."
REFERENCE = "PRIVATE_SYNTHETIC_REFERENCE_CONTENT"
HIDDEN_PATH = "rtl/undisclosed_native_fix.sv"


def row(outputs):
    return {
        "id": "cvdp_copilot_synthetic_0001",
        "categories": ["cid003", "easy"],
        "input": {"prompt": REQUEST, "context": {"docs/spec.txt": "A counter."}},
        "output": {"context": outputs, "response": ""},
        "harness": {"files": {"src/hidden_check.py": "PRIVATE_SYNTHETIC_HARNESS"}},
    }


def agent_payload(converted):
    """Use the native runner's actual prompt construction, without Docker."""
    processor = AgenticProcessor.__new__(AgenticProcessor)
    processor.context = {converted["id"]: converted}
    return processor._build_agent_prompt_payload(converted["id"])


class AgenticOutputContractTests(unittest.TestCase):
    def setUp(self):
        self.transformer = DataTransformer()

    def test_public_empty_output_keeps_required_filename_and_extension(self):
        source = row({"rtl/counter.sv": ""})
        before = copy.deepcopy(source)
        converted = self.transformer.transform_datapoint_to_agentic(source)
        payload = agent_payload(converted)
        self.assertEqual(source, before)
        self.assertEqual(set(payload), {"prompt"})
        self.assertTrue(payload["prompt"].startswith(REQUEST))
        self.assertIn('"rtl/counter.sv"', payload["prompt"])
        self.assertIn("exactly these paths", payload["prompt"])
        self.assertEqual(converted["context"], source["input"]["context"])

    def test_reference_values_do_not_change_agent_prompt(self):
        prompts = []
        for value in ("", REFERENCE, "A_DIFFERENT_PRIVATE_REFERENCE"):
            converted = self.transformer.transform_datapoint_to_agentic(
                row({"rtl/counter.sv": value})
            )
            payload = agent_payload(converted)
            prompts.append(payload)
            self.assertNotIn(REFERENCE, json.dumps(payload))
            self.assertNotIn("PRIVATE_SYNTHETIC_HARNESS", json.dumps(payload))
            self.assertNotIn("src/hidden_check.py", json.dumps(payload))
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[1], prompts[2])

    def test_multiple_declared_outputs_preserve_names_and_order(self):
        paths = ["rtl/counter.sv", "verif/counter_tb.v", "docs/notes.txt"]
        converted = self.transformer.transform_datapoint_to_agentic(
            row(dict.fromkeys(paths, ""))
        )
        prompt = agent_payload(converted)["prompt"]
        positions = [prompt.index(json.dumps(path)) for path in paths]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(
            self.transformer.transform_datapoint_to_agentic(converted), converted
        )

    def test_no_declared_outputs_does_not_infer_paths_from_reference_response(self):
        for outputs in ({}, None):
            source = row({})
            if outputs is None:
                del source["output"]
            else:
                source["output"]["response"] = REFERENCE
            converted = self.transformer.transform_datapoint_to_agentic(source)
            self.assertEqual(agent_payload(converted), {"prompt": REQUEST})

    def test_native_and_heavy_patch_paths_never_become_output_hints(self):
        for identifier, context in (
            ("cvdp_agentic_synthetic_0001", {"docs/spec.txt": "A counter."}),
            (
                "cvdp_agentic_heavy_synthetic_0001",
                {"repo": "public", "commit": "a" * 40},
            ),
        ):
            source = {
                "id": identifier,
                "prompt": REQUEST,
                "context": context,
                "patch": {HIDDEN_PATH: REFERENCE},
                "harness": {},
            }
            converted = self.transformer.transform_datapoint_to_agentic(source)
            self.assertEqual(converted, source)
            self.assertEqual(agent_payload(converted), {"prompt": REQUEST})
            self.assertNotIn(HIDDEN_PATH, json.dumps(agent_payload(converted)))

    def test_comprehension_keeps_the_non_agentic_response_contract(self):
        # CopilotProcessor ignores output filenames for comprehension even
        # when the source row contains reference context. Preserve that rule.
        for category in (6, 8, 9, 10):
            source = row({HIDDEN_PATH: REFERENCE})
            source["categories"] = [f"cid{category:03d}", "easy"]
            source["output"]["response"] = REFERENCE
            converted = self.transformer.transform_datapoint_to_agentic(source)
            self.assertEqual(agent_payload(converted), {"prompt": REQUEST})

    def test_file_conversion_delivers_contract_and_preserves_source_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.jsonl"
            original = (json.dumps(row({"rtl/counter.sv": ""})) + "\n").encode()
            path.write_bytes(original)
            with redirect_stdout(io.StringIO()):
                transformed_path = self.transformer.transform_dataset_to_agentic(
                    str(path)
                )
            self.assertIsNotNone(transformed_path)
            converted = json.loads(Path(transformed_path).read_text())
            self.assertIn('"rtl/counter.sv"', agent_payload(converted)["prompt"])
            self.assertEqual(path.read_bytes(), original)


class AgentComprehensionAnswerTests(unittest.TestCase):
    """The answer that the agent wrote must be scored like a model's answer."""

    ANSWER = "The synthetic counter wraps to zero after its maximum value."

    def score(self, category, *answers):
        """Score one converted comprehension task and return the last result.

        Each answer is one run of a fake agent in the same prefix. None means that
        the agent writes nothing. Without answers the task runs in golden mode.
        """
        source = row({})
        source["categories"] = [category, "easy"]
        source["output"]["response"] = self.ANSWER
        source["harness"] = {}
        converted = DataTransformer().transform_datapoint_to_agentic(source)
        judged = []

        def judge(response, reference, prompt=""):
            judged.append((response, reference))
            return 1.0, "Synthetic verdict."

        def agent(answer, issue_path, agent, data_id=None):
            if answer is not None:
                path = Path(issue_path) / "docs" / "subjective.txt"
                path.parent.mkdir(exist_ok=True)
                path.write_text(answer)
            return {"agent_status": "completed", "agent_returncode": 0}

        with (
            tempfile.TemporaryDirectory() as temporary,
            redirect_stdout(io.StringIO()),
            patch("src.dataset_processor.subprocess.run"),
            patch.object(
                AgenticProcessor,
                "sbj_llm_model",
                SimpleNamespace(subjective_score=judge),
            ),
        ):
            dataset = Path(temporary) / "synthetic.jsonl"
            dataset.write_text(json.dumps(converted) + "\n")
            for answer in answers or [None]:
                processor = AgenticProcessor(
                    str(dataset),
                    golden=not answers,
                    prefix=str(Path(temporary) / "work"),
                )
                processor.agent = "synthetic-agent"
                processor.agent_run = partial(agent, answer)
                processor.process_json()
                processor.all_prepare()
                results = processor.all_run()
            report = Report(results, prefix=temporary)
        scored = report.categories[category]["easy"]["Passed Problems"]
        return results[converted["id"]], scored, judged

    def test_answer_is_scored_by_bleu(self):
        result, scored, judged = self.score("cid006", self.ANSWER)
        self.assertEqual([test["result"] for test in result["tests"]], [0, 0])
        self.assertAlmostEqual(scored, 1.0)
        self.assertEqual(judged, [])

    def test_answer_is_scored_by_the_llm_judge(self):
        result, scored, judged = self.score("cid010", self.ANSWER)
        self.assertEqual([test["result"] for test in result["tests"]], [0])
        self.assertAlmostEqual(scored, 1.0)
        self.assertEqual(judged, [(self.ANSWER, self.ANSWER)])

    def test_reference_passes_in_golden_mode(self):
        result, scored, _ = self.score("cid010")
        self.assertEqual([test["result"] for test in result["tests"]], [0])
        self.assertAlmostEqual(scored, 1.0)

    def test_missing_answer_still_fails(self):
        result, scored, judged = self.score("cid010", None)
        self.assertEqual(
            [test["error_msg"] for test in result["tests"]],
            ["No content for subjective scoring"],
        )
        self.assertEqual(scored, 0)
        self.assertEqual(judged, [])

    def test_answer_of_an_earlier_run_is_not_scored(self):
        _, scored, judged = self.score("cid010", self.ANSWER, None)
        self.assertEqual(scored, 0)
        self.assertEqual(len(judged), 1)


if __name__ == "__main__":
    unittest.main()
