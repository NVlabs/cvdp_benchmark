# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline prompt/writeback regressions using synthetic data and a stub API."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from src.dataset_processor import CopilotProcessor
from src.llm_lib.openai_llm import OpenAI_Instance
from src.model_helpers import ModelHelpers
from src.repository import Repository


DUT = "module dut(input logic clk, valid);\nendmodule\n"
ASSERTION = "a_valid: assert property (@(posedge clk) valid);"
COMPLETE = DUT.replace("endmodule", ASSERTION + "\nendmodule").strip()
REQUEST = "Add an assertion that valid is high at each rising clock edge."


def exercise(
    root: Path,
    inputs: dict[str, str],
    outputs: list[str],
    response: str,
    category: int = 14,
) -> tuple[dict[str, str], list[dict[str, str]], dict[str, str]]:
    """Use real assembly, parsing and writes with stubbed API transport.

    Constructors are bypassed to avoid API clients, judges and Docker setup.
    Output values are empty: no reference solution or dataset is loaded.
    """
    identifier = "cvdp_copilot_synthetic_0001"
    row = {
        "id": identifier,
        "categories": [f"cid{category:03d}", "easy"],
        "input": {"prompt": REQUEST, "context": inputs},
        "output": {"context": dict.fromkeys(outputs, "")},
        "harness": {},
    }
    original = copy.deepcopy(row)
    processor = CopilotProcessor.__new__(CopilotProcessor)
    processor.context = {identifier: row}
    processor.golden = False
    processor.prefix = str(root / "prompts")
    processor.helpers = ModelHelpers()

    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=response))]
    )
    create = Mock(return_value=completion)
    model = OpenAI_Instance.__new__(OpenAI_Instance)
    model.context = "You are a helpful assistant."
    model.model = "offline-stub"
    model.debug = False
    model.chat = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    result = processor.create_context(identifier, model)
    create.assert_called_once()
    if row != original:
        raise AssertionError("create_context mutated the source datapoint")

    repository = Repository.__new__(Repository)
    repository.name = str(root / "workspace")
    repository.id = 1
    repository.requires_eda_license = False
    repository.restore_files(inputs)
    repository.restore_files(result)
    disk = {
        filename: (root / "workspace" / "harness" / "1" / filename).read_text()
        for filename in result
    }
    return result, create.call_args.kwargs["messages"], disk


def baseline_user(inputs: dict[str, str], outputs: list[str]) -> str:
    """Return the established user prompt for paths unchanged by PR #54."""
    prompt = "".join(
        f"\nConsider the following content for the file {name}:"
        f"\n```\n{text}\n```"
        for name, text in inputs.items()
    )
    prompt += f"\nProvide me one answer for this request: {REQUEST}\n"
    if len(outputs) == 1:
        prompt += (
            "Please provide your response as plain text without any JSON "
            "formatting. Your response will be saved directly to: "
            f"{outputs[0]}.\n"
        )
    elif outputs:
        prompt += f"Name the files as: {outputs}.\n"
    else:
        prompt += "Provide your response below.\n"
    return prompt


class Cid014WritebackTest(unittest.TestCase):
    """Cover existing/new outputs, JSON, and unaffected categories."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_existing_output_requests_complete_file(self) -> None:
        result, messages, disk = exercise(
            self.root, {"rtl/dut.sv": DUT}, ["rtl/dut.sv"], COMPLETE
        )
        self.assertIn("return that whole file", messages[0]["content"])
        self.assertNotIn(
            "only respond with the assertions", messages[0]["content"]
        )
        self.assertIn("rtl/dut.sv is shown above", messages[1]["content"])
        self.assertIn(
            "your response replaces all of it", messages[1]["content"]
        )
        self.assertEqual(result, {"rtl/dut.sv": COMPLETE})
        self.assertEqual(disk, result)

    def test_fragment_still_replaces_whole_file(self) -> None:
        result, _, disk = exercise(
            self.root, {"rtl/dut.sv": DUT}, ["rtl/dut.sv"], ASSERTION
        )
        self.assertEqual(disk["rtl/dut.sv"], ASSERTION)
        self.assertNotIn("module dut", disk["rtl/dut.sv"])
        self.assertEqual(result, disk)

    def test_fenced_complete_response_is_written_without_fence(self) -> None:
        _, _, disk = exercise(
            self.root, {"rtl/dut.sv": DUT}, ["rtl/dut.sv"],
            f"```systemverilog\n{COMPLETE}\n```",
        )
        self.assertEqual(disk["rtl/dut.sv"], COMPLETE + "\n")

    def test_new_output_keeps_existing_dut(self) -> None:
        inputs = {"rtl/dut.sv": DUT}
        outputs = ["verif/assertions.sv"]
        _, messages, disk = exercise(self.root, inputs, outputs, ASSERTION)
        self.assertEqual(
            messages[1]["content"], baseline_user(inputs, outputs)
        )
        self.assertEqual(disk["rtl/dut.sv"], DUT)
        self.assertEqual(disk[outputs[0]], ASSERTION)

    def test_multiple_outputs_replace_files_using_json_names(self) -> None:
        inputs = {"rtl/dut.sv": DUT, "docs/keep.txt": "Keep this."}
        outputs = ["rtl/dut.sv", "verif/helper.sv"]
        generated = {
            "verif/helper.sv": "module helper; endmodule",
            "rtl/dut.sv": COMPLETE,
        }
        response = json.dumps({
            "code": [{name: text} for name, text in generated.items()]
        })
        _, messages, disk = exercise(self.root, inputs, outputs, response)
        self.assertEqual(
            messages[1]["content"], baseline_user(inputs, outputs)
        )
        self.assertIn("JSON schemas", messages[0]["content"])
        self.assertEqual(disk, {**inputs, **generated})

    def test_multiple_outputs_do_not_merge_assertion_fragments(self) -> None:
        response = json.dumps({
            "code": [{"rtl/dut.sv": ASSERTION}, {"verif/helper.sv": ""}]
        })
        _, _, disk = exercise(
            self.root, {"rtl/dut.sv": DUT},
            ["rtl/dut.sv", "verif/helper.sv"], response,
        )
        self.assertEqual(disk["rtl/dut.sv"], ASSERTION)

    def test_zero_outputs_use_subjective_fallback(self) -> None:
        inputs = {"rtl/dut.sv": DUT}
        _, messages, disk = exercise(
            self.root, inputs, [], json.dumps({"response": "answer"})
        )
        self.assertEqual(messages[1]["content"], baseline_user(inputs, []))
        self.assertEqual(disk, {**inputs, "subjective.txt": "answer"})

    def test_cid003_new_file_prompts_are_unchanged(self) -> None:
        inputs = {"docs/spec.txt": "A synthetic specification."}
        outputs = ["rtl/dut.sv"]
        _, messages, disk = exercise(self.root, inputs, outputs, COMPLETE, 3)
        expected_system = (
            "You are a helpful assistant.\n"
            "You are solving a 'Specification to RTL Translation' problem. "
            "To solve this problem correctly, you should only respond with "
            "the RTL code translated from the specification.\n"
        )
        self.assertEqual(messages[0]["content"], expected_system)
        self.assertEqual(
            messages[1]["content"], baseline_user(inputs, outputs)
        )
        self.assertEqual(disk["rtl/dut.sv"], COMPLETE)

    def test_cid016_existing_output_gets_structural_guidance(self) -> None:
        _, messages, _ = exercise(
            self.root, {"rtl/dut.sv": DUT}, ["rtl/dut.sv"], COMPLETE, 16
        )
        self.assertIn("RTL Debugging and Bug Fixing", messages[0]["content"])
        self.assertNotIn("assertions added", messages[0]["content"])
        self.assertIn(
            "your response replaces all of it", messages[1]["content"]
        )

    def test_cid010_ignores_output_paths_for_comprehension(self) -> None:
        _, messages, disk = exercise(
            self.root, {"rtl/dut.sv": DUT}, ["rtl/dut.sv"],
            json.dumps({"response": "answer"}), 10,
        )
        self.assertIn(
            'format: { "response": "<your answer here>" }',
            messages[1]["content"],
        )
        self.assertNotIn("saved directly to", messages[1]["content"])
        self.assertEqual(disk, {"rtl/dut.sv": DUT, "subjective.txt": "answer"})


if __name__ == "__main__":
    unittest.main()
