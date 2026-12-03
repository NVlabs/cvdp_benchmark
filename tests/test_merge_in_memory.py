# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic unified-diff boundaries, EOF markers and production preparation."""

from contextlib import redirect_stdout
import difflib
import io
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from src.data_transformer import DataTransformer
from src.dataset_processor import AgenticProcessor, CopilotProcessor
from src.merge_in_memory import diff_apply, diff_apply_bulk, diff_make
from src.preparation import PreparationError, validate_golden_references


def canonical_diff(before, after, context=3):
    """Build LF-delimited unified records, including explicit EOF markers."""

    def lines(text):
        parts = text.split("\n")
        return [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])

    records = difflib.unified_diff(
        lines(before),
        lines(after),
        fromfile="a/file.txt",
        tofile="b/file.txt",
        n=context,
    )
    return "".join(
        record if record.endswith("\n") else record + "\n\\ No newline at end of file\n"
        for record in records
    )


class PatchParserTests(unittest.TestCase):
    def check_roundtrip(self, before, after, context=3):
        patch = canonical_diff(before, after, context)
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(diff_apply(before, patch), after)
            self.assertEqual(diff_apply(after, patch, reverse=True), before)
        self.assertNotIn("Warning:", output.getvalue())

    def test_zero_ranges_forward_and_reverse(self):
        for before, after in (
            ("OLD\n", ""),
            ("FIRST\nSECOND\nTHIRD\n", ""),
            ("FIRST\nSECOND\n", "SECOND\n"),
            ("FIRST\nSECOND\nTHIRD\n", "FIRST\nTHIRD\n"),
            ("FIRST\nSECOND\n", "FIRST\n"),
            ("", "NEW\n"),
        ):
            for context in (0, 3):
                with self.subTest(before=before, after=after, context=context):
                    self.check_roundtrip(before, after, context)

    def test_exhaustive_small_terminated_files(self):
        texts = [
            "".join(parts)
            for length in range(4)
            for parts in itertools.product(("A\n", "B\n"), repeat=length)
        ]
        for before, after, context in itertools.product(texts, texts, (0, 3)):
            if before != after:
                with self.subTest(before=before, after=after, context=context):
                    self.check_roundtrip(before, after, context)

    def test_body_records_that_resemble_file_headers(self):
        for text in (
            "--value\n",
            "-- value\n",
            "++value\n",
            "++ value\n",
            "---\n",
            "+++\n",
        ):
            for before, after in ((text, ""), ("", text), (text, "CHANGED\n")):
                with self.subTest(before=before, after=after):
                    self.check_roundtrip(before, after, 0)

    def test_explicit_eof_markers_preserve_blank_lines_and_cr(self):
        for before, after in (
            ("OLD", "NEW"),
            ("OLD", "OLD\n"),
            ("OLD\n", "OLD"),
            ("", "NEW"),
            ("OLD", ""),
            ("OLD", "NEW\n\n"),
            ("OLD\n\n", "NEW"),
            ("OLD\nLAST", "NEW\nLAST"),
            ("OLD\r\n", "NEW\r"),
            ("OLD\r", "NEW\r\n"),
            ("\n", "LAST"),
            ("OLD", "\n"),
        ):
            with self.subTest(before=before, after=after):
                self.check_roundtrip(before, after)

    def test_multiple_hunks_in_both_directions(self):
        self.check_roundtrip("A\nB\nC\nD\nE\nF\nG\nH\n", "C\nD\nE\nF\nG\nZ\n", 0)
        self.check_roundtrip(
            "--start\nKEEP\nKEEP\nKEEP\nKEEP\nKEEP\n++end",
            "NEW\nKEEP\nKEEP\nKEEP\nKEEP\nKEEP\nLAST\n",
            1,
        )

    def test_bulk_reverse_undoes_patches_in_reverse_order(self):
        texts = ("A\nB\n", "B\n", "", "C")
        patches = [canonical_diff(a, b, 0) for a, b in zip(texts, texts[1:])]
        self.assertEqual(diff_apply_bulk(texts[0], patches), texts[-1])
        self.assertEqual(diff_apply_bulk(texts[-1], patches, reverse=True), texts[0])

    def test_legacy_diff_make_roundtrips_and_unmarked_eof_compatibility(self):
        texts = ("", "OLD", "OLD\n", "OLD\n\n", "--old\r\n", "NEW\nLAST")
        for before, after in itertools.product(texts, repeat=2):
            with self.subTest(before=before, after=after):
                patch = diff_make(before, after)
                self.assertEqual(diff_apply(before, patch), after)
                self.assertEqual(diff_apply(after, patch, reverse=True), before)
        # Legacy references omit EOF markers. Retain their source-newline
        # convention while correctly deleting all actual source lines.
        patch = "@@ -1 +0,0 @@\n-OLD\n"
        self.assertEqual(diff_apply("OLD", patch), "")
        self.assertEqual(diff_apply("OLD\n", patch), "")
        self.assertEqual(diff_apply("OLD", "@@ -1 +1 @@\n-OLD\n+NEW\n"), "NEW")

    @unittest.skipUnless(shutil.which("git"), "git is required for the patch oracle")
    def test_canonical_boundary_bytes_agree_with_git(self):
        cases = [
            ("OLD\n", ""),
            ("OLD", ""),
            ("", "NEW"),
            ("-- value\n", "++ value"),
            ("OLD", "NEW\n\n"),
            ("OLD\n\n", "NEW"),
            ("OLD\r", "NEW\r\n"),
            ("A\nB\nC\n", "A\nC\n"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "file.txt"
            for before, after in cases:
                patch = canonical_diff(before, after, 0)
                for reverse in (False, True):
                    with self.subTest(before=before, after=after, reverse=reverse):
                        source, expected = (
                            (after, before) if reverse else (before, after)
                        )
                        target.write_bytes(source.encode())
                        command = ["git", "apply", "--unidiff-zero"]
                        if reverse:
                            command.append("--reverse")
                        result = subprocess.run(
                            command,
                            cwd=directory,
                            input=patch.encode(),
                            capture_output=True,
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(target.read_bytes(), expected.encode())
                        self.assertEqual(diff_apply(source, patch, reverse), expected)

    def test_native_and_converted_golden_prepare_empty_files(self):
        row = {
            "id": "cvdp_agentic_synthetic_0001",
            "categories": ["cid003", "easy"],
            "prompt": "Synthetic task.",
            "context": {"rtl/old.sv": "--OLD\n", "rtl/keep.sv": "BEFORE\n"},
            "patch": {
                "rtl/old.sv": canonical_diff("--OLD\n", ""),
                "rtl/keep.sv": canonical_diff("BEFORE\n", "AFTER\n"),
            },
            "harness": {},
        }
        converted = DataTransformer().transform_datapoint_to_copilot(row)
        self.assertEqual(converted["output"]["context"]["rtl/old.sv"], "")
        validate_golden_references(converted)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            for kind, cls, data in (
                ("agentic", AgenticProcessor, row),
                ("copilot", CopilotProcessor, converted),
            ):
                dataset = root / (kind + ".jsonl")
                dataset.write_text(json.dumps(data) + "\n")
                processor = cls(
                    str(dataset),
                    golden=True,
                    prefix=str(root / kind),
                    manage_network=False,
                )
                processor.process_json()
                _, _, repo = processor.prepare(data["id"])
                self.assertEqual(
                    (Path(repo.issue_path) / "rtl/old.sv").read_bytes(), b""
                )
                self.assertEqual(
                    (Path(repo.issue_path) / "rtl/keep.sv").read_bytes(), b"AFTER\n"
                )

    def test_deletion_only_conversion_does_not_bypass_redaction_guard(self):
        row = {
            "id": "cvdp_agentic_synthetic_0001",
            "categories": ["cid003", "easy"],
            "prompt": "Synthetic task.",
            "context": {"rtl/old.sv": "OLD\n"},
            "patch": {"rtl/old.sv": canonical_diff("OLD\n", "")},
            "harness": {},
        }
        converted = DataTransformer().transform_datapoint_to_copilot(row)
        self.assertEqual(converted["output"]["context"], {"rtl/old.sv": ""})
        # The public schema cannot distinguish this all-empty replacement from
        # withheld contents. Native agentic golden retains the explicit diff.
        with self.assertRaisesRegex(PreparationError, "reference contents unavailable"):
            validate_golden_references(converted)
        validate_golden_references(row)
