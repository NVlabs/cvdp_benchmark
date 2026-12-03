# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic export and verifier tests; no real datasets or containers."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from src.adapters.harbor.cvdp import convert_dataset, parse_env_file, PLAN_NAME
from src.config_manager import config


def fixture():
    return {
        "id": "cvdp_agentic_widget_0001",
        "categories": ["cid003", "easy"],
        "prompt": "Write /code/rtl/widget.sv using /code/docs/spec.md",
        "context": {
            "docs/spec.md": "Synthetic specification",
            "rtl/widget.sv": "module widget; endmodule",
        },
        "harness": {
            "Dockerfile": "FROM __OSS_SIM_IMAGE__\nWORKDIR /code/rundir\nCOPY src/ /src/\n",
            "docker-compose.yml": yaml.safe_dump(
                {
                    "services": {
                        "test": {
                            "build": ".",
                            "command": [sys.executable, "../src/check.py"],
                            "env_file": ["./src/first.env", "./src/second.env"],
                            "environment": {"OVERRIDE": "inline"},
                            "volumes": ["./rtl:/code/rtl", "./src:/code/src"],
                        }
                    }
                }
            ),
            "src/first.env": 'GREETING="hello world"\nOVERRIDE=first\nFIRST=present\n',
            "src/second.env": "SECOND=present\nOVERRIDE=second\n",
            "src/check.py": "print('synthetic verifier')\n",
        },
        "patch": {"rtl/widget.sv": "REFERENCE_SENTINEL"},
    }


class HarborAdapterTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="harbor adapter ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "synthetic.jsonl"
        self.output = self.root / "export"
        self.enterContext(
            patch.dict(
                config.config,
                {
                    "OSS_SIM_IMAGE": "synthetic-image",
                    "OSS_PNR_IMAGE": "synthetic-image",
                },
            )
        )

    def convert(self, rows=None, **kwargs):
        self.dataset.write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in (rows if rows is not None else [fixture()])
            )
        )
        before = self.dataset.read_bytes()
        result = convert_dataset(self.dataset, self.output, **kwargs)
        self.assertEqual(self.dataset.read_bytes(), before)
        return result

    def verify(self, row, mutate_plan=None):
        task = self.convert([row]).task_dirs[0]
        code, tests = task / "environment/workspace/code", task / "tests"
        plan = tests / PLAN_NAME
        if mutate_plan:
            mutate_plan(plan)
        logs = self.root / "logs"
        result = subprocess.run(
            [
                sys.executable,
                str(tests / "verifier.py"),
                "--plan",
                str(plan),
                "--code-root",
                str(code),
                "--tests-root",
                str(tests),
                "--log-dir",
                str(logs),
            ],
            capture_output=True,
            text=True,
        )
        rewards = json.loads((logs / "reward.json").read_text())
        self.assertEqual(
            set(rewards),
            {"reward"},
            "Harbor's default metric requires one reward field",
        )
        return result, rewards["reward"], logs

    def command_row(self, command):
        row = fixture()
        compose = yaml.safe_load(row["harness"]["docker-compose.yml"])
        compose["services"]["test"]["command"] = command
        row["harness"]["docker-compose.yml"] = yaml.safe_dump(compose)
        return row

    def test_public_context_and_hidden_harness_are_separate(self):
        result = self.convert(workspace_hint=True)
        task = result.task_dirs[0]
        self.assertEqual(result.task_ids, [fixture()["id"]])
        self.assertEqual(
            (task / "environment/workspace/code/docs/spec.md").read_text(),
            "Synthetic specification",
        )
        self.assertFalse((task / "environment/workspace/code/src").exists())
        self.assertTrue((task / "tests/src/check.py").is_file())
        self.assertFalse((task / "tests/docker-compose.yml").exists())
        instruction = (task / "instruction.md").read_text()
        self.assertIn("Workspace layout", instruction)
        self.assertNotIn("first.env", instruction)
        self.assertNotIn("/code/rtl", instruction)
        for path in task.rglob("*"):
            if path.is_file():
                self.assertNotIn("REFERENCE_SENTINEL", path.read_text())
        metadata = json.loads((task / "cvdp-manifest.json").read_text())
        self.assertEqual(metadata["id"], fixture()["id"])
        self.assertEqual(len(metadata["source_sha256"]), 64)

    def test_exec_form_failure_does_not_become_success(self):
        result, reward, logs = self.verify(self.command_row(["sh", "-c", "exit 9"]))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(reward, 0)
        command = json.loads((logs / "commands.jsonl").read_text())
        self.assertEqual(command["argv"], ["sh", "-c", "exit 9"])
        self.assertEqual(command["returncode"], 9)

    def test_relative_harness_and_quoted_env_files_with_inline_precedence(self):
        row = fixture()
        row["harness"]["src/check.py"] = (
            "import os, pathlib\n"
            "assert os.environ['GREETING'] == 'hello world'\n"
            "assert os.environ['FIRST'] == os.environ['SECOND'] == 'present'\n"
            "assert os.environ['OVERRIDE'] == 'inline'\n"
            "assert pathlib.Path.cwd().name == 'rundir'\n"
            "assert pathlib.Path(os.environ['HOME']) == pathlib.Path.cwd()\n"
            "assert pathlib.Path('../rtl/widget.sv').is_file()\n"
        )
        result, reward, logs = self.verify(row)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(reward, 1, result.stdout + result.stderr)
        self.assertTrue((logs / "artifacts/rtl/widget.sv").is_file())
        self.assertFalse((logs / "artifacts/src/check.py").exists())

    def test_string_command_does_not_gain_shell_expansion(self):
        command = "python3 -c 'import sys; assert sys.argv[1] == \"*.sv\"' '*.sv'"
        result, reward, _ = self.verify(self.command_row(command))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(reward, 1, result.stdout + result.stderr)

    def test_standard_mount_variants_and_native_workdir_override(self):
        row = self.command_row(["true"])
        compose = yaml.safe_load(row["harness"]["docker-compose.yml"])
        compose["services"]["test"].update(
            working_dir="/different/absolute/path/",
            volumes=["./src/:/src/:ro", "./rtl/:/code/rtl/:rw"],
        )
        row["harness"]["docker-compose.yml"] = yaml.safe_dump(compose)
        task = self.convert([row]).task_dirs[0]
        plan = json.loads((task / "tests" / PLAN_NAME).read_text())
        self.assertEqual(
            plan["services"][0]["workdir"], "/sandbox/workspace/code/rundir"
        )
        self.assertEqual(
            plan["services"][0]["source_mounts"][0],
            {"source": "./src", "target": "/src", "read_only": True},
        )
        metadata = json.loads((task / "cvdp-manifest.json").read_text())
        self.assertIn(
            "hidden_source_read_only_mount_not_enforced",
            metadata["execution_limitations"],
        )

    def test_service_order_matches_native_sorted_compose(self):
        row = fixture()
        row["harness"]["docker-compose.yml"] = yaml.safe_dump(
            {
                "services": {
                    "z_write": {
                        "image": "__OSS_SIM_IMAGE__",
                        "command": ["sh", "-c", "touch marker"],
                    },
                    "a_require": {
                        "image": "__OSS_SIM_IMAGE__",
                        "command": ["test", "-f", "marker"],
                    },
                }
            },
            sort_keys=False,
        )
        _, reward, logs = self.verify(row)
        self.assertEqual(reward, 0)
        commands = [
            json.loads(line)
            for line in (logs / "commands.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [command["service"] for command in commands], ["a_require", "z_write"]
        )
        self.assertNotEqual(commands[0]["returncode"], 0)
        self.assertEqual(commands[1]["returncode"], 0)

    def test_attached_include_paths_map_to_workspace_and_relative_paths_stay_relative(
        self,
    ):
        row = self.command_row(
            [
                sys.executable,
                "../src/check.py",
                "-I/code/rtl",
                "-y/code/rtl",
                "-I../rtl",
                "+incdir+/code/rtl",
            ]
        )
        row["harness"]["src/check.py"] = (
            "from pathlib import Path\nimport sys\n"
            "assert Path(sys.argv[1][2:], 'widget.sv').is_file()\n"
            "assert Path(sys.argv[2][2:], 'widget.sv').is_file()\n"
            "assert sys.argv[3] == '-I../rtl'\n"
            "assert Path(sys.argv[4].removeprefix('+incdir+'), 'widget.sv').is_file()\n"
        )
        result, reward, _ = self.verify(row)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(reward, 1, result.stdout + result.stderr)

    def test_empty_plan_cannot_leave_positive_reward(self):
        result, reward, _ = self.verify(
            self.command_row(["true"]),
            lambda path: path.write_text('{"version":1,"services":[]}'),
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(reward, 0)

    def test_process_creation_failure_cannot_pass(self):
        result, reward, _ = self.verify(
            self.command_row(["/nonexistent/cvdp-synthetic-command"])
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(reward, 0)

    def test_copilot_output_filenames_do_not_expose_reference_content(self):
        row = fixture()
        row["id"] = "cvdp_copilot_widget"
        row["input"] = {"prompt": row.pop("prompt"), "context": row.pop("context")}
        row["output"] = {"context": {"rtl/new.sv": "REFERENCE_SENTINEL"}}
        task = self.convert([row], workspace_hint=True).task_dirs[0]
        self.assertIn("rtl/new.sv", (task / "instruction.md").read_text())
        self.assertNotIn("REFERENCE_SENTINEL", (task / "instruction.md").read_text())

    def test_selection_skips_unsupported_rows_before_validation(self):
        unsupported = fixture()
        unsupported["id"] = "cvdp_agentic_heavy_other"
        unsupported["context"] = {"repo": "not-opened", "commit": "not-opened"}
        self.assertEqual(
            self.convert([unsupported, fixture()], task_ids={fixture()["id"]}).count, 1
        )

    def test_dotted_names_and_case_collisions(self):
        row = fixture()
        row["id"] = "cvdp_agentic_H.264_widget"
        self.assertEqual(self.convert([row]).task_dirs[0].name, "h.264_widget")
        first, second = fixture(), fixture()
        second["id"] = first["id"].replace("widget", "WIDGET")
        with self.assertRaisesRegex(ValueError, "Duplicate|colliding"):
            self.convert([first, second])

    def test_all_selected_tasks_are_validated_before_writes(self):
        invalid = fixture()
        invalid["id"] = "cvdp_agentic_unsupported"
        invalid["categories"] = ["cid010", "easy"]
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.convert([fixture(), invalid])
        self.assertFalse(self.output.exists())

    def test_reexport_preserves_previous_task(self):
        task = self.convert().task_dirs[0]
        (task / "keep.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.convert()
        self.assertEqual((task / "keep.txt").read_text(), "keep")

    def test_unsupported_shapes_fail_before_writes(self):
        variants = []
        for category in (
            "cid001",
            "cid006",
            "cid008",
            "cid009",
            "cid010",
            "cid011",
            "cid012",
            "cid013",
            "cid014",
        ):
            row = fixture()
            row["categories"] = [category, "easy"]
            variants.append(row)
        for context in (
            {"repo": "synthetic.bundle", "commit": "0" * 40},
            {"src/public.sv": "public"},
            {"../escape": "bad"},
        ):
            row = fixture()
            row["context"] = context
            variants.append(row)
        for fields in (
            {"privileged": True},
            {"image": "unrelated:image", "build": None},
            {"volumes": ["/tmp:/host"]},
            {"volumes": ["src:/src"]},
            {"volumes": ["./src:/src:ro,z"]},
            {"volumes": ["./rundir:/rundir:ro"]},
            {"entrypoint": "sh"},
            {"working_dir": "relative"},
            {"working_dir": "/${HOST_DIR}"},
            {"working_dir": None},
        ):
            row = fixture()
            compose = yaml.safe_load(row["harness"]["docker-compose.yml"])
            compose["services"]["test"].update(fields)
            row["harness"]["docker-compose.yml"] = yaml.safe_dump(compose)
            variants.append(row)
        row = fixture()
        row["harness"]["Dockerfile"] += "RUN echo unsupported\n"
        variants.append(row)
        for index, row in enumerate(variants):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.convert([row])
            self.assertFalse(self.output.exists())

    def test_missing_plan_and_generated_file_collision_fail(self):
        for value in ({"docker-compose.yml": "services: {}"}, {"test.sh": "overwrite"}):
            row = fixture()
            row["harness"].update(value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.convert([row])

    def test_env_values_are_data_not_shell(self):
        self.assertEqual(
            parse_env_file("LITERAL='$(unused)'\n")["LITERAL"], "$(unused)"
        )
        for value in ("MISSING\n", "KEY=${HOST_VARIABLE}\n", 'KEY="unterminated\n'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_env_file(value)


if __name__ == "__main__":
    unittest.main()
