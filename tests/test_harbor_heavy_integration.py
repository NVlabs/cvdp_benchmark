# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline heavy export/CLI/import integration with synthetic local Git data."""

import argparse
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

from src.adapters.harbor import runner
from src.adapters.harbor.cvdp import (
    CODE_ROOT,
    PLAN_NAME,
    convert_dataset,
    convert_task,
    extract_verifier_plan,
    load_dataset_index,
)
from src.argparse_common import add_common_arguments
from src.config_manager import config


class HarborHeavyIntegrationTests(unittest.TestCase):
    def setUp(self):
        if not shutil.which("git", path=os.defpath):
            self.skipTest("git is required")
        temporary = tempfile.TemporaryDirectory(prefix="harbor-heavy-integration-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "synthetic.jsonl"
        self.actual_run = subprocess.run
        self.git_env = {
            "PATH": os.defpath,
            "HOME": str(self.root),
            "LC_ALL": "C",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_AUTHOR_NAME": "Synthetic",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Synthetic",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        }
        self.enterContext(
            patch.dict(
                config.config,
                {
                    "CVDP_HEAVY_REPOS_PATH": None,
                    "OSS_SIM_IMAGE": "synthetic-oss-image",
                    "OSS_PNR_IMAGE": "synthetic-oss-image",
                    "DOCKER_AGENT_MEMORY_LIMIT": None,
                    "DOCKER_HARNESS_MEMORY_LIMIT": None,
                    "DOCKER_TIMEOUT": 600,
                    "DOCKER_TIMEOUT_AGENT": 600,
                    "QUEUE_TIMEOUT": None,
                },
            )
        )
        self.enterContext(
            patch(
                "src.runner_provenance._cached_runner_provenance",
                return_value={
                    "runner_version": "synthetic-test",
                    "runner_commit": "a" * 40,
                    "runner_dirty": False,
                    "runner_provenance": "git",
                    "runner_identity_scope": "report_generation",
                },
            )
        )

    def git(self, repo, *args):
        return self.actual_run(
            ["git", "-C", str(repo), *map(str, args)],
            env=self.git_env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    @staticmethod
    def write(root, name, text):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def heavy_row(self, name="wrapper", *, full_root=False, bundle=False):
        repo = self.root / (f"cvdp_ext_{name}" if full_root else f"cvdp_{name}")
        repo.mkdir()
        self.git(repo, "init", "--template=")
        public = repo if full_root else repo / "external"
        self.write(
            public,
            "src/design.sv" if full_root else "rtl/design.sv",
            "PUBLIC_BASELINE\n__OSS_SIM_IMAGE__\n",
        )
        self.write(public, "docs/tool.md", "public upstream docs")
        if not full_root:
            self.write(repo, "docs/task.md", "public task docs")
            self.write(repo, "src/private.py", "WRAPPER_HIDDEN_SENTINEL")
            self.write(repo, "patches/answer.patch", "WRAPPER_REFERENCE_SENTINEL")
        self.git(repo, "add", "--all")
        self.git(repo, "commit", "-m", "public baseline")
        commit = self.git(repo, "rev-parse", "HEAD")
        self.write(public, "future.txt", "LATER_HEAD_SENTINEL")
        self.git(repo, "add", "--all")
        self.git(repo, "commit", "-m", "later unrelated change")
        source = repo
        if bundle:
            source = repo.with_suffix(".bundle")
            self.git(repo, "bundle", "create", source, "--all")
        row = {
            "id": f"cvdp_agentic_heavy_{name}_0001",
            "categories": ["cid016", "easy"],
            "prompt": "Edit the public repository in /code. Keep public /code/src separate from /src.",
            "context": {"repo": str(source), "commit": commit},
            "harness": {
                "Dockerfile": "FROM __OSS_SIM_IMAGE__\nENV FROM_IMAGE=/code/src HOME=/ignored\nWORKDIR /ignored\nCOPY src/ /src/\n",
                "docker-compose.yml": yaml.safe_dump(
                    {
                        "services": {
                            "check": {
                                "build": ".",
                                "command": [
                                    "python3",
                                    "/src/check.py",
                                    "/code/src/design.sv",
                                    "/rundir/output",
                                ],
                                "env_file": ["./src/check.env"],
                                "working_dir": "/code/ignored",
                                "environment": {
                                    "PUBLIC": "/code/src",
                                    "HIDDEN": "/src",
                                    "SCRATCH": "/rundir",
                                    "HOME": "/ignored",
                                },
                                "volumes": [
                                    "./external:/code",
                                    "./src:/src:ro",
                                    "./rundir:/rundir",
                                ],
                            }
                        }
                    }
                ),
                "src/check.py": "# HARNESS_ONLY_SENTINEL: /code/src /src /rundir\n",
                "src/check.env": 'FROM_FILE="/code/src /src /rundir"\nHOME=/also-ignored\n',
                "support/settings.txt": "configured image __OSS_SIM_IMAGE__",
                "rundir/seed.txt": "hidden scratch seed",
            },
            "patch": {"src/design.sv": "ROW_REFERENCE_SENTINEL"},
            "output": {"context": {"src/design.sv": "ROW_OUTPUT_SENTINEL"}},
        }
        return row, repo, source

    @staticmethod
    def standard_row():
        return {
            "id": "cvdp_agentic_standard_0001",
            "categories": ["cid003", "easy"],
            "prompt": "Edit /code/rtl/design.sv",
            "context": {"rtl/design.sv": "standard starter"},
            "harness": {
                "docker-compose.yml": yaml.safe_dump(
                    {
                        "services": {
                            "check": {
                                "image": "__OSS_SIM_IMAGE__",
                                "command": ["sh", "-c", "exit 0"],
                            }
                        }
                    }
                )
            },
        }

    def write_dataset(self, rows):
        self.dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def convert(self, rows, output="export", **kwargs):
        self.write_dataset(rows)
        original = self.dataset.read_bytes()
        result = convert_dataset(self.dataset, self.root / output, **kwargs)
        self.assertEqual(self.dataset.read_bytes(), original)
        return result

    def args(self, *extra):
        parser = argparse.ArgumentParser()
        add_common_arguments(parser)
        runner.add_harbor_arguments(parser)
        args = parser.parse_args(
            ["-f", str(self.dataset), "-p", str(self.root / "run"), *extra]
        )
        runner.validate_harbor_arguments(parser, args)
        return args

    def run_silently(self, args):
        with redirect_stdout(io.StringIO()):
            return runner.run_harbor(args, str(self.dataset))

    def local_git_only(self, command, **kwargs):
        if Path(command[0]).name != "git":
            raise AssertionError("Only isolated local Git is allowed during conversion")
        return self.actual_run(command, **kwargs)

    def fake_harbor_with_local_git(self, command, **kwargs):
        if Path(command[0]).name == "git":
            return self.actual_run(command, **kwargs)
        if command[-1] == "--version":
            return subprocess.CompletedProcess(
                command, 0, runner.HARBOR_VERSION + "\n", ""
            )
        self.assertEqual(command[-2], "--config")
        job = json.loads(Path(command[-1]).read_text())
        for task in job["tasks"]:
            name = Path(task["path"]).name
            for attempt in range(job["n_attempts"]):
                trial = (
                    Path(job["jobs_dir"])
                    / job["job_name"]
                    / f"{name}__attempt{attempt}"
                )
                trial.mkdir(parents=True)
                (trial / "result.json").write_text(
                    json.dumps(
                        {
                            "id": f"{name}-{attempt}",
                            "task_name": name,
                            "trial_name": trial.name,
                            "task_id": {"path": task["path"]},
                            "config": {"task": task},
                            "verifier_result": {
                                "rewards": {"reward": int(attempt == 0)}
                            },
                            "verifier": None,
                            "exception_info": None,
                            "agent_info": {
                                "name": "synthetic-replay",
                                "version": "test",
                            },
                        }
                    )
                )
        return subprocess.CompletedProcess(command, 0)

    def test_mixed_export_preserves_wrapper_and_full_root_public_layouts(self):
        wrapper, _, _ = self.heavy_row()
        full, _, bundle = self.heavy_row("root", full_root=True, bundle=True)
        result = self.convert([wrapper, full, self.standard_row()], workspace_hint=True)
        self.assertEqual(result.count, 3)
        wrapper_task, full_task, standard_task = result.task_dirs
        wrapper_code = wrapper_task / "environment/workspace/code"
        root_code = full_task / "environment/workspace/code"
        self.assertTrue((wrapper_code / "rtl/design.sv").is_file())
        self.assertTrue((wrapper_code / "docs/task.md").is_file())
        self.assertFalse((wrapper_code / "src").exists())
        self.assertFalse((wrapper_code / ".git").exists())
        self.assertTrue((root_code / "src/design.sv").is_file())
        self.assertEqual(
            self.git(root_code, "rev-parse", "HEAD"), full["context"]["commit"]
        )
        self.assertEqual(
            self.git(root_code, "rev-parse", "--is-shallow-repository"), "true"
        )
        for task, code in ((wrapper_task, wrapper_code), (full_task, root_code)):
            self.assertFalse((code / "future.txt").exists())
            dockerfile = (task / "environment/Dockerfile").read_text()
            self.assertIn("COPY workspace/code/ /code/", dockerfile)
            self.assertNotIn("COPY tests", dockerfile)
            self.assertNotIn("/sandbox/workspace", dockerfile)
            for path in task.rglob("*"):
                if path.is_file():
                    payload = path.read_bytes()
                    for marker in (
                        b"ROW_REFERENCE_SENTINEL",
                        b"ROW_OUTPUT_SENTINEL",
                        b"WRAPPER_HIDDEN_SENTINEL",
                        b"WRAPPER_REFERENCE_SENTINEL",
                    ):
                        self.assertNotIn(marker, payload)
        manifest = json.loads((full_task / "cvdp-manifest.json").read_text())
        self.assertEqual(manifest["workspace_kind"], "heavy")
        self.assertEqual(manifest["repository"]["commit"], full["context"]["commit"])
        self.assertEqual(manifest["repository"]["source_path"], str(bundle))
        self.assertEqual(len(manifest["repository"]["source_sha256"]), 64)
        self.assertIn(CODE_ROOT, (standard_task / "environment/Dockerfile").read_text())
        self.assertEqual(
            json.loads((standard_task / "cvdp-manifest.json").read_text())[
                "workspace_kind"
            ],
            "standard",
        )

    def test_heavy_plan_keeps_literal_paths_and_hidden_harness_separate(self):
        row, _, _ = self.heavy_row(full_root=True)
        task = self.convert([row], workspace_hint=True).task_dirs[0]
        plan = json.loads((task / "tests" / PLAN_NAME).read_text())
        service = plan["services"][0]
        self.assertEqual(
            service["argv"],
            ["python3", "/src/check.py", "/code/src/design.sv", "/rundir/output"],
        )
        self.assertEqual(service["workdir"], "/rundir")
        for key, expected in {
            "PUBLIC": "/code/src",
            "HIDDEN": "/src",
            "SCRATCH": "/rundir",
            "FROM_FILE": "/code/src /src /rundir",
            "FROM_IMAGE": "/code/src",
            "HOME": "/rundir",
            "XDG_CACHE_HOME": "/rundir/.cache",
        }.items():
            self.assertEqual(service["environment"][key], expected)
        self.assertEqual(
            (task / "tests/harness/src/check.py").read_text(),
            row["harness"]["src/check.py"],
        )
        self.assertEqual(
            (task / "tests/harness/rundir/seed.txt").read_text(), "hidden scratch seed"
        )
        self.assertEqual(
            (task / "tests/harness/support/settings.txt").read_text(),
            "configured image synthetic-oss-image",
        )
        self.assertFalse((task / "tests/src").exists())
        code = task / "environment/workspace/code"
        self.assertEqual(
            (code / "src/design.sv").read_text(), "PUBLIC_BASELINE\n__OSS_SIM_IMAGE__\n"
        )
        for path in (task / "environment").rglob("*"):
            if path.is_file():
                self.assertNotIn(b"HARNESS_ONLY_SENTINEL", path.read_bytes())
        self.assertIn(
            "public /code/src separate from /src", (task / "instruction.md").read_text()
        )
        self.assertEqual(plan["workspace_kind"], "heavy")

    def test_converter_never_accesses_reference_fields_even_with_workspace_hint(self):
        row, _, _ = self.heavy_row()

        class PublicFieldsOnly(dict):
            def __getitem__(self, key):
                if key in ("patch", "output"):
                    raise AssertionError("Reference values must never be inspected")
                return super().__getitem__(key)

            def get(self, key, default=None):
                if key in ("patch", "output"):
                    raise AssertionError("Reference values must never be inspected")
                return super().get(key, default)

        task = convert_task(
            PublicFieldsOnly(row),
            self.root / "export",
            "no_commercial",
            workspace_hint=True,
        )
        self.assertTrue((task / "environment/workspace/code/rtl/design.sv").is_file())

    def test_all_selected_repositories_are_preflighted_before_any_export_write(self):
        good, _, _ = self.heavy_row()
        invalid = copy.deepcopy(good)
        invalid["id"] = "cvdp_agentic_heavy_missing_0001"
        invalid["context"]["repo"] = str(self.root / "missing-repository")
        self.write_dataset([good, invalid])
        original = self.dataset.read_bytes()
        destination = self.root / "failed-export"
        with self.assertRaises(ValueError):
            convert_dataset(self.dataset, destination)
        self.assertFalse(destination.exists())
        self.assertEqual(self.dataset.read_bytes(), original)

    def test_remote_network_and_custom_build_rejection_is_atomic(self):
        good, _, _ = self.heavy_row()
        for variant in ("remote", "network", "custom-build", "custom-image"):
            with self.subTest(variant=variant):
                bad = copy.deepcopy(good)
                bad["id"] = f"cvdp_agentic_heavy_{variant}_0001"
                compose = yaml.safe_load(bad["harness"]["docker-compose.yml"])
                if variant == "remote":
                    bad["context"]["repo"] = "https://example.invalid/repository.git"
                elif variant == "network":
                    compose["networks"] = {"private": {"external": True}}
                    compose["services"]["check"]["networks"] = ["private"]
                elif variant == "custom-build":
                    bad["harness"]["Dockerfile"] += "RUN echo custom-build\n"
                else:
                    bad["harness"]["Dockerfile"] = "FROM unrelated-image\n"
                bad["harness"]["docker-compose.yml"] = yaml.safe_dump(compose)
                self.write_dataset([good, bad])
                destination = self.root / ("rejected-" + variant)
                with self.assertRaises(ValueError):
                    convert_dataset(self.dataset, destination)
                self.assertFalse(destination.exists())

    def test_legacy_external_mount_matches_native_replacement_without_exporting_host_files(
        self,
    ):
        from types import SimpleNamespace
        from src.repository import Repository

        row, _, _ = self.heavy_row()
        compose = yaml.safe_load(row["harness"]["docker-compose.yml"])
        mounts = ["./src:/src", "../../external/:/code/external/:ro"]
        compose["services"]["check"]["volumes"] = mounts
        row["harness"]["docker-compose.yml"] = yaml.safe_dump(compose)
        original = copy.deepcopy(row)

        # Exercise the actual native restoration rule as well as the export.
        restored = {}
        native = SimpleNamespace(
            name="synthetic",
            id="1",
            requires_eda_license=False,
            network_name=None,
            write_file=lambda name, text: restored.update({name: text}),
        )
        with redirect_stdout(io.StringIO()):
            Repository.restore_files(
                native, {"docker-compose.yml": row["harness"]["docker-compose.yml"]}
            )
        native_compose = yaml.safe_load(restored["harness/1/docker-compose.yml"])
        self.assertEqual(native_compose["services"]["check"]["volumes"], ["./src:/src"])

        task = self.convert([row]).task_dirs[0]
        code = task / "environment/workspace/code"
        self.assertTrue((code / "rtl/design.sv").is_file())
        self.assertFalse((code / "external").exists())
        self.assertFalse((code / "src").exists())
        self.assertFalse((code / "patches").exists())
        self.assertNotIn(
            "../../external", (task / "environment/Dockerfile").read_text()
        )
        self.assertEqual(row, original)
        plan = json.loads((task / "tests" / PLAN_NAME).read_text())
        self.assertIn(
            {"source": "../../external", "target": "/code/external", "read_only": True},
            plan["services"][0]["source_mounts"],
        )

    def test_legacy_external_mount_is_narrow_and_heavy_only(self):
        row, _, _ = self.heavy_row()
        compose = yaml.safe_load(row["harness"]["docker-compose.yml"])
        for declaration in (
            "../../external:/code/external",
            "../../external/:/code/external/:rw",
            "../../external:/code/external:ro",
        ):
            with self.subTest(declaration=declaration):
                compose["services"]["check"]["volumes"] = [declaration]
                row["harness"]["docker-compose.yml"] = yaml.safe_dump(compose)
                extract_verifier_plan(row["harness"], heavy=True)
                with self.assertRaisesRegex(
                    ValueError, "Unsupported Compose volume mapping"
                ):
                    extract_verifier_plan(row["harness"], heavy=False)
        for declaration in (
            "../../private:/code/external:ro",
            "../../../external:/code/external:ro",
            "../../external:/code/other:ro",
            "../../external:/outside:ro",
            "../../external:/code/external:ro,z",
            "../../external:/code/external:rw:extra",
            "/host/external:/code/external:ro",
            "../../external:/code/external/../src:ro",
        ):
            with self.subTest(declaration=declaration):
                compose["services"]["check"]["volumes"] = [declaration]
                row["harness"]["docker-compose.yml"] = yaml.safe_dump(compose)
                self.write_dataset([row])
                destination = self.root / "rejected-mount"
                with self.assertRaisesRegex(
                    ValueError, "Unsupported Compose volume mapping"
                ):
                    convert_dataset(self.dataset, destination)
                self.assertFalse(destination.exists())

    def test_failed_materialization_does_not_leave_a_valid_looking_task(self):
        row, _, _ = self.heavy_row()
        self.write_dataset([row])
        destination = self.root / "failed-export"
        with patch(
            "src.adapters.harbor.heavy.materialize_repository",
            side_effect=ValueError("source changed after planning"),
        ):
            with self.assertRaisesRegex(ValueError, "source changed"):
                convert_dataset(self.dataset, destination)
        self.assertFalse(
            (destination / "no_commercial/cid016/heavy_wrapper_0001").exists()
        )
        self.assertFalse(list(destination.rglob("task.toml")))

    def test_runner_dry_run_filters_invalid_unselected_rows_and_keeps_heavy_manifest(
        self,
    ):
        good, _, _ = self.heavy_row()
        ignored = copy.deepcopy(good)
        ignored["id"] = "cvdp_agentic_heavy_unselected_0001"
        ignored["context"]["repo"] = "https://example.invalid/never-opened.git"
        self.write_dataset([self.standard_row(), ignored, good])
        args = self.args(
            "--run-with-harbor",
            "--harbor-agent",
            "synthetic",
            "--harbor-dry-run",
            "--id",
            good["id"],
        )
        with patch.object(runner.subprocess, "run", side_effect=self.local_git_only):
            path = self.run_silently(args)
        job = json.loads(path.read_text())
        self.assertEqual(len(job["tasks"]), 1)
        self.assertEqual(Path(job["tasks"][0]["path"]).name, "heavy_wrapper_0001")
        exported = json.loads(
            (Path(args.prefix) / "harbor_tasks/cvdp-export.json").read_text()
        )
        self.assertEqual(exported["selected_ids"], [good["id"]])
        self.assertEqual(
            exported["task_manifests"][0]["repository"]["commit"],
            good["context"]["commit"],
        )
        self.assertFalse((Path(args.prefix) / "report.json").exists())

    def test_runner_and_standalone_report_import_do_not_require_original_repositories(
        self,
    ):
        wrapper, wrapper_repo, _ = self.heavy_row()
        full, full_repo, full_bundle = self.heavy_row(
            "root", full_root=True, bundle=True
        )
        self.write_dataset([wrapper, full, self.standard_row()])
        original = self.dataset.read_bytes()
        args = self.args(
            "--run-with-harbor",
            "--harbor-agent",
            "synthetic",
            "--harbor-n-attempts",
            "2",
        )
        with patch.object(
            runner.subprocess, "run", side_effect=self.fake_harbor_with_local_git
        ):
            report_path = self.run_silently(args)
        report = json.loads(report_path.read_text())
        self.assertEqual(report["metadata"]["n_samples"], 2)
        self.assertEqual(
            set(report["pass_at_k"]["problems"]),
            {wrapper["id"], full["id"], self.standard_row()["id"]},
        )
        self.assertEqual(report["pass_at_k"]["metrics"]["avg_success_probability"], 0.5)
        manifests = report["metadata"]["harbor"]["task_manifests"]
        self.assertEqual(sum("repository" in manifest for manifest in manifests), 2)
        job = json.loads((Path(args.prefix) / "harbor_job.json").read_text())
        shutil.rmtree(wrapper_repo)
        shutil.rmtree(full_repo)
        full_bundle.unlink()
        imported_args = self.args(
            "--harbor-report",
            str(Path(job["jobs_dir"]) / job["job_name"]),
            "--harbor-pass-k",
            "2",
        )
        imported_args.prefix = str(self.root / "imported")
        with (
            patch(
                "src.adapters.harbor.heavy.plan_repository",
                side_effect=AssertionError("Import must not reopen repositories"),
            ),
            patch.object(
                runner.subprocess,
                "run",
                side_effect=AssertionError(
                    "Standalone import must not execute Git or Harbor"
                ),
            ),
        ):
            index = load_dataset_index(self.dataset)
            imported_path = self.run_silently(imported_args)
        self.assertEqual(index["heavy_wrapper_0001"]["workspace_kind"], "heavy")
        self.assertEqual(index["heavy_root_0001"]["category"], "cid016")
        imported = json.loads(imported_path.read_text())
        self.assertEqual(
            imported["pass_at_k"]["metrics"]["avg_success_probability"], 1.0
        )
        self.assertEqual(imported["metadata"]["n_samples"], 2)
        self.assertEqual(self.dataset.read_bytes(), original)
        self.assertEqual(
            len(
                json.loads(
                    (Path(imported_args.prefix) / "harbor_import.json").read_text()
                )["trials"]
            ),
            6,
        )


if __name__ == "__main__":
    unittest.main()
