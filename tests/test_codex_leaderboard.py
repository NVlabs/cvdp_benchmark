# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks for the Codex leaderboard launcher and completion guards."""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


LAUNCHER_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "run_codex_leaderboard.py"
)
SPEC = importlib.util.spec_from_file_location("cvdp_codex_leaderboard", LAUNCHER_PATH)
launcher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = launcher
SPEC.loader.exec_module(launcher)


class CodexLeaderboardTest(unittest.TestCase):
    """Keep evaluation conventions and offline preview behavior reproducible."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset_dir = self.root / "datasets"
        self.dataset_dir.mkdir()
        self.output = self.root / "new-results"
        for subset in launcher.SUBSETS:
            self.write_dataset(
                [{"id": "synthetic-task"}],
                f"cvdp_{launcher.DATASET_VERSION}_{subset.name}.jsonl",
            )

    def prepare(self, argv=(), additions=None):
        """Prepare an isolated environment without inspecting the operator's home."""
        args = launcher.parse_args(list(argv))
        subsets = launcher.select_subsets(args)
        base = {"PATH": "/bin", "HOME": str(self.root)}
        base.update(additions or {})
        original = base.copy()
        env = launcher.prepare_environment(args, base, self.dataset_dir, subsets)
        self.assertEqual(base, original)
        return args, subsets, env

    def write_dataset(self, rows, name="fixture.jsonl") -> Path:
        path = self.dataset_dir / name
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return path

    def write_reports(self, *, report=None, composite=None, text="report\n") -> Path:
        prefix = self.root / "reports"
        (prefix / "sample_1").mkdir(parents=True, exist_ok=True)
        if report is None:
            report = {
                "test_details": {
                    "passing_tests": [{"test_id": "cvdp_agentic_a_0001"}],
                    "failing_tests": [{"test_id": "cvdp_agentic_b_0001"}],
                },
            }
        if composite is None:
            composite = {
                "metadata": {"n_samples": 1, "k_threshold": 1},
                "samples": [copy.deepcopy(report)],
            }
        (prefix / "sample_1" / "report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )
        (prefix / "composite_report.json").write_text(
            json.dumps(composite), encoding="utf-8"
        )
        (prefix / "composite_report.txt").write_text(text, encoding="utf-8")
        return prefix

    def test_default_matrix_covers_both_leaderboards_without_comprehension(self):
        subsets = launcher.select_subsets(launcher.parse_args([]))
        expected = {
            "nonagentic_code_generation_no_commercial": 302,
            "nonagentic_code_generation_commercial": 187,
            "agentic_code_generation_no_commercial": 92,
            "agentic_code_generation_commercial": 68,
            "agentic_heavy_code_generation_no_commercial": 75,
            "agentic_heavy_code_generation_commercial": 25,
        }
        self.assertEqual({subset.name: subset.count for subset in subsets}, expected)
        self.assertEqual(sum(s.count for s in subsets if not s.heavy), 649)
        self.assertEqual(sum(s.count for s in subsets if s.heavy), 100)
        self.assertEqual(sum(s.commercial for s in subsets), 3)

    def test_table_and_oss_filters_keep_complete_supported_coverage(self):
        cases = [
            (["--table", "limited"], 4, 649),
            (["--table", "heavy"], 2, 100),
            (["--oss-only"], 3, 469),
            (["--table", "limited", "--oss-only"], 2, 394),
            (["--table", "heavy", "--oss-only"], 1, 75),
        ]
        for argv, count, problems in cases:
            with self.subTest(argv=argv):
                subsets = launcher.select_subsets(launcher.parse_args(argv))
                self.assertEqual(len(subsets), count)
                self.assertEqual(sum(subset.count for subset in subsets), problems)
                if "--oss-only" in argv:
                    self.assertFalse(any(subset.commercial for subset in subsets))

    def test_commands_use_single_agent_sample_and_only_required_transform(self):
        args = launcher.parse_args(["--threads", "3", "--commercial-threads", "1"])
        for subset in launcher.select_subsets(args):
            with self.subTest(subset=subset.name):
                command = launcher.build_command(
                    args, subset, self.dataset_dir, self.output
                )

                def value(flag):
                    return command[command.index(flag) + 1]

                self.assertEqual(command[:2], [sys.executable, "run_samples.py"])
                self.assertIn("-l", command)
                self.assertEqual(value("-n"), "1")
                self.assertEqual(value("-k"), "1")
                self.assertEqual(value("-t"), "1" if subset.commercial else "3")
                self.assertEqual(
                    value("-g"),
                    "codex-agent-commercial" if subset.commercial else "codex-agent",
                )
                self.assertEqual(Path(value("-p")), self.output / subset.name)
                self.assertEqual(
                    Path(value("-f")),
                    self.dataset_dir / f"cvdp_v1.1.0_{subset.name}.jsonl",
                )
                self.assertEqual(
                    "--force-agentic" in command,
                    subset.name.startswith("nonagentic_"),
                )
                self.assertNotIn("--force-copilot", command)
                self.assertNotIn("--force-agentic-include-golden", command)
                self.assertNotIn("--force-agentic-include-harness", command)

    def test_environment_sets_model_reasoning_timeout_and_forwards_credentials(self):
        _, _, env = self.prepare(
            additions={
                "OPENAI_API_KEY": "dummy-openai-secret",
                "CVDP_AGENT_ENV": "EXISTING_FLAG",
                "EXISTING_FLAG": "preserved",
            }
        )
        self.assertEqual(env["CVDP_CODEX_MODEL"], "gpt-6-astra")
        self.assertEqual(env["CVDP_CODEX_REASONING_EFFORT"], "xhigh")
        self.assertEqual(env["CVDP_CODEX_AUTH_MODE"], "env")
        self.assertEqual(env["DOCKER_TIMEOUT_AGENT"], "1800")
        self.assertEqual(env["OPENAI_API_KEY"], "dummy-openai-secret")
        forwarded = set(env["CVDP_AGENT_ENV"].split(","))
        self.assertTrue(
            {
                "CVDP_CODEX_MODEL",
                "CVDP_CODEX_REASONING_EFFORT",
                "CVDP_CODEX_AUTH_MODE",
                "OPENAI_API_KEY",
                "EXISTING_FLAG",
            }.issubset(forwarded)
        )
        self.assertEqual(env["EXISTING_FLAG"], "preserved")

    def test_explicit_settings_override_environment_and_preserve_key_precedence(self):
        additions = {
            "CODEX_API_KEY": "preferred-key",
            "OPENAI_API_KEY": "fallback-key",
            "CVDP_CODEX_REASONING_EFFORT": "high",
        }
        _, _, env = self.prepare(additions=additions)
        self.assertEqual(env["CVDP_CODEX_REASONING_EFFORT"], "high")
        _, _, env = self.prepare(
            [
                "--model",
                "operator-selected-model",
                "--reasoning-effort",
                "medium",
                "--timeout",
                "2400",
            ],
            additions,
        )
        self.assertEqual(env["CVDP_CODEX_MODEL"], "operator-selected-model")
        self.assertEqual(env["CVDP_CODEX_REASONING_EFFORT"], "medium")
        self.assertEqual(env["DOCKER_TIMEOUT_AGENT"], "2400")
        self.assertEqual(env["CODEX_API_KEY"], "preferred-key")

    def test_host_auth_isolates_api_keys_and_adds_readonly_auth_mount(self):
        _, _, env = self.prepare(
            ["--auth-mode", "host", "--oss-only"],
            {
                "CODEX_HOME": str(self.root / "operator-codex"),
                "CODEX_API_KEY": "dummy-codex-secret",
                "OPENAI_API_KEY": "dummy-openai-secret",
                "CVDP_AGENT_ENV": "OTHER,CODEX_API_KEY,OPENAI_API_KEY",
                "CVDP_AGENT_MOUNTS": "/data:/data:ro",
            },
        )
        self.assertEqual(env["CVDP_CODEX_AUTH_MODE"], "host")
        self.assertNotIn("CODEX_API_KEY", env)
        self.assertNotIn("OPENAI_API_KEY", env)
        forwarded = set(env["CVDP_AGENT_ENV"].split(","))
        self.assertIn("OTHER", forwarded)
        self.assertNotIn("CODEX_API_KEY", forwarded)
        self.assertNotIn("OPENAI_API_KEY", forwarded)
        mounts = env["CVDP_AGENT_MOUNTS"].split(";")
        self.assertIn("/data:/data:ro", mounts)
        self.assertIn(
            f"{self.root}/operator-codex/auth.json:/host-codex/auth.json:ro", mounts
        )

    def test_switching_to_env_auth_removes_only_reserved_host_login_mount(self):
        _, _, env = self.prepare(
            ["--auth-mode", "env", "--oss-only"],
            {
                "CVDP_CODEX_AUTH_MODE": "host",
                "CODEX_API_KEY": "dummy-api-key",
                "CVDP_AGENT_MOUNTS": (
                    "/data:/data:ro; /old-login.json:/host-codex/auth.json:ro;"
                    "/other-login.json:/host-codex/auth.json;"
                    "/custom:/custom:rw; /tools:/opt/cadence/installs:ro"
                ),
            },
        )
        self.assertEqual(env["CVDP_CODEX_AUTH_MODE"], "env")
        self.assertEqual(
            env["CVDP_AGENT_MOUNTS"],
            "/data:/data:ro;/custom:/custom:rw;/tools:/opt/cadence/installs:ro",
        )
        self.assertEqual(env["CODEX_API_KEY"], "dummy-api-key")

    def test_existing_mount_targets_are_reused_and_explicit_auth_path_is_supported(
        self,
    ):
        mounts = (
            "/credentials.json:/host-codex/auth.json:ro;/tools:/opt/cadence/installs:ro"
        )
        _, _, env = self.prepare(
            ["--auth-mode", "host"],
            {
                "CVDP_AGENT_MOUNTS": mounts,
            },
        )
        self.assertEqual(env["CVDP_AGENT_MOUNTS"], mounts)
        explicit_auth = self.root / "selected-auth.json"
        _, _, env = self.prepare(
            [
                "--auth-mode",
                "host",
                "--host-auth-file",
                str(explicit_auth),
                "--oss-only",
            ]
        )
        self.assertIn(
            f"{explicit_auth}:/host-codex/auth.json:ro",
            env["CVDP_AGENT_MOUNTS"].split(";"),
        )

    def test_default_commercial_environment_uses_image_tools_and_license_settings(self):
        _, subsets, env = self.prepare()

        self.assertTrue(any(subset.commercial for subset in subsets))
        self.assertNotIn("/opt/cadence/installs", env.get("CVDP_AGENT_MOUNTS", ""))
        self.assertNotIn("CDS_LIC_FILE", env)
        self.assertNotIn("LM_LICENSE_FILE", env)

    def test_explicit_commercial_overrides_add_cadence_mount_and_license_variables(
        self,
    ):
        cadence = self.root / "cadence"
        _, _, env = self.prepare(
            ["--cadence-dir", str(cadence)],
            {
                "LM_LICENSE_FILE": "5280@license-host",
            },
        )
        self.assertEqual(env["CDS_LIC_FILE"], "5280@license-host")
        self.assertEqual(env["LM_LICENSE_FILE"], "5280@license-host")
        self.assertTrue(
            {"CDS_LIC_FILE", "LM_LICENSE_FILE"}.issubset(
                set(env["CVDP_AGENT_ENV"].split(","))
            )
        )
        self.assertIn(
            f"{cadence}:/opt/cadence/installs:ro", env["CVDP_AGENT_MOUNTS"].split(";")
        )
        _, _, oss_env = self.prepare(
            ["--oss-only"],
            {
                "LM_LICENSE_FILE": "5280@license-host",
                "CVDP_AGENT_MOUNTS": "/data:/data:ro",
            },
        )
        self.assertEqual(oss_env["CVDP_AGENT_MOUNTS"], "/data:/data:ro")
        self.assertEqual(oss_env["LM_LICENSE_FILE"], "5280@license-host")
        self.assertNotIn("CDS_LIC_FILE", oss_env)
        self.assertNotIn("LM_LICENSE_FILE", oss_env["CVDP_AGENT_ENV"].split(","))

    def test_commercial_runtime_accepts_image_defaults_without_host_tools_or_licenses(
        self,
    ):
        args, subsets, env = self.prepare(additions={"CODEX_API_KEY": "dummy-key"})
        with mock.patch.object(launcher.subprocess, "run") as run:
            run.return_value.returncode = 0

            launcher.validate_runtime(args, env, subsets)

        commands = [call.args[0] for call in run.call_args_list]
        self.assertTrue(commands)
        self.assertTrue(
            all(command[:3] == ["docker", "image", "inspect"] for command in commands)
        )
        self.assertIn(
            ["docker", "image", "inspect", "codex-agent-commercial"], commands
        )
        self.assertIn(
            ["docker", "image", "inspect", "cvdp-cadence-verif:latest"], commands
        )

    def test_commercial_runtime_rejects_a_missing_explicit_cadence_mount(self):
        missing = self.root / "missing-cadence-installs"
        args, subsets, env = self.prepare(
            [
                "--cadence-dir",
                str(missing),
            ],
            {"CODEX_API_KEY": "dummy-key"},
        )
        with mock.patch.object(launcher.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                launcher.validate_runtime(args, env, subsets)

        run.assert_not_called()

    def test_dataset_reader_rejects_count_mismatches_duplicates_and_missing_ids(self):
        good_rows = [{"id": "cvdp_agentic_a_0001"}, {"id": "cvdp_agentic_b_0001"}]
        ids, repos = launcher.read_dataset(self.write_dataset(good_rows), 2)
        self.assertEqual(ids, {row["id"] for row in good_rows})
        self.assertEqual(repos, set())
        cases = [
            (good_rows, 3),
            ([good_rows[0], good_rows[0]], 2),
            ([{}], 1),
            ([{"id": ""}], 1),
        ]
        for rows, count in cases:
            with self.subTest(rows=rows, count=count):
                with self.assertRaises((ValueError, RuntimeError)):
                    launcher.read_dataset(self.write_dataset(rows), count)

    def test_heavy_dataset_requires_repo_and_commit_and_collects_repo_references(self):
        row = {
            "id": "cvdp_agentic_heavy_example_0001",
            "context": {"repo": "example-repo", "commit": "a" * 40},
        }
        filename = "cvdp_v1.1.0_agentic_heavy_code_generation_no_commercial.jsonl"
        ids, repos = launcher.read_dataset(self.write_dataset([row], filename), 1)
        self.assertEqual(ids, {row["id"]})
        self.assertEqual(repos, {"example-repo"})
        for missing in ("repo", "commit"):
            with self.subTest(missing=missing):
                invalid = copy.deepcopy(row)
                del invalid["context"][missing]
                with self.assertRaises((ValueError, RuntimeError)):
                    launcher.read_dataset(self.write_dataset([invalid], filename), 1)

    def test_reports_require_exact_dataset_ids_in_sample_and_composite(self):
        expected = {"cvdp_agentic_a_0001", "cvdp_agentic_b_0001"}
        prefix = self.write_reports()
        launcher.check_reports(prefix, expected)
        for filename in ("sample_1/report.json", "composite_report.json"):
            with self.subTest(filename=filename):
                prefix = self.write_reports()
                path = prefix / filename
                document = json.loads(path.read_text(encoding="utf-8"))
                report = document["samples"][0] if "samples" in document else document
                report["test_details"]["failing_tests"][0]["test_id"] = "wrong-id"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises((ValueError, RuntimeError)):
                    launcher.check_reports(prefix, expected)

    def test_reports_reject_incomplete_samples_wrong_metadata_and_empty_text(self):
        expected = {"cvdp_agentic_a_0001", "cvdp_agentic_b_0001"}
        for field, value in (("n_samples", 5), ("k_threshold", 2)):
            with self.subTest(field=field):
                prefix = self.write_reports()
                path = prefix / "composite_report.json"
                document = json.loads(path.read_text(encoding="utf-8"))
                document["metadata"][field] = value
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises((ValueError, RuntimeError)):
                    launcher.check_reports(prefix, expected)
        prefix = self.write_reports(
            composite={
                "metadata": {"n_samples": 1, "k_threshold": 1},
                "samples": [],
            }
        )
        with self.assertRaises((ValueError, RuntimeError)):
            launcher.check_reports(prefix, expected)
        prefix = self.write_reports(text=" \n")
        with self.assertRaises((ValueError, RuntimeError)):
            launcher.check_reports(prefix, expected)

    def test_reports_allow_multiple_services_but_reject_duplicate_service_results(self):
        report = {
            "test_details": {
                "passing_tests": [{"test_id": "task", "test_index": 0}],
                "failing_tests": [{"test_id": "task", "test_index": 1}],
            }
        }
        launcher.check_reports(self.write_reports(report=report), {"task"})
        for group in ("passing_tests", "failing_tests"):
            with self.subTest(group=group):
                invalid = copy.deepcopy(report)
                invalid["test_details"][group].append(
                    {"test_id": "task", "test_index": 0}
                )
                with self.assertRaisesRegex(ValueError, "duplicate or conflicting"):
                    launcher.check_reports(self.write_reports(report=invalid), {"task"})

    def test_reports_reject_composite_verdict_and_summary_disagreement(self):
        for change in ("verdict", "summary"):
            with self.subTest(change=change):
                prefix = self.write_reports()
                path = prefix / "composite_report.json"
                composite = json.loads(path.read_text())
                sample = composite["samples"][0]
                if change == "verdict":
                    details = sample["test_details"]
                    details["passing_tests"].extend(details["failing_tests"])
                    details["failing_tests"] = []
                else:
                    sample["synthetic_summary"] = {"passed": 2}
                path.write_text(json.dumps(composite))
                with self.assertRaisesRegex(ValueError, "reports disagree"):
                    launcher.check_reports(
                        prefix,
                        {
                            "cvdp_agentic_a_0001",
                            "cvdp_agentic_b_0001",
                        },
                    )

    def test_composite_may_add_difficulty_annotation(self):
        prefix = self.write_reports()
        path = prefix / "composite_report.json"
        composite = json.loads(path.read_text())
        composite["samples"][0]["sample_index"] = 0
        composite["samples"][0]["test_details"]["passing_tests"][0]["difficulty"] = (
            "easy"
        )
        path.write_text(json.dumps(composite))
        launcher.check_reports(prefix, {"cvdp_agentic_a_0001", "cvdp_agentic_b_0001"})

    def test_staging_keeps_transformed_sidecars_outside_readonly_source_directory(self):
        from src.data_transformer import DataTransformer

        subset = launcher.Subset(
            "nonagentic_code_generation_no_commercial", 1, "limited"
        )
        filename = f"cvdp_{launcher.DATASET_VERSION}_{subset.name}.jsonl"
        source = self.write_dataset(
            [
                {
                    "id": "synthetic-task",
                    "input": {
                        "prompt": "Implement a buffer",
                        "context": {"rtl/buffer.sv": ""},
                    },
                    "output": {"context": {"rtl/buffer.sv": "synthetic solution"}},
                    "harness": {"files": {}},
                }
            ],
            filename,
        )
        original = source.read_bytes()
        source.chmod(0o444)
        self.dataset_dir.chmod(0o555)
        self.addCleanup(self.dataset_dir.chmod, 0o755)
        self.addCleanup(source.chmod, 0o644)

        def run(command, **kwargs):
            staged = Path(command[command.index("-f") + 1])
            self.assertEqual(staged, self.output / "inputs" / filename)
            self.assertEqual(staged.read_bytes(), original)
            transformed = DataTransformer().transform_dataset_to_agentic(str(staged))
            self.assertIsNotNone(transformed)
            self.assertEqual(Path(transformed).parent, self.output / "inputs")

        with (
            mock.patch.object(launcher, "SUBSETS", (subset,)),
            mock.patch.object(launcher, "load_environment", return_value={}),
            mock.patch.object(launcher, "validate_runtime"),
            mock.patch.object(launcher.subprocess, "run", side_effect=run),
            mock.patch.object(launcher, "check_reports"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = launcher.main(
                [
                    "--dataset-dir",
                    str(self.dataset_dir),
                    "--output",
                    str(self.output),
                ]
            )
        self.assertEqual(result, 0)
        self.assertEqual(source.read_bytes(), original)
        self.assertFalse(list(self.dataset_dir.glob("*.agentic_transformed.jsonl")))
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o700)
        self.assertEqual((self.output / "inputs").stat().st_mode & 0o777, 0o700)
        self.assertEqual(
            (self.output / "inputs" / filename).stat().st_mode & 0o777, 0o600
        )
        manifest = json.loads((self.output / "input_manifest.json").read_text())
        self.assertEqual(manifest[0]["source_sha256"], launcher.file_sha256(source))
        self.assertEqual(manifest[0]["source_sha256"], manifest[0]["staged_sha256"])
        integrity = json.loads((self.output / "input_integrity.json").read_text())
        self.assertTrue(integrity[0]["unchanged"])

    def test_staging_rejects_source_changes_since_preflight(self):
        source = self.write_dataset([{"id": "before"}])
        hashes = {source.name: launcher.file_sha256(source)}
        source.write_text('{"id": "changed"}\n')
        self.output.mkdir(mode=0o700)
        with self.assertRaisesRegex(ValueError, "changed during preflight"):
            launcher.stage_inputs(self.dataset_dir, self.output, hashes)

    def test_integrity_check_detects_changed_and_missing_source_files(self):
        source = self.write_dataset([{"id": "before"}])
        hashes = {source.name: launcher.file_sha256(source)}
        self.output.mkdir(mode=0o700)
        for missing in (False, True):
            with self.subTest(missing=missing):
                if missing:
                    source.unlink()
                else:
                    source.write_text('{"id": "changed"}\n')
                with self.assertRaisesRegex(ValueError, "integrity changed"):
                    launcher.verify_source_inputs(self.dataset_dir, self.output, hashes)
                integrity = json.loads(
                    (self.output / "input_integrity.json").read_text()
                )
                self.assertFalse(integrity[0]["unchanged"])

    def test_heavy_repo_preflight_rejects_missing_lfs_and_invalid_bundle_files(self):
        repos_path = self.root / "bundles"
        repos_path.mkdir()
        for contents in (
            None,
            "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 100\n",
            "not a git bundle\n",
        ):
            with self.subTest(contents=contents):
                bundle = repos_path / "example.bundle"
                if contents is not None:
                    bundle.write_text(contents, encoding="utf-8")
                with self.assertRaises((ValueError, RuntimeError, OSError)):
                    launcher.validate_heavy_repos({"example"}, repos_path)

    def test_dry_run_prints_commands_without_runtime_checks_files_or_secrets(self):
        output = io.StringIO()
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)
        with (
            mock.patch.object(
                launcher,
                "load_environment",
                return_value={
                    "PATH": "/bin",
                    "HOME": str(self.root),
                    "CODEX_API_KEY": "dummy-secret-never-print",
                },
            ),
            mock.patch.object(launcher, "read_dataset", return_value=({"id"}, set())),
            mock.patch.object(launcher, "validate_runtime") as runtime,
            mock.patch.object(launcher.subprocess, "run") as run,
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            result = launcher.main(
                [
                    "--dry-run",
                    "--dataset-dir",
                    str(self.dataset_dir),
                    "--output",
                    str(self.output),
                ]
            )
        self.assertEqual(result, 0)
        runtime.assert_not_called()
        run.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertNotIn("dummy-secret-never-print", output.getvalue())
        self.assertEqual(output.getvalue().count("run_samples.py"), 6)

    def test_real_mode_preflights_all_subsets_then_runs_and_checks_each_sequentially(
        self,
    ):
        events = []
        output = io.StringIO()
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)

        def read(path, count):
            events.append(("read", path.name))
            repos = {"heavy-example"} if "_heavy_" in path.name else set()
            return {str(count)}, repos

        def run(command, **kwargs):
            self.assertTrue(kwargs["check"])
            self.assertEqual(kwargs["cwd"], launcher.REPO_ROOT)
            self.assertEqual(kwargs["env"]["CODEX_API_KEY"], "dummy-secret-never-save")
            prefix = Path(command[command.index("-p") + 1])
            subset = next(s for s in launcher.SUBSETS if s.name == prefix.name)
            staged = Path(command[command.index("-f") + 1])
            self.assertEqual(staged.parent, self.output / "inputs")
            if subset.heavy:
                self.assertEqual(
                    kwargs["env"]["CVDP_HEAVY_REPOS_PATH"],
                    str(
                        self.dataset_dir
                        / "cvdp_v1.1.0_agentic_heavy_code_generation_public"
                    ),
                )
            forwarded = set(kwargs["env"]["CVDP_AGENT_ENV"].split(","))
            self.assertEqual("CDS_LIC_FILE" in forwarded, subset.commercial)
            self.assertEqual("LM_LICENSE_FILE" in forwarded, subset.commercial)
            self.assertNotIn(
                "/opt/cadence/installs",
                kwargs["env"].get("CVDP_AGENT_MOUNTS", ""),
            )
            events.append(("run", prefix.name))

        def check(prefix, ids):
            events.append(("check", prefix.name))
            expected_count = next(
                s.count for s in launcher.SUBSETS if s.name == prefix.name
            )
            self.assertEqual(ids, {str(expected_count)})

        with (
            mock.patch.object(
                launcher,
                "load_environment",
                return_value={
                    "PATH": "/bin",
                    "HOME": str(self.root),
                    "CODEX_API_KEY": "dummy-secret-never-save",
                    "UNRELATED_SECRET": "another-secret-never-save",
                },
            ),
            mock.patch.object(launcher, "read_dataset", side_effect=read),
            mock.patch.object(launcher, "validate_heavy_repos") as heavy,
            mock.patch.object(launcher, "validate_runtime") as runtime,
            mock.patch.object(launcher.subprocess, "run", side_effect=run) as runner,
            mock.patch.object(launcher, "check_reports", side_effect=check) as reports,
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            result = launcher.main(
                [
                    "--dataset-dir",
                    str(self.dataset_dir),
                    "--output",
                    str(self.output),
                ]
            )
        self.assertEqual(result, 0)
        runtime.assert_called_once()
        heavy.assert_called_once()
        self.assertEqual(runner.call_count, 6)
        self.assertEqual(reports.call_count, 6)
        self.assertEqual(
            [event[0] for event in events], ["read"] * 6 + ["run", "check"] * 6
        )
        self.assertEqual(
            [name for event, name in events if event == "run"],
            [subset.name for subset in launcher.SUBSETS],
        )
        settings_text = (self.output / "run_settings.json").read_text(encoding="utf-8")
        settings = json.loads(settings_text)
        self.assertEqual(settings["model"], "gpt-6-astra")
        self.assertEqual(settings["reasoning_effort"], "xhigh")
        self.assertEqual(settings["n_samples"], 1)
        self.assertEqual(settings["k_threshold"], 1)
        self.assertEqual(
            settings["subsets"], [subset.name for subset in launcher.SUBSETS]
        )
        for secret in ("dummy-secret-never-save", "another-secret-never-save"):
            self.assertNotIn(secret, settings_text)
            self.assertNotIn(secret, output.getvalue())
        self.assertNotIn("CODEX_API_KEY", settings)

    def test_partial_report_stops_launching_further_subsets(self):
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)
        with (
            mock.patch.object(launcher, "load_environment", return_value={}),
            mock.patch.object(launcher, "read_dataset", return_value=({"id"}, set())),
            mock.patch.object(launcher, "validate_runtime"),
            mock.patch.object(launcher.subprocess, "run") as run,
            mock.patch.object(
                launcher, "check_reports", side_effect=ValueError("incomplete report")
            ) as reports,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result = launcher.main(
                [
                    "--dataset-dir",
                    str(self.dataset_dir),
                    "--output",
                    str(self.output),
                ]
            )
        self.assertEqual(result, 1)
        run.assert_called_once()
        reports.assert_called_once()
        integrity = json.loads((self.output / "input_integrity.json").read_text())
        self.assertTrue(all(item["unchanged"] for item in integrity))

    def test_existing_output_is_rejected_before_any_evaluation(self):
        self.output.mkdir()
        marker = self.output / "existing-result.txt"
        marker.write_text("preserve", encoding="utf-8")
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)
        with (
            mock.patch.object(launcher, "load_environment", return_value={}),
            mock.patch.object(launcher, "read_dataset", return_value=({"id"}, set())),
            mock.patch.object(launcher, "validate_runtime") as runtime,
            mock.patch.object(launcher.subprocess, "run") as run,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                result = launcher.main(
                    [
                        "--dry-run",
                        "--dataset-dir",
                        str(self.dataset_dir),
                        "--output",
                        str(self.output),
                    ]
                )
            except SystemExit as error:
                result = error.code
        self.assertNotEqual(result, 0)
        runtime.assert_not_called()
        run.assert_not_called()
        self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_output_inside_dataset_is_rejected_including_symlink_alias(self):
        alias = self.root / "dataset-alias"
        alias.symlink_to(self.dataset_dir, target_is_directory=True)
        before = {path.name: path.read_bytes() for path in self.dataset_dir.iterdir()}
        for output in (
            self.dataset_dir,
            self.dataset_dir / "results",
            alias / "results",
        ):
            for dry_run in (False, True):
                with (
                    self.subTest(output=output, dry_run=dry_run),
                    mock.patch.object(launcher, "load_environment", return_value={}),
                    mock.patch.object(launcher, "read_dataset") as read,
                    mock.patch.object(launcher, "validate_runtime") as runtime,
                    mock.patch.object(launcher.subprocess, "run") as run,
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()) as errors,
                ):
                    argv = [
                        "--dataset-dir",
                        str(self.dataset_dir),
                        "--output",
                        str(output),
                    ]
                    if dry_run:
                        argv.append("--dry-run")
                    self.assertEqual(launcher.main(argv), 1)
                    self.assertIn(
                        "outside the source dataset directory", errors.getvalue()
                    )
                    read.assert_not_called()
                    runtime.assert_not_called()
                    run.assert_not_called()
        self.assertEqual(
            {path.name: path.read_bytes() for path in self.dataset_dir.iterdir()},
            before,
        )


if __name__ == "__main__":
    unittest.main()
