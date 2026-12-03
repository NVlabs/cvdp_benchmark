# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contract tests for the Codex Docker agent entrypoint."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import tomllib
import unittest
from unittest import mock


AGENT_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "codex-agent" / "agent.py"
)
SPEC = importlib.util.spec_from_file_location("cvdp_codex_agent", AGENT_PATH)
agent = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent)


def config_overrides(command: list[str]) -> dict:
    """Decode CLI configuration overrides without depending on their order."""
    settings = {}
    for index, argument in enumerate(command):
        if argument in {"-c", "--config"}:
            key, value = command[index + 1].split("=", 1)
            settings[key] = tomllib.loads(f"value = {value}")["value"]
    return settings


class CodexAgentTest(unittest.TestCase):
    """Exercise task, authentication, and subprocess behavior without Codex."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.host_home = root / "host-codex"
        self.host_home.mkdir()
        self.host_auth = self.host_home / "auth.json"
        self.prompt_file = self.workspace / "prompt.json"
        self.prompt_file.write_text(
            json.dumps({"prompt": "Fix the counter in rtl/counter.sv."}),
            encoding="utf-8",
        )
        for name, value in (
            ("WORKSPACE", self.workspace),
            ("HOST_AUTH_FILE", self.host_auth),
            ("RUNTIME_ROOT", root),
        ):
            patcher = mock.patch.object(agent, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_agent(self, env=None, *, callback=None, returncode=0):
        """Run main with isolated environment and captured adapter diagnostics."""
        if env is None:
            env = {"CODEX_API_KEY": "dummy-codex-key"}
        output = io.StringIO()

        def invoke(command, **kwargs):
            if callback is not None:
                callback(command, **kwargs)
            return subprocess.CompletedProcess(command, returncode)

        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(agent.subprocess, "run", side_effect=invoke) as run,
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            original_env = dict(os.environ)
            result = agent.main()
            self.assertEqual(dict(os.environ), original_env)
        return result, run, output.getvalue()

    def test_task_is_sent_on_stdin_with_benchmark_execution_defaults(self):
        prompt = "Fix `counter`; preserve $state.\nUse the Unicode name π."
        self.prompt_file.write_text(
            json.dumps({"prompt": prompt, "metadata": {"ignored": True}}),
            encoding="utf-8",
        )

        result, run, _ = self.run_agent()

        self.assertEqual(result, 0)
        run.assert_called_once()
        command = run.call_args.args[0]
        kwargs = run.call_args.kwargs
        self.assertEqual(command[:2], ["codex", "exec"])
        self.assertIn("-", command)
        self.assertNotIn(prompt, command)
        self.assertIn("--dangerously-bypass-approvals-and-sandbox", command)
        self.assertIn("--skip-git-repo-check", command)
        self.assertIn("--ephemeral", command)
        self.assertEqual(command[command.index("--color") + 1], "never")
        self.assertEqual(Path(kwargs["cwd"]), self.workspace)
        self.assertTrue(kwargs["text"])
        self.assertTrue(kwargs["input"].startswith(agent.BENCHMARK_WORKSPACE_RULES))
        self.assertTrue(kwargs["input"].endswith(prompt))
        self.assertFalse(kwargs.get("capture_output", False))
        self.assertIsNone(kwargs.get("stdout"))
        self.assertIsNone(kwargs.get("stderr"))
        self.assertFalse(kwargs.get("shell", False))
        settings = config_overrides(command)
        self.assertEqual(settings["web_search"], "disabled")
        self.assertEqual(settings["history.persistence"], "none")
        self.assertIs(settings["analytics.enabled"], False)
        self.assertNotIn("model_reasoning_effort", settings)
        self.assertNotIn("-m", command)
        self.assertNotIn("--model", command)

    def test_prompt_must_be_an_object_with_a_nonblank_string(self):
        invalid_prompts = [
            None,
            [],
            "a task",
            {},
            {"prompt": None},
            {"prompt": 4},
            {"prompt": ""},
            {"prompt": " \t\n"},
        ]
        for document in invalid_prompts:
            with self.subTest(document=document):
                self.prompt_file.write_text(json.dumps(document), encoding="utf-8")
                result, run, _ = self.run_agent()
                self.assertEqual(result, 1)
                run.assert_not_called()

    def test_missing_or_malformed_prompt_reports_failure(self):
        self.prompt_file.unlink()
        result, run, _ = self.run_agent()
        self.assertEqual(result, 1)
        run.assert_not_called()
        self.prompt_file.write_text("{malformed JSON", encoding="utf-8")
        result, run, _ = self.run_agent()
        self.assertEqual(result, 1)
        run.assert_not_called()

    def test_workspace_rules_can_be_disabled_explicitly(self):
        prompt = json.loads(self.prompt_file.read_text(encoding="utf-8"))["prompt"]
        for value in ("0", "false", "NO", "off"):
            with self.subTest(value=value):
                result, run, _ = self.run_agent(
                    {
                        "CODEX_API_KEY": "dummy-codex-key",
                        "CVDP_CODEX_INCLUDE_WORKSPACE_RULES": value,
                    }
                )
                self.assertEqual(result, 0)
                self.assertEqual(run.call_args.kwargs["input"], prompt)

    def test_existing_workspace_rules_are_not_duplicated(self):
        prompt = agent.BENCHMARK_WORKSPACE_RULES + "\nFix the counter."
        self.prompt_file.write_text(json.dumps({"prompt": prompt}), encoding="utf-8")

        result, run, _ = self.run_agent()

        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.kwargs["input"], prompt)

    def test_invalid_workspace_rules_setting_prevents_execution(self):
        result, run, _ = self.run_agent(
            {
                "CODEX_API_KEY": "dummy-codex-key",
                "CVDP_CODEX_INCLUDE_WORKSPACE_RULES": "sometimes",
            }
        )
        self.assertEqual(result, 1)
        run.assert_not_called()

    def test_api_key_precedence_and_fallback_do_not_expose_credentials(self):
        cases = [
            ({"CODEX_API_KEY": "dummy-codex-secret"}, "dummy-codex-secret"),
            ({"OPENAI_API_KEY": "dummy-openai-secret"}, "dummy-openai-secret"),
            (
                {"CODEX_API_KEY": "", "OPENAI_API_KEY": "dummy-openai-secret"},
                "dummy-openai-secret",
            ),
            (
                {
                    "CODEX_API_KEY": "dummy-codex-secret",
                    "OPENAI_API_KEY": "dummy-openai-secret",
                },
                "dummy-codex-secret",
            ),
        ]
        for env, expected in cases:
            with self.subTest(env_names=list(env)):
                result, run, output = self.run_agent(env)
                self.assertEqual(result, 0)
                self.assertEqual(run.call_args.kwargs["env"]["CODEX_API_KEY"], expected)
                for secret in filter(None, env.values()):
                    self.assertNotIn(secret, output)
                    self.assertNotIn(secret, str(run.call_args.args[0]))
                    self.assertNotIn(secret, run.call_args.kwargs["input"])

    def test_missing_api_credentials_and_unknown_auth_modes_prevent_execution(self):
        cases = [
            {},
            {"CODEX_API_KEY": "", "OPENAI_API_KEY": ""},
            {"CODEX_API_KEY": "dummy-key", "CVDP_CODEX_AUTH_MODE": "oauth"},
        ]
        for env in cases:
            with self.subTest(env_names=list(env)):
                result, run, _ = self.run_agent(env)
                self.assertEqual(result, 1)
                run.assert_not_called()

    def test_host_auth_copies_only_credentials_and_preserves_the_original(self):
        original = '{"tokens": {"access_token": "dummy-host-secret"}}\n'
        self.host_auth.write_text(original, encoding="utf-8")
        self.host_auth.chmod(0o640)
        (self.host_home / "config.toml").write_text(
            'model = "unwanted-host-model"\n', encoding="utf-8"
        )
        (self.host_home / "unrelated-secret").write_text("private", encoding="utf-8")
        runtime_homes = []

        def inspect(command, **kwargs):
            child_env = kwargs["env"]
            runtime_home = Path(child_env["HOME"])
            runtime_homes.append(runtime_home)
            codex_home = Path(child_env["CODEX_HOME"])
            copied_auth = codex_home / "auth.json"
            self.assertEqual(codex_home, runtime_home / ".codex")
            self.assertEqual(copied_auth.read_text(encoding="utf-8"), original)
            self.assertEqual(stat.S_IMODE(copied_auth.stat().st_mode), 0o600)
            self.assertFalse((codex_home / "config.toml").exists())
            self.assertFalse((codex_home / "unrelated-secret").exists())
            self.assertEqual(
                config_overrides(command)["cli_auth_credentials_store"], "file"
            )
            copied_auth.write_text("refreshed by the CLI", encoding="utf-8")

        result, _, output = self.run_agent(
            {"CVDP_CODEX_AUTH_MODE": "host"}, callback=inspect
        )

        self.assertEqual(result, 0)
        self.assertEqual(self.host_auth.read_text(encoding="utf-8"), original)
        self.assertEqual(stat.S_IMODE(self.host_auth.stat().st_mode), 0o640)
        self.assertNotIn("dummy-host-secret", output)
        self.assertTrue(runtime_homes)
        self.assertTrue(all(not home.exists() for home in runtime_homes))

    def test_host_auth_requires_credentials_and_rejects_api_key_conflicts(self):
        result, run, _ = self.run_agent({"CVDP_CODEX_AUTH_MODE": "host"})
        self.assertEqual(result, 1)
        run.assert_not_called()
        self.host_auth.write_text('{"tokens": {}}', encoding="utf-8")
        for key_name in ("CODEX_API_KEY", "OPENAI_API_KEY"):
            with self.subTest(key_name=key_name):
                result, run, output = self.run_agent(
                    {
                        "CVDP_CODEX_AUTH_MODE": "host",
                        key_name: "conflicting-secret",
                    }
                )
                self.assertEqual(result, 1)
                run.assert_not_called()
                self.assertNotIn("conflicting-secret", output)

    def test_runtime_home_is_private_isolated_fresh_and_cleaned_up(self):
        homes = []

        def inspect(command, **kwargs):
            child_env = kwargs["env"]
            home = Path(child_env["HOME"])
            homes.append(home)
            self.assertTrue(home.is_dir())
            self.assertFalse(home.is_relative_to(self.workspace))
            self.assertEqual(stat.S_IMODE(home.stat().st_mode), 0o700)
            self.assertEqual(Path(child_env["CODEX_HOME"]), home / ".codex")
            self.assertTrue(Path(child_env["XDG_CACHE_HOME"]).is_relative_to(home))

        for _ in range(2):
            result, _, _ = self.run_agent(
                {
                    "CODEX_API_KEY": "dummy-codex-key",
                    "HOME": str(self.workspace / "old-home"),
                    "CODEX_HOME": str(self.workspace / "old-codex-home"),
                    "XDG_CACHE_HOME": str(self.workspace / "old-cache"),
                },
                callback=inspect,
            )
            self.assertEqual(result, 0)
        self.assertEqual(len(set(homes)), 2)
        self.assertTrue(all(not home.exists() for home in homes))

    def test_model_and_reasoning_overrides_are_forwarded_as_literal_values(self):
        model = "operator-selected-model"
        reasoning = 'operator-value"\\with\ncharacters'
        result, run, _ = self.run_agent(
            {
                "CODEX_API_KEY": "dummy-codex-key",
                "CVDP_CODEX_MODEL": model,
                "CVDP_CODEX_REASONING_EFFORT": reasoning,
            }
        )

        self.assertEqual(result, 0)
        command = run.call_args.args[0]
        model_flag = "--model" if "--model" in command else "-m"
        self.assertEqual(command[command.index(model_flag) + 1], model)
        self.assertEqual(config_overrides(command)["model_reasoning_effort"], reasoning)

    def test_cli_exit_codes_and_signal_failures_are_propagated(self):
        for returncode, expected in ((7, 7), (130, 130), (-9, 137), (-15, 143)):
            with self.subTest(returncode=returncode):
                result, run, _ = self.run_agent(returncode=returncode)
                self.assertEqual(result, expected)
                run.assert_called_once()
                self.assertFalse(Path(run.call_args.kwargs["env"]["HOME"]).exists())

    def test_cli_launch_errors_report_failure_and_clean_up_runtime_home(self):
        homes = []
        for error in (FileNotFoundError("codex missing"), OSError("cannot execute")):
            with self.subTest(error=type(error).__name__):

                def fail(command, **kwargs):
                    homes.append(Path(kwargs["env"]["HOME"]))
                    raise error

                result, run, _ = self.run_agent(callback=fail)
                self.assertEqual(result, 1)
                run.assert_called_once()
        self.assertTrue(all(not home.exists() for home in homes))


if __name__ == "__main__":
    unittest.main()
