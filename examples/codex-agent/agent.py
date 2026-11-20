#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Codex CLI against the mounted CVDP workspace."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


WORKSPACE = Path("/code")
HOST_AUTH_FILE = Path("/host-codex/auth.json")
RUNTIME_ROOT = Path("/opt/cvdp-runtime")

BENCHMARK_WORKSPACE_RULES = """Benchmark workspace rules:
- Work inside /code and use the task prompt plus repository files to infer the required deliverables.
- Modify only project files needed for the task. The benchmark does not provide additional expected solution paths beyond the task and repository content.
- Do not modify benchmark infrastructure or generated artifacts, including prompt.json, Docker compose files, run scripts, hidden/reference solution files, run directories, generated logs, or cache directories.
- Do not alter benchmark harness infrastructure or generated output to force a passing score. If the task asks for RTL, verification code, documentation, assertions, or testbench work, make those changes in normal project files.
"""


def _read_task(workspace: Path) -> str:
    """Require a nonempty task string in the runner's prompt file."""
    with (workspace / "prompt.json").open(encoding="utf-8") as prompt_file:
        data = json.load(prompt_file)
    task = data.get("prompt") if isinstance(data, dict) else None
    if not isinstance(task, str) or not task.strip():
        raise ValueError("prompt.json must contain a nonempty 'prompt' string")
    return task


def _resolve_auth_mode(env: dict[str, str]) -> str:
    """Validate an explicit authentication path without logging credentials."""
    mode = env.get("CVDP_CODEX_AUTH_MODE", "env").strip().lower()
    if mode not in {"env", "host"}:
        raise ValueError("CVDP_CODEX_AUTH_MODE must be 'env' or 'host'")

    has_api_key = bool(env.get("CODEX_API_KEY") or env.get("OPENAI_API_KEY"))
    if mode == "env" and not has_api_key:
        raise ValueError(
            "API authentication requires CODEX_API_KEY or OPENAI_API_KEY; "
            "forward it with CVDP_AGENT_ENV"
        )
    if mode == "host" and has_api_key:
        raise ValueError(
            "Host authentication conflicts with CODEX_API_KEY or "
            "OPENAI_API_KEY; unset both for a host-login run"
        )
    return mode


def _prepare_runtime_env(
    env: dict[str, str], runtime_home: Path, auth_mode: str
) -> None:
    """Isolate writable CLI state for the arbitrary UID used by the runner."""
    codex_home = runtime_home / ".codex"
    cache_home = runtime_home / ".cache"
    codex_home.mkdir(mode=0o700)
    cache_home.mkdir(mode=0o700)
    env["HOME"] = str(runtime_home)
    env["CODEX_HOME"] = str(codex_home)
    env["XDG_CACHE_HOME"] = str(cache_home)

    if auth_mode == "env":
        env["CODEX_API_KEY"] = (
            env.get("CODEX_API_KEY") or env["OPENAI_API_KEY"]
        )
        return

    # Copy only credentials, never the host's config, hooks, or session data.
    # The source stays read-only; Codex may refresh the temporary copy.
    auth_copy = codex_home / "auth.json"
    try:
        with HOST_AUTH_FILE.open("rb") as source:
            descriptor = os.open(
                auth_copy, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            with os.fdopen(descriptor, "wb") as destination:
                shutil.copyfileobj(source, destination)
        auth_copy.chmod(0o600)
    except OSError as exc:
        raise ValueError(
            "Host authentication requires a readable auth.json mounted at "
            "/host-codex/auth.json through CVDP_AGENT_MOUNTS"
        ) from exc


def _apply_workspace_rules(task: str, env: dict[str, str]) -> str:
    """Add the same benchmark contract used by the Claude adapter."""
    setting = env.get("CVDP_CODEX_INCLUDE_WORKSPACE_RULES", "1").strip().lower()
    if setting in {"0", "false", "no", "off"}:
        return task
    if setting not in {"", "1", "true", "yes", "on"}:
        raise ValueError(
            "CVDP_CODEX_INCLUDE_WORKSPACE_RULES must be a boolean "
            "(1/0, true/false, yes/no, or on/off)"
        )
    if task.lstrip().startswith("Benchmark workspace rules:"):
        return task
    return f"{BENCHMARK_WORKSPACE_RULES}\nTask:\n{task}"


def _build_command(env: dict[str, str]) -> list[str]:
    """Build a noninteractive invocation; the Docker runner provides isolation."""
    command = [
        "codex", "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--ephemeral",
        "--color", "never",
        "-c", 'cli_auth_credentials_store="file"',
        "-c", 'web_search="disabled"',
        "-c", 'history.persistence="none"',
        "-c", "analytics.enabled=false",
    ]
    model = env.get("CVDP_CODEX_MODEL")
    if model:
        command.extend(["--model", model])
    effort = env.get("CVDP_CODEX_REASONING_EFFORT")
    if effort:
        # Quote the TOML string without involving a shell; let Codex validate
        # the effort levels supported by the installed version and model.
        command.extend([
            "-c", "model_reasoning_effort=" + json.dumps(effort, ensure_ascii=False)
        ])
    command.append("-")
    return command


def main() -> int:
    """Run one task and return the CLI's status for the benchmark metadata."""
    try:
        task = _read_task(WORKSPACE)
        env = os.environ.copy()
        auth_mode = _resolve_auth_mode(env)
        task = _apply_workspace_rules(task, env)
        command = _build_command(env)

        # Image USER is overridden by the benchmark's host UID:GID. A fresh
        # directory also prevents interactive host settings leaking into runs.
        # Codex refuses to install shell helper aliases below the system temp
        # directory. The image supplies a sticky, writable parent; mkdtemp
        # keeps each invocation's credentials and state private (0700).
        with tempfile.TemporaryDirectory(prefix="cvdp-codex-", dir=RUNTIME_ROOT) as tmp:
            _prepare_runtime_env(env, Path(tmp), auth_mode)
            print(f"Starting Codex agent (authentication: {auth_mode})", flush=True)
            print(f"Task length: {len(task)} characters", flush=True)
            result = subprocess.run(
                command,
                input=task,
                text=True,
                env=env,
                cwd=WORKSPACE,
                check=False,
            )
            # Python uses negative return codes for signals; expose the usual
            # shell status to Docker, consistent with the runner's diagnostics.
            return (
                result.returncode if result.returncode >= 0
                else 128 - result.returncode
            )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
