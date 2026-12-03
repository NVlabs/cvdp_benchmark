# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared isolation and Docker preflight for opt-in synthetic checks."""

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def clean_environment(root):
    home = root / "home"
    home.mkdir(exist_ok=True)
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHON_DOTENV_DISABLED": "1",
        "DOCKER_BUILDKIT": "1",
    }


def benchmark_command(*arguments):
    # Older supported python-dotenv versions ignore PYTHON_DOTENV_DISABLED.
    # Disable that loader too, before importing the production entrypoint.
    # ConfigManager's separate loader sees only the fresh working directory.
    return [
        sys.executable,
        "-c",
        "import dotenv,runpy,sys; dotenv.load_dotenv=lambda *a,**k: False; "
        "from pathlib import Path; sys.argv=sys.argv[1:]; "
        "sys.path.insert(0,str(Path(sys.argv[0]).parent)); "
        "runpy.run_path(sys.argv[0],run_name='__main__')",
        str(REPO_ROOT / "run_benchmark.py"),
        *map(str, arguments),
    ]


def inspect_image(image, environment):
    result = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(
            f"Local Docker image {image!r} is unavailable. Build or pull it first; "
            f"the smoke uses the default local daemon without host credentials/contexts.\n{result.stderr}"
        )
    versions = {}
    for name, command in (
        ("docker", ["docker", "--version"]),
        ("compose", ["docker", "compose", "version"]),
    ):
        versions[name] = subprocess.run(
            command,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    return {"image": image, "image_id": result.stdout.strip(), **versions}


def run_logged(command, root, environment, log_name, timeout=300, check=True):
    with (root / log_name).open("x") as log:
        process = subprocess.Popen(
            command,
            cwd=root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            status = process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            # The shell may exit before a descendant which ignores SIGTERM.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            log.flush()
            print(
                (root / log_name).read_text(errors="replace")[-12000:], file=sys.stderr
            )
            raise
    if check and status:
        print((root / log_name).read_text(errors="replace")[-12000:], file=sys.stderr)
        raise RuntimeError(f"Command exited {status}; inspect {root / log_name}")
    return status


def write_summary(root, summary):
    (root / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")


def cleanup_terminal_project(compose, project, environment):
    """Attempt Compose cleanup, then require the exact project's one-offs gone."""
    command = [
        "docker",
        "compose",
        "-f",
        str(compose),
        "-p",
        project,
        "down",
        "--remove-orphans",
        "--timeout",
        "1",
    ]
    try:
        result = subprocess.run(
            command, env=environment, capture_output=True, text=True, timeout=30
        )
        if result.returncode:
            print(
                f"Compose cleanup failed for {project}: {result.stderr}",
                file=sys.stderr,
            )
    except subprocess.TimeoutExpired:
        print(
            f"Compose cleanup timed out for {project}; checking owned containers",
            file=sys.stderr,
        )
    deadline = time.monotonic() + 15
    while True:
        remaining = subprocess.run(
            [
                "docker",
                "ps",
                "-aq",
                "--filter",
                f"label=com.docker.compose.project={project}",
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.split()
        if not remaining:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Synthetic project {project} still has containers: {remaining}"
            )
        result = subprocess.run(
            ["docker", "rm", "-f", *remaining],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            print(result.stderr, file=sys.stderr)
        time.sleep(0.1)


def cleanup_benchmark_resources(prefix, environment):
    """Remove only resources named by this fresh synthetic run's artifacts."""
    projects = set()
    networks = set()
    for script in prefix.glob("*/harness/*/run_docker*.sh"):
        projects.update(
            re.findall(r" -p ([a-z0-9][a-z0-9_-]+) run ", script.read_text())
        )
    for compose in prefix.glob("*/harness/*/docker-compose.yml"):
        try:
            definition = yaml.safe_load(compose.read_text())
        except (OSError, yaml.YAMLError):
            continue  # An interrupted writer may leave a partial artifact.
        if not isinstance(definition, dict) or not isinstance(
            definition.get("networks"), dict
        ):
            continue
        for network in definition["networks"].values():
            name = network.get("name", "") if isinstance(network, dict) else ""
            if name.startswith("cvdp-bridge-synthetic-"):
                networks.add(name)
    for path in (prefix / "harbor_jobs").glob("*/*/config.json"):
        try:
            trial = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(trial, dict):
            continue
        name = trial.get("trial_name", "")
        if name == path.parent.name and re.fullmatch(
            r"smoke_(pass|fail|timeout)__[A-Za-z0-9]+", name
        ):
            projects.add(name.lower().replace(".", "-"))
    for project in sorted(projects):
        for kind, listing, removal in (
            ("containers", ["docker", "ps", "-aq"], ["docker", "rm", "-f"]),
            (
                "networks",
                ["docker", "network", "ls", "-q"],
                ["docker", "network", "rm"],
            ),
        ):
            result = subprocess.run(
                listing + ["--filter", f"label=com.docker.compose.project={project}"],
                env=environment,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            identifiers = result.stdout.split()
            if identifiers:
                print(
                    f"Cleaning {len(identifiers)} synthetic {kind} for {project}",
                    file=sys.stderr,
                )
                subprocess.run(
                    removal + identifiers, env=environment, check=True, timeout=30
                )
    for network in sorted(networks):
        exists = subprocess.run(
            ["docker", "network", "inspect", network],
            env=environment,
            capture_output=True,
            timeout=30,
        )
        if exists.returncode == 0:
            subprocess.run(
                ["docker", "network", "rm", network],
                env=environment,
                check=True,
                timeout=30,
            )


def run_benchmark_logged(command, root, prefix, environment, log_name, timeout=300):
    try:
        return run_logged(command, root, environment, log_name, timeout)
    except BaseException:
        # Killing the client process group alone does not stop Docker containers.
        try:
            cleanup_benchmark_resources(prefix, environment)
        except Exception as cleanup_error:
            print(
                f"Synthetic resource cleanup failed: {cleanup_error}", file=sys.stderr
            )
        raise
