# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in synthetic native Docker checks; no models or benchmark inputs."""

import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import uuid

if __package__:
    from .smoke_support import (
        REPO_ROOT,
        benchmark_command,
        clean_environment,
        cleanup_terminal_project,
        inspect_image,
        run_logged,
        run_benchmark_logged,
        write_summary,
    )
else:
    from smoke_support import (
        REPO_ROOT,
        benchmark_command,
        clean_environment,
        cleanup_terminal_project,
        inspect_image,
        run_logged,
        run_benchmark_logged,
        write_summary,
    )

if __package__:
    from .verify_harbor_live import synthetic_rows
else:
    from verify_harbor_live import synthetic_rows


def terminal_checks(root, image, environment):
    # Import only after main has installed the isolated environment and cwd.
    # python-dotenv 1.0.x searches from the source file and ignores the disable
    # environment variable; cover these in-process imports as well.
    import dotenv

    dotenv.load_dotenv = lambda *args, **kwargs: False
    from src.config_manager import config
    from src.dataset_processor import AgenticProcessor
    from src.repository import AgenticRepository, Repository

    results = []
    for cls in (Repository, AgenticRepository, AgenticProcessor):
        for mode, blocked in (
            ("auto", False),
            ("always", False),
            ("never", False),
            ("always", True),
        ):
            case = (
                root / f"terminal-{cls.__name__}-{mode}{'-blocked' if blocked else ''}"
            )
            workspace = case / "workspace"
            workspace.mkdir(parents=True)
            project = f"cvdpsmoke{uuid.uuid4().hex}_probe"
            compose = case / "docker-compose-agent.yml"
            probe = (
                "import json,os,sys; from pathlib import Path; "
                "t=[os.isatty(i) for i in range(3)]; "
                "print('PROBE:'+json.dumps(t),flush=True); "
                "Path('/code/workspace/candidate.txt').write_text('synthetic edit'); "
                "sys.exit(17 if t[1] else 41)"
            )
            if blocked:
                # Some daemon versions return EOF on detached PTY input. Keep the
                # timeout/cleanup test deterministic in that case too.
                probe = probe.replace(
                    "sys.exit(",
                    "sys.stdin.read(1); __import__('time').sleep(60); sys.exit(",
                )
            compose.write_text(
                json.dumps(
                    {
                        "services": {
                            "agent": {
                                "image": image,
                                "pull_policy": "never",
                                "network_mode": "none",
                                "volumes": [f"{workspace}:/code/workspace"],
                                "command": ["python3", "-c", probe],
                            }
                        }
                    }
                )
            )
            owner = cls.__new__(cls)
            owner.id = project
            owner.network_name = None
            config.config.update(CVDP_AGENT_TTY=mode, DOCKER_AGENT_MEMORY_LIMIT="512m")
            owner.create_agent_script(str(compose), project_name=project)
            try:
                try:
                    status = run_logged(
                        ["bash", str(case / "run_docker_agent.sh")],
                        case,
                        environment,
                        "agent.log",
                        timeout=10 if blocked else 60,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    if not blocked:
                        raise
                    status = None
                else:
                    assert not blocked, (
                        "PTY input unexpectedly returned without host input"
                    )
                output = (case / "agent.log").read_text()
                probe_line = next(
                    (
                        line[6:]
                        for line in output.splitlines()
                        if line.startswith("PROBE:")
                    ),
                    None,
                )
                assert probe_line is not None, output
                tty = json.loads(probe_line)
                assert tty[1:] == [mode == "always"] * 2, output
                assert status == (
                    None if blocked else 17 if mode == "always" else 41
                ), output
                assert (workspace / "candidate.txt").read_text() == "synthetic edit"
                results.append(
                    {
                        "generator": cls.__name__,
                        "mode": mode,
                        "isatty": tty,
                        "status": status,
                        "timed_out": blocked,
                    }
                )
            finally:
                cleanup_terminal_project(compose, project, environment)
    return results


def main():
    if not __debug__:
        raise RuntimeError("Run smoke checks without Python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--image", required=True, help="Already built local OSS simulator image"
    )
    args = parser.parse_args()
    root = args.output_dir.resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        parser.error("--output-dir must be a fresh directory")
    root.mkdir(parents=True, exist_ok=True)
    environment = clean_environment(root)
    environment.update(
        OSS_SIM_IMAGE=args.image,
        DOCKER_TIMEOUT="15",
        DOCKER_HARNESS_MEMORY_LIMIT="512m",
    )
    # Neither ConfigManager nor python-dotenv may discover the caller's .env.
    os.environ.clear()
    os.environ.update(environment)
    os.chdir(root)
    sys.path.insert(0, str(REPO_ROOT))
    # The native runner mounts cwd/src/llm_lib as /pysubj. Supply only public
    # tracked Python support files in this isolated cwd; never copy .env files.
    support = root / "src/llm_lib"
    support.mkdir(parents=True)
    support_names = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--", "src/llm_lib/*.py"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout.splitlines()
    assert support_names, (
        "Run from a Git checkout containing the public support modules"
    )
    for name in support_names:
        source = REPO_ROOT / name
        target = support / source.relative_to(REPO_ROOT / "src/llm_lib")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    compile_dir = root / "compile-check"
    compile_dir.mkdir()
    shutil.copyfile(REPO_ROOT / "examples/agent/agent.py", compile_dir / "agent.py")
    summary = inspect_image(args.image, environment)
    run_logged(
        [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{support}:/support:ro",
            "-v",
            f"{compile_dir}:/example:ro",
            args.image,
            "python3",
            "-c",
            "from pathlib import Path; files=list(Path('/support').rglob('*.py'))+list(Path('/example').glob('*.py')); "
            "[compile(p.read_bytes(),str(p),'exec') for p in files]; print('Compiled',len(files),'public modules')",
        ],
        root,
        environment,
        "container-python.log",
        timeout=60,
    )
    compiled = len(support_names) + 1
    assert (
        f"Compiled {compiled} public modules"
        in (root / "container-python.log").read_text()
    )
    summary["container_python_compiled_files"] = compiled
    summary["terminal_checks"] = terminal_checks(root, args.image, environment)
    rows = list(synthetic_rows())
    run_id = uuid.uuid4().hex
    for index, row in enumerate(rows, 1):
        row["id"] += f"_{run_id}_{index:04d}"
        row["patch"] = {}
    dataset = root / "synthetic.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    prefix = root / "run"
    run_benchmark_logged(
        benchmark_command(
            "-f",
            dataset,
            "-p",
            prefix,
            "--no-patch",
            "--threads",
            "2",
            "--queue-timeout",
            "120",
        ),
        root,
        prefix,
        environment,
        "run.log",
        timeout=180,
    )
    report = json.loads((prefix / "report.json").read_text())
    raw = json.loads((prefix / "raw_result.json").read_text())
    expected = dict(zip((row["id"] for row in rows), (0, 9, 124)))
    assert set(raw) == set(expected), raw
    for identifier, status in expected.items():
        assert len(raw[identifier]["tests"]) == 1, raw[identifier]
        assert raw[identifier]["tests"][0]["result"] == status, raw[identifier]
    assert report["cid003"]["easy"]["Passed Problems"] == 1, report
    assert report["cid003"]["easy"]["Failed Problems"] == 2, report
    summary.update(expected_statuses=expected, verified=True, threads=2)
    write_summary(root, summary)
    print(f"Native synthetic verification completed. Artifacts: {root}")


if __name__ == "__main__":
    main()
