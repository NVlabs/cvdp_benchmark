# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in synthetic Harbor/Docker smoke test; no model APIs or benchmark data."""

import argparse
from collections import Counter
import json
from pathlib import Path


if __package__:
    from .smoke_support import (
        benchmark_command,
        clean_environment,
        inspect_image,
        run_logged,
        run_benchmark_logged,
        write_summary,
    )
else:
    from smoke_support import (
        benchmark_command,
        clean_environment,
        inspect_image,
        run_logged,
        run_benchmark_logged,
        write_summary,
    )


EXPECTED = {
    "cvdp_agentic_smoke_pass": 1.0,
    "cvdp_agentic_smoke_fail": 0.0,
    "cvdp_agentic_smoke_timeout": 0.0,
}
CHECK = """import os
import subprocess
import sys
import cocotb
import pytest
from pathlib import Path

assert os.environ["QUOTED"] == 'quoted "value" with spaces'
assert os.environ["SHARED"] == "inline"
assert os.environ["SECOND"] == "present"
assert Path.cwd() == Path("/code/rundir")
assert Path(os.environ["HOME"]) == Path.cwd()
assert Path("../src/check.py").is_file()
assert Path("../docs/public.txt").read_text() == "Synthetic public context."
limits = [Path("/sys/fs/cgroup/memory.max"),
          Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")]
limit = next(path for path in limits if path.is_file()).read_text().strip()
assert int(limit) == 512 * 1024 * 1024, limit
subprocess.run(["iverilog", "-g2012", "-I/code/rtl", "-o", "smoke.vvp",
                "/code/rtl/smoke.sv"], check=True)
subprocess.run(["vvp", "smoke.vvp"], check=True)
print("Environment, workspace paths, and actual 512 MiB memory cap verified.")
print("EDA Python packages available through", sys.executable)
"""


def synthetic_rows():
    for name, command in (
        ("pass", ["python3", "../src/check.py"]),
        ("fail", ["sh", "-c", "exit 9"]),
        ("timeout", ["python3", "-c", "import time; time.sleep(60)"]),
    ):
        service = {
            "image": "__OSS_SIM_IMAGE__",
            "command": command,
            "env_file": ["first.env", "second.env"],
            "environment": {"SHARED": "inline"},
        }
        yield {
            "id": f"cvdp_agentic_smoke_{name}",
            "categories": ["cid003", "easy"],
            "prompt": "Synthetic infrastructure check. No edits are required.",
            "context": {
                "docs/public.txt": "Synthetic public context.",
                "rtl/smoke_defs.vh": "`define SMOKE_CONSTANT 7\n",
                "rtl/smoke.sv": '`include "smoke_defs.vh"\nmodule smoke; initial begin\n'
                "if (`SMOKE_CONSTANT != 7) $fatal(1);\n$finish;\nend endmodule\n",
            },
            "harness": {
                "docker-compose.yml": json.dumps({"services": {"check": service}}),
                "first.env": "QUOTED='quoted \"value\" with spaces'\nSHARED=first\n",
                "second.env": "SECOND=present\nSHARED=second\n",
                "src/check.py": CHECK,
            },
        }


def verify_reports(prefix):
    imported = json.loads((prefix / "harbor_import.json").read_text())
    trials = imported["trials"]
    assert Counter(trial["task_id"] for trial in trials) == Counter(
        {key: 2 for key in EXPECTED}
    )
    assert len({(trial["identity_kind"], trial["identity"]) for trial in trials}) == 6
    report = json.loads((prefix / "composite_report.json").read_text())
    assert report["metadata"]["n_samples"] == 2
    assert report["metadata"]["k_threshold"] == 2
    problems = report["pass_at_k"]["problems"]
    assert set(problems) == set(EXPECTED)
    for task_id, probability in EXPECTED.items():
        assert problems[task_id]["pass_probability"] == probability, problems[task_id]
        assert len(problems[task_id]["sample_results"]) == 2
    for trial in trials:
        result = trial["trial_result"]
        exception = result.get("exception_info")
        if trial["task_id"].endswith("timeout"):
            if exception:
                assert exception["exception_type"] == "VerifierTimeoutError", result
            else:
                # Harbor may finish its internal retry while the first timed
                # out service still holds the verifier lock. Require explicit
                # overlap rejection and zero reward, not just any failure.
                assert result["verifier_result"]["rewards"] == {"reward": 0}, result
                output = (
                    Path(trial["trial_dir"]) / "verifier/test-stdout.txt"
                ).read_text()
                assert "overlapping retry fails closed" in output, output
        else:
            assert not exception, result
            assert (
                result["verifier_result"]["rewards"]["reward"]
                == EXPECTED[trial["task_id"]]
            )
            commands = [
                json.loads(line)
                for line in (Path(trial["trial_dir"]) / "verifier" / "commands.jsonl")
                .read_text()
                .splitlines()
            ]
            assert len(commands) == 1, commands
            expected_status = 0 if trial["task_id"].endswith("pass") else 9
            assert commands[0]["returncode"] == expected_status, commands
    return {
        "trials": len(trials),
        "attempts_per_task": 2,
        "pass_k": 2,
        "expected_probabilities": EXPECTED,
        "verified": True,
        "observations": sorted(
            [
                {
                    "task_id": trial["task_id"],
                    "identity_kind": trial["identity_kind"],
                    "identity": trial["identity"],
                    "rewards": (trial["trial_result"].get("verifier_result") or {}).get(
                        "rewards"
                    ),
                    "exception_type": (
                        trial["trial_result"].get("exception_info") or {}
                    ).get("exception_type"),
                }
                for trial in trials
            ],
            key=lambda item: (item["task_id"], item["identity_kind"], item["identity"]),
        ),
        "sample_results": {
            key: value["sample_results"] for key, value in problems.items()
        },
    }


def main():
    if not __debug__:
        raise RuntimeError("Run smoke checks without Python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh directory retaining all artifacts",
    )
    parser.add_argument(
        "--harbor-executable",
        help="Pinned Harbor CLI in a separate environment; default uses uvx",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Export and validate config without Harbor or Docker",
    )
    parser.add_argument(
        "--image",
        default="nvidia/cvdp-sim:v1.0.0",
        help="Already built local OSS simulator image",
    )
    args = parser.parse_args()
    root = args.output_dir.resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        parser.error("--output-dir must be a fresh directory")
    root.mkdir(parents=True, exist_ok=True)
    dataset = root / "synthetic.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in synthetic_rows()))
    prefix = root / "run"
    command = benchmark_command(
        "-f",
        str(dataset),
        "-p",
        str(prefix),
        "--run-with-harbor",
        "--harbor-agent",
        "nop",
        "--harbor-n-attempts",
        "2",
        "--harbor-pass-k",
        "2",
        "--harbor-n-concurrent",
        "1",
    )
    if args.harbor_executable:
        command += ["--harbor-executable", args.harbor_executable]
    if args.prepare_only:
        command.append("--harbor-dry-run")
    environment = clean_environment(root)
    environment.update(
        DOCKER_TIMEOUT="15",
        DOCKER_TIMEOUT_AGENT="30",
        DOCKER_AGENT_MEMORY_LIMIT="512m",
        DOCKER_HARNESS_MEMORY_LIMIT="512m",
        OSS_SIM_IMAGE=args.image,
        PYTHONDONTWRITEBYTECODE="1",
    )
    image_info = {} if args.prepare_only else inspect_image(args.image, environment)
    run_benchmark_logged(command, root, prefix, environment, "run.log", timeout=600)
    job = json.loads((prefix / "harbor_job.json").read_text())
    assert len(job["tasks"]) == 3 and job["datasets"] == [], job
    if args.prepare_only:
        print(
            f"Prepared three synthetic tasks, two attempts each: {prefix / 'harbor_job.json'}"
        )
        return
    summary = verify_reports(prefix)
    job_dir = Path(job["jobs_dir"]) / job["job_name"]
    reimport = root / "reimport"
    run_logged(
        benchmark_command(
            "-f",
            dataset,
            "-p",
            reimport,
            "--harbor-report",
            job_dir,
            "--harbor-pass-k",
            "2",
        ),
        root,
        environment,
        "reimport.log",
    )
    assert verify_reports(reimport) == summary
    summary.update(
        image_info, standalone_reimport=True, harbor_executable=args.harbor_executable
    )
    write_summary(root, summary)
    print(
        f"Live Harbor verification passed: six trials, including failures and timeouts. Artifacts: {root}"
    )


if __name__ == "__main__":
    main()
