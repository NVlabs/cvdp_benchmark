# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in model-backed Harbor smoke using only a synthetic RTL task.

Credentials must already be configured for the selected Harbor agent. A live
run makes model requests and installs the agent in disposable Docker containers.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "cvdp_agentic_smoke_agent"
TESTBENCH = """module tb;
reg [3:0] a, b;
wire [4:0] sum;
smoke_adder dut(.a(a), .b(b), .sum(sum));
integer i, j;
initial begin
  for (i = 0; i < 16; i = i + 1) begin
    for (j = 0; j < 16; j = j + 1) begin
      a = i; b = j; #1;
      if (sum !== (i + j)) $fatal(1, "Incorrect unsigned sum");
    end
  end
  $display("All 256 input pairs passed");
  $finish;
end
endmodule
"""
CHECK = """from pathlib import Path
import subprocess
assert Path('/code/rtl/smoke_adder.sv').is_file(), 'Agent did not create the RTL file'
subprocess.run(['iverilog', '-g2012', '-s', 'tb', '-o', 'smoke.vvp',
                '/code/rtl/smoke_adder.sv', '../src/tb.sv'], check=True)
subprocess.run(['vvp', 'smoke.vvp'], check=True)
"""


def synthetic_row():
    return {
        "id": TASK_ID,
        "categories": ["cid003", "easy"],
        "prompt": "Create rtl/smoke_adder.sv in the supplied code workspace. Implement a "
        "combinational SystemVerilog module smoke_adder with unsigned 4-bit inputs "
        "a and b and a 5-bit output sum containing their full unsigned sum. "
        "Only create this file; no dependencies are needed.",
        "context": {
            "docs/spec.md": "A combinational unsigned adder. The output must retain the carry bit.\n"
        },
        "harness": {
            "docker-compose.yml": json.dumps(
                {
                    "services": {
                        "check": {
                            "image": "__OSS_SIM_IMAGE__",
                            "command": ["python3", "../src/check.py"],
                        }
                    }
                }
            ),
            "src/check.py": CHECK,
            "src/tb.sv": TESTBENCH,
        },
    }


def verify_reports(prefix):
    trials = json.loads((prefix / "harbor_import.json").read_text())["trials"]
    assert len(trials) == 2 and all(trial["task_id"] == TASK_ID for trial in trials)
    assert len({trial["identity"] for trial in trials}) == 2
    for trial in trials:
        result = trial["trial_result"]
        assert not result.get("exception_info"), result.get("exception_info")
        assert not trial["failed"] and result["verifier_result"]["rewards"] == {
            "reward": 1
        }
        agent_info = result.get("agent_info") or {}
        assert agent_info.get("name") not in (None, "nop", "oracle"), (
            "Missing model-backed agent identity"
        )
        artifact = Path(trial["trial_dir"]) / "verifier/artifacts/rtl/smoke_adder.sv"
        assert artifact.is_file() and artifact.stat().st_size > 0, artifact
        commands = [
            json.loads(line)
            for line in (Path(trial["trial_dir"]) / "verifier/commands.jsonl")
            .read_text()
            .splitlines()
        ]
        assert len(commands) == 1 and commands[0]["returncode"] == 0, commands
    report = json.loads((prefix / "composite_report.json").read_text())
    assert (
        report["metadata"]["n_samples"] == 2 and report["metadata"]["k_threshold"] == 2
    )
    assert report["pass_at_k"]["problems"][TASK_ID]["pass_probability"] == 1.0
    return {
        "verified": True,
        "trials": 2,
        "task_id": TASK_ID,
        "pass_k": 2,
        "agent_info": trials[0]["trial_result"]["agent_info"],
        "verification": "Agent-created RTL passed all 256 input pairs in each attempt",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--harbor-executable")
    parser.add_argument("--agent", default="claude-code")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--agent-version", help="Optional version passed to Harbor's installed agent"
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.agent in ("nop", "oracle"):
        parser.error("This smoke requires an agent that makes model requests")
    root = args.output_dir.resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        parser.error("--output-dir must be a fresh directory")
    root.mkdir(parents=True, exist_ok=True)
    dataset = root / "synthetic.jsonl"
    dataset.write_text(json.dumps(synthetic_row()) + "\n")
    prefix = root / "run"
    command = [
        sys.executable,
        str(REPO_ROOT / "run_benchmark.py"),
        "-f",
        str(dataset),
        "-p",
        str(prefix),
        "--run-with-harbor",
        "--harbor-agent",
        args.agent,
        "--harbor-model",
        args.model,
        "--harbor-workspace-hint",
        "--harbor-n-attempts",
        "2",
        "--harbor-pass-k",
        "2",
        "--harbor-n-concurrent",
        "1",
    ]
    if args.harbor_executable:
        command += ["--harbor-executable", args.harbor_executable]
    if args.agent_version:
        command += ["--harbor-agent-kwarg", "version=" + json.dumps(args.agent_version)]
    if args.prepare_only:
        command.append("--harbor-dry-run")
    environment = os.environ.copy()
    environment.update(
        DOCKER_TIMEOUT="30",
        DOCKER_TIMEOUT_AGENT="300",
        DOCKER_AGENT_MEMORY_LIMIT="2g",
        DOCKER_HARNESS_MEMORY_LIMIT="2g",
        OSS_SIM_IMAGE="nvidia/cvdp-sim:v1.0.0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    with (root / "run.log").open("x") as log:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(
            f"Benchmark exited {result.returncode}; inspect {root / 'run.log'}"
        )
    if args.prepare_only:
        print(
            f"Prepared synthetic RTL task, two attempts: {prefix / 'harbor_job.json'}"
        )
        return
    summary = verify_reports(prefix)
    (root / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Model-backed Harbor verification passed: two independently generated RTL files. Artifacts: {root}"
    )


if __name__ == "__main__":
    main()
