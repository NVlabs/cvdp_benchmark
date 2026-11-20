# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a validated CVDP verifier plan without implicit shell evaluation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

CODE_ROOT = "/sandbox/workspace/code"
TEST_ROOT = "/tests"


def _map(value, code_root, tests_root):
    return value.replace(CODE_ROOT, str(code_root)).replace(TEST_ROOT, str(tests_root))


def save_artifacts(code_root, artifact_root):
    """Capture agent files before grading; never follow agent-created symlinks."""
    artifact_root.mkdir(parents=True, exist_ok=True)
    for path in code_root.rglob("*"):
        relative = path.relative_to(code_root)
        if any((code_root / parent).is_symlink() for parent in (relative, *relative.parents)):
            continue
        if not path.is_file():
            continue
        destination = artifact_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)


def run_verifier(plan_path, code_root, tests_root, log_dir):
    code_root, tests_root, log_dir = Path(code_root), Path(tests_root), Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    reward_path = log_dir / "reward.json"
    # Clear stale rewards even when validation or process creation fails.
    reward_path.write_text('{"reward": 0}\n', encoding="utf-8")
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if plan.get("version") != 1 or not isinstance(plan.get("services"), list) or not plan["services"]:
        raise ValueError("Missing or invalid nonempty verifier plan")
    save_artifacts(code_root, log_dir / "artifacts")
    # Native CVDP always mounts its hidden harness at /code/src. Supply the
    # corresponding alias after the agent finishes, including for ../src paths.
    harness_source = tests_root / "src"
    harness_source.mkdir(exist_ok=True)
    alias = code_root / "src"
    if alias.is_symlink() or alias.is_file():
        alias.unlink()
    elif alias.exists():
        shutil.rmtree(alias)
    alias.symlink_to(harness_source.resolve(), target_is_directory=True)
    passed = True
    with (log_dir / "commands.jsonl").open("w", encoding="utf-8") as command_log:
        for service in plan["services"]:
            argv = service.get("argv")
            environment = service.get("environment")
            if not isinstance(argv, list) or not argv or not all(isinstance(value, str) for value in argv):
                raise ValueError("Verifier argv must be a nonempty string list")
            if not isinstance(environment, dict) or not all(isinstance(key, str) and isinstance(value, str) for key, value in environment.items()):
                raise ValueError("Verifier environment must contain string keys and values")
            if service.get("workdir") != f"{CODE_ROOT}/rundir":
                raise ValueError("Verifier workdir must match native /code/rundir")
            argv = [_map(value, code_root, tests_root) for value in argv]
            cwd = code_root / "rundir"
            cwd.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.update({key: _map(value, code_root, tests_root) for key, value in environment.items()})
            print(f"Running verifier service {service['name']}: {argv!r}", flush=True)
            result = subprocess.run(argv, cwd=cwd, env=env, check=False)
            command_log.write(json.dumps({"service": service["name"], "argv": argv, "returncode": result.returncode}) + "\n")
            command_log.flush()
            passed = passed and result.returncode == 0
    # Harbor's default Mean metric requires exactly one reward field.
    reward_path.write_text(json.dumps({"reward": int(passed)}) + "\n", encoding="utf-8")
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="/tests/.harbor_verifier_plan.json")
    parser.add_argument("--code-root", default=CODE_ROOT)
    parser.add_argument("--tests-root", default=TEST_ROOT)
    parser.add_argument("--log-dir", default="/logs/verifier")
    args = parser.parse_args()
    run_verifier(args.plan, args.code_root, args.tests_root, args.log_dir)


if __name__ == "__main__":
    main()
