# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run standard verifier plans; overlapping retries invalidate prior rewards."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import uuid

CODE_ROOT = "/sandbox/workspace/code"
TEST_ROOT = "/tests"
REWARD_ZERO = b'{"reward": 0}\n'
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _directory(path, create=False):
    """Open an absolute directory without following any symlink component."""
    path = Path(os.path.abspath(path))
    descriptor = os.open("/", DIRECTORY_FLAGS)
    try:
        for component in path.parts[1:]:
            if create:
                try:
                    os.mkdir(component, 0o755, dir_fd=descriptor)
                except FileExistsError:
                    pass
            child = os.open(component, DIRECTORY_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


def _remove_entry(parent, name):
    """Remove only this directory entry/tree, never a symlink's target."""
    try:
        metadata = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(metadata.st_mode):
        os.unlink(name, dir_fd=parent)
        return
    child = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
    try:
        with os.scandir(child) as entries:
            names = [entry.name for entry in entries]
        for entry in names:
            _remove_entry(child, entry)
    finally:
        os.close(child)
    os.rmdir(name, dir_fd=parent)


def _atomic_file(directory, name, contents):
    """Publish host-readable grading output without following output symlinks."""
    temporary = f".{name}.{uuid.uuid4().hex}.tmp"
    descriptor = os.open(
        temporary,
        os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory,
    )
    try:
        if contents:
            os.write(descriptor, contents)
        # Harbor reads bind-mounted outputs as the host user, while grading
        # commonly runs as container root. Explicit chmod also handles umask 077.
        os.fchmod(descriptor, 0o644)
        os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    except BaseException:
        os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass
        raise
    return descriptor


def _current_reward(directory, descriptor):
    try:
        current = os.stat("reward.json", dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return False
    original = os.fstat(descriptor)
    return stat.S_ISREG(current.st_mode) and (current.st_dev, current.st_ino) == (
        original.st_dev,
        original.st_ino,
    )


def _map(value, code_root, tests_root):
    return value.replace(CODE_ROOT, str(code_root)).replace(TEST_ROOT, str(tests_root))


def save_artifacts(code_root, artifact_root):
    """Capture agent files before grading; never follow agent-created symlinks."""
    artifact_root.mkdir(parents=True, exist_ok=True)
    for path in code_root.rglob("*"):
        relative = path.relative_to(code_root)
        if any(
            (code_root / parent).is_symlink()
            for parent in (relative, *relative.parents)
        ):
            continue
        if not path.is_file():
            continue
        destination = artifact_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)


def run_verifier(plan_path, code_root, tests_root, log_dir):
    code_root, tests_root, log_dir = (
        Path(os.path.abspath(path)) for path in (code_root, tests_root, log_dir)
    )
    roots = (code_root, tests_root, log_dir)
    if any(
        first == second or first in second.parents or second in first.parents
        for index, first in enumerate(roots)
        for second in roots[index + 1 :]
    ):
        raise ValueError("Code, tests, and verifier logs must have separate roots")
    with _directory(log_dir, create=True) as logs:
        # A retry atomically detaches the earlier reward inode before trying
        # the lock. A late success can then update only its detached file.
        reward = _atomic_file(logs, "reward.json", REWARD_ZERO)
        lock = None
        try:
            lock = os.open(
                ".standard-verifier.lock",
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=logs,
            )
            if not stat.S_ISREG(os.fstat(lock).st_mode):
                raise ValueError("Invalid standard verifier lock")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Standard verification is already running; overlapping retry fails closed"
                ) from None
            plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
            if (
                not isinstance(plan, dict)
                or plan.get("version") != 1
                or not isinstance(plan.get("services"), list)
                or not plan["services"]
            ):
                raise ValueError("Missing or invalid nonempty verifier plan")
            with _directory(code_root), _directory(tests_root):
                # Capture a fresh snapshot only after acquiring the lock.
                # A retry must not retain files deleted since an earlier run.
                _remove_entry(logs, "artifacts")
                save_artifacts(code_root, log_dir / "artifacts")
            # Native CVDP always mounts its hidden harness at /code/src.
            # Install the alias after the agent and before grading.
            harness_source = tests_root / "src"
            harness_source.mkdir(exist_ok=True)
            alias = code_root / "src"
            if alias.is_symlink() or alias.is_file():
                alias.unlink()
            elif alias.exists():
                shutil.rmtree(alias)
            alias.symlink_to(harness_source.resolve(), target_is_directory=True)
            passed = True
            commands = _atomic_file(logs, "commands.jsonl", b"")
            with os.fdopen(commands, "w", encoding="utf-8") as command_log:
                for service in plan["services"]:
                    if not _current_reward(logs, reward):
                        return False
                    argv = service.get("argv")
                    environment = service.get("environment")
                    if (
                        not isinstance(argv, list)
                        or not argv
                        or not all(isinstance(value, str) for value in argv)
                    ):
                        raise ValueError("Verifier argv must be a nonempty string list")
                    if not isinstance(environment, dict) or not all(
                        isinstance(key, str) and isinstance(value, str)
                        for key, value in environment.items()
                    ):
                        raise ValueError(
                            "Verifier environment must contain string keys and values"
                        )
                    if service.get("workdir") != f"{CODE_ROOT}/rundir":
                        raise ValueError(
                            "Verifier workdir must match native /code/rundir"
                        )
                    argv = [_map(value, code_root, tests_root) for value in argv]
                    cwd = code_root / "rundir"
                    cwd.mkdir(parents=True, exist_ok=True)
                    env = os.environ.copy()
                    env.update(
                        {
                            key: _map(value, code_root, tests_root)
                            for key, value in environment.items()
                        }
                    )
                    print(
                        f"Running verifier service {service['name']}: {argv!r}",
                        flush=True,
                    )
                    # Keep the lock in the service if the verifier parent is
                    # killed by a timeout while the service is still running.
                    result = subprocess.run(
                        argv, cwd=cwd, env=env, check=False, pass_fds=(lock,)
                    )
                    command_log.write(
                        json.dumps(
                            {
                                "service": service["name"],
                                "argv": argv,
                                "returncode": result.returncode,
                            }
                        )
                        + "\n"
                    )
                    command_log.flush()
                    passed = passed and result.returncode == 0
            if passed and _current_reward(logs, reward):
                os.pwrite(reward, b"1", REWARD_ZERO.index(b"0"))
                return _current_reward(logs, reward)
            return False
        finally:
            if lock is not None:
                os.close(lock)
            os.close(reward)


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
