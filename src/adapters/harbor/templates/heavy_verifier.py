# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grade heavy workspaces without replacing their project source directories.

Each invocation resets verifier scratch, while services in that invocation
share it. Overlapping Harbor retries fail immediately and invalidate the older
invocation's reward. The service inherits the grading lock so killing only its
verifier parent cannot permit another invocation to reset active scratch.
"""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import uuid

CODE_ROOT = "/code"
TEST_ROOT = "/tests"
SRC_ROOT = "/src"
RUNDIR_ROOT = "/rundir"
REWARD_ZERO = b'{"reward": 0}\n'
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
ROOT_PATTERN = re.compile(
    r"(?:(?<![\w./-])|(?<=-[A-Za-z]))/(code|tests|src|rundir)(?=/|[^\w.-]|$)"
)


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


def _copy_tree(source, destination, *, artifacts=False):
    """Copy regular files using directory FDs; preserve trusted harness links."""
    with os.scandir(source) as entries:
        names = sorted(entry.name for entry in entries)
    for name in names:
        if artifacts and name == ".git":
            continue
        metadata = os.stat(name, dir_fd=source, follow_symlinks=False)
        if stat.S_ISDIR(metadata.st_mode):
            source_child = os.open(name, DIRECTORY_FLAGS, dir_fd=source)
            try:
                os.mkdir(name, 0o755, dir_fd=destination)
                destination_child = os.open(name, DIRECTORY_FLAGS, dir_fd=destination)
                try:
                    _copy_tree(source_child, destination_child, artifacts=artifacts)
                finally:
                    os.close(destination_child)
            finally:
                os.close(source_child)
        elif stat.S_ISREG(metadata.st_mode):
            source_file = os.open(
                name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=source
            )
            with os.fdopen(source_file, "rb") as incoming:
                if not stat.S_ISREG(os.fstat(incoming.fileno()).st_mode):
                    raise ValueError("Verifier input changed to a nonregular file")
                destination_file = os.open(
                    name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=destination,
                )
                with os.fdopen(destination_file, "wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
                    os.fchmod(outgoing.fileno(), stat.S_IMODE(metadata.st_mode) & 0o777)
        elif stat.S_ISLNK(metadata.st_mode) and not artifacts:
            os.symlink(os.readlink(name, dir_fd=source), name, dir_fd=destination)
        elif not artifacts:
            raise ValueError("Hidden harness contains an unsupported file type")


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


def _validate_plan(plan):
    if (
        not isinstance(plan, dict)
        or plan.get("version") != 1
        or plan.get("workspace_kind") != "heavy"
    ):
        raise ValueError("Missing or invalid heavy verifier plan")
    services = plan.get("services")
    if not isinstance(services, list) or not services:
        raise ValueError("Heavy verifier plan must contain services")
    names = set()
    for service in services:
        if not isinstance(service, dict):
            raise ValueError("Verifier service must be a mapping")
        name = service.get("name")
        if not isinstance(name, str) or not name or "\0" in name or name in names:
            raise ValueError("Verifier service names must be nonempty and unique")
        names.add(name)
        argv = service.get("argv")
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(value, str) and "\0" not in value for value in argv)
            or not argv[0]
        ):
            raise ValueError("Verifier argv must be a nonempty string list")
        environment = service.get("environment")
        if not isinstance(environment, dict) or not all(
            isinstance(key, str)
            and key
            and "=" not in key
            and "\0" not in key
            and isinstance(value, str)
            and "\0" not in value
            for key, value in environment.items()
        ):
            raise ValueError(
                "Verifier environment must contain valid string keys and values"
            )
        if service.get("workdir") != RUNDIR_ROOT:
            raise ValueError("Heavy verifier workdir must match native /rundir")
    return sorted(services, key=lambda service: service["name"])


def _validate_roots(code_root, tests_root, log_dir, src_root, rundir_root):
    def overlaps(first, second):
        return first == second or first in second.parents or second in first.parents

    protected = (code_root, tests_root, log_dir)
    if any(
        overlaps(first, second)
        for index, first in enumerate(protected)
        for second in protected[index + 1 :]
    ):
        raise ValueError("Code, tests, and verifier logs must have separate roots")
    if overlaps(src_root, rundir_root) or any(
        overlaps(reset, keep) for reset in (src_root, rundir_root) for keep in protected
    ):
        raise ValueError(
            "Verifier roots must not overlap project, harness, logs, or each other"
        )


def _map(value, roots):
    # One pass avoids rewriting project /code/src as the hidden /src alias.
    # Attached options such as -I/src and +incdir+/code remain supported.
    return ROOT_PATTERN.sub(lambda match: str(roots[match.group(1)]), value)


def _install_harness(tests_root, src_root, rundir_root):
    harness_source = tests_root / "harness/src"
    harness_rundir = tests_root / "harness/rundir"
    with _directory(harness_source), _directory(harness_rundir) as source:
        with _directory(src_root.parent, create=True) as parent:
            _remove_entry(parent, src_root.name)
            os.symlink(str(harness_source), src_root.name, dir_fd=parent)
        with _directory(rundir_root.parent, create=True) as parent:
            _remove_entry(parent, rundir_root.name)
            os.mkdir(rundir_root.name, 0o755, dir_fd=parent)
            destination = os.open(rundir_root.name, DIRECTORY_FLAGS, dir_fd=parent)
            try:
                _copy_tree(source, destination)
            finally:
                os.close(destination)


def run_verifier(
    plan_path,
    code_root=CODE_ROOT,
    tests_root=TEST_ROOT,
    log_dir="/logs/verifier",
    src_root=SRC_ROOT,
    rundir_root=RUNDIR_ROOT,
):
    code_root, tests_root, log_dir, src_root, rundir_root = (
        Path(os.path.abspath(path))
        for path in (code_root, tests_root, log_dir, src_root, rundir_root)
    )
    # Reject destructive output locations before creating even the zero reward.
    # Invalid plans with valid roots still clear stale rewards below.
    _validate_roots(code_root, tests_root, log_dir, src_root, rundir_root)
    with _directory(log_dir, create=True) as logs:
        # Install zero before validation or lock acquisition. Retaining this FD
        # is essential: a retry replaces the canonical inode, so this invocation
        # can never publish a late success into the retry's reward file.
        reward = _atomic_file(logs, "reward.json", REWARD_ZERO)
        lock = None
        try:
            lock = os.open(
                ".heavy-verifier.lock",
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=logs,
            )
            if not stat.S_ISREG(os.fstat(lock).st_mode):
                raise ValueError("Invalid heavy verifier lock")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Heavy verification is already running; overlapping retry fails closed"
                ) from None
            services = _validate_plan(
                json.loads(Path(plan_path).read_text(encoding="utf-8"))
            )
            _remove_entry(logs, "artifacts")
            os.mkdir("artifacts", 0o755, dir_fd=logs)
            artifacts = os.open("artifacts", DIRECTORY_FLAGS, dir_fd=logs)
            try:
                with _directory(code_root) as source:
                    _copy_tree(source, artifacts, artifacts=True)
            finally:
                os.close(artifacts)
            _install_harness(tests_root, src_root, rundir_root)
            roots = {
                "code": code_root,
                "tests": tests_root,
                "src": src_root,
                "rundir": rundir_root,
            }
            passed = True
            commands = _atomic_file(logs, "commands.jsonl", b"")
            with os.fdopen(commands, "w", encoding="utf-8") as command_log:
                for service in services:
                    if not _current_reward(logs, reward):
                        return False
                    argv = [_map(value, roots) for value in service["argv"]]
                    environment = os.environ.copy()
                    environment.update(
                        {
                            key: _map(value, roots)
                            for key, value in service["environment"].items()
                        }
                    )
                    environment.update(
                        HOME=str(rundir_root),
                        XDG_CACHE_HOME=str(rundir_root / ".cache"),
                    )
                    print(
                        f"Running verifier service {service['name']}: {argv!r}",
                        flush=True,
                    )
                    record = {
                        "service": service["name"],
                        "argv": argv,
                        "returncode": None,
                    }
                    try:
                        result = subprocess.run(
                            argv,
                            cwd=rundir_root,
                            env=environment,
                            check=False,
                            pass_fds=(lock,),
                        )
                    except OSError as error:
                        record["error"] = type(error).__name__
                        command_log.write(json.dumps(record) + "\n")
                        command_log.flush()
                        raise
                    record["returncode"] = result.returncode
                    command_log.write(json.dumps(record) + "\n")
                    command_log.flush()
                    passed = passed and result.returncode == 0
            if passed and _current_reward(logs, reward):
                # A single-byte update keeps JSON valid. If a retry races this
                # write, its atomic replacement detaches our old inode first.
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
    parser.add_argument("--src-root", default=SRC_ROOT)
    parser.add_argument("--rundir-root", default=RUNDIR_ROOT)
    args = parser.parse_args()
    run_verifier(
        args.plan,
        args.code_root,
        args.tests_root,
        args.log_dir,
        args.src_root,
        args.rundir_root,
    )


if __name__ == "__main__":
    main()
