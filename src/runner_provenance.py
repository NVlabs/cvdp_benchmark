# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify the code producing reports without guessing a release version."""

from functools import lru_cache
from pathlib import Path
import subprocess


# Dataset contents and generated results are separate from runner identity.
# These pathspecs cover code, documentation, tests, and build configuration;
# Git's normal ignore rules also exclude generated files from the check.
RUNNER_PATHS = (
    "*.py",
    "*.sh",
    "*.toml",
    "*.cfg",
    "*.ini",
    "*.yml",
    "*.yaml",
    "*.md",
    "requirements*.txt",
    "Dockerfile*",
    ".env.example",
    ".gitignore",
    "VERSION",
)


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()


def _collect_runner_provenance(root):
    """Read one checkout snapshot. Missing Git must not prevent reporting."""
    result = {
        "runner_version": "unknown",
        "runner_commit": None,
        "runner_dirty": None,
        "runner_provenance": "unavailable",
        "runner_identity_scope": "report_generation",
    }
    try:
        top, commit = _git(root, "rev-parse", "--show-toplevel", "HEAD").splitlines()
        # Do not attribute an unpacked source archive to an unrelated enclosing repo.
        if Path(top).resolve() != Path(root).resolve():
            return result
    except (OSError, subprocess.SubprocessError, ValueError):
        return result

    result["runner_commit"] = commit
    result["runner_provenance"] = "git"
    try:
        description = _git(
            root, "describe", "--tags", "--always", "--abbrev=12", "HEAD"
        )
    except (OSError, subprocess.SubprocessError):
        description = commit[:12]
        result["runner_provenance"] = "partial"
    if commit.startswith(description):
        description = "git-" + description
    result["runner_version"] = description
    try:
        result["runner_dirty"] = bool(
            _git(
                root,
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                *RUNNER_PATHS,
            )
        )
    except (OSError, subprocess.SubprocessError):
        result["runner_provenance"] = "partial"
    if result["runner_dirty"]:
        result["runner_version"] += "-dirty"
    return result


@lru_cache(maxsize=1)
def _cached_runner_provenance():
    return _collect_runner_provenance(Path(__file__).resolve().parents[1])


def get_runner_provenance():
    """Return a copy of the first report-generation snapshot in this process.

    Resolving relative to this module handles invocation from another working
    directory. Caching avoids running Git for every task or sample report.
    This identifies the reporting code, not the unknown origin of imported or
    regenerated raw results.
    """
    return dict(_cached_runner_provenance())
