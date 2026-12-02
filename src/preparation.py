# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation of files that will be materialized in a native workspace."""

from pathlib import PurePosixPath
import json
import re


class PreparationError(ValueError):
    """Invalid or unwritable workspace inputs, before functional grading."""


def task_workspace_key(identifier):
    if not isinstance(identifier, str) or not re.fullmatch(
        r"cvdp_(?:copilot|agentic)_[A-Za-z0-9_.-]+_[0-9]+", identifier
    ):
        raise PreparationError(f"Invalid task ID {identifier!r}")
    project, suffix = identifier.rsplit("_", 1)
    return project, int(suffix)


def read_dataset(filename):
    """Load a unique native task index, consistently for CLI and wrapper callers."""
    rows, workspaces = {}, set()
    with open(filename, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise PreparationError(
                    f"Dataset line {number}: invalid JSON"
                ) from error
            if not isinstance(row, dict) or "id" not in row:
                raise PreparationError(
                    f"Dataset line {number}: expected a task object with id"
                )
            identifier = row["id"]
            workspace = task_workspace_key(identifier)
            if identifier in rows or workspace in workspaces:
                raise PreparationError(
                    f"Dataset line {number}: duplicate task/workspace {identifier!r}"
                )
            rows[identifier] = row
            workspaces.add(workspace)
    if not rows:
        raise PreparationError("Dataset contains no tasks")
    return rows


def is_repository_task(row):
    context = row.get("context", {})
    return row.get("id", "").startswith("cvdp_agentic_heavy_") or (
        isinstance(context, dict)
        and bool(context.get("repo"))
        and bool(context.get("commit"))
    )


def validate_files(files, label, *, nullable=()):
    """Check a file map without printing its contents or inspecting references.

    A null declared output is an absent generated file, not an empty file.
    Harness files and other required context files must contain text.
    """
    if not isinstance(files, dict):
        raise PreparationError(f"{label}: expected a file-to-text mapping")
    for name, content in files.items():
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or "\x00" in name
            or PurePosixPath(name).is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))
        ):
            raise PreparationError(f"{label}: invalid relative file path {name!r}")
        if content is None and name in nullable:
            continue
        if not isinstance(content, str):
            raise PreparationError(
                f"{label}: {name!r} must contain text (got {type(content).__name__})"
            )


def output_paths(row):
    """Return declared names only; withheld reference contents are not required."""
    outputs = row.get("patch", row.get("output", {}).get("context", {}))
    if not isinstance(outputs, dict):
        raise PreparationError(
            f"{row.get('id', 'task')}: expected an output file mapping"
        )
    return set(outputs)


def validate_datapoint_files(row):
    identifier = row.get("id", "task")
    # Heavy context contains repository metadata, not materialized file bodies.
    if not is_repository_task(row):
        context = row.get("context", row.get("input", {}).get("context", {}))
        validate_files(context, f"{identifier} context", nullable=output_paths(row))
    harness = row.get("harness")
    if harness is not None:
        if isinstance(harness, dict) and "files" in harness:
            harness = harness["files"]
        validate_files(harness, f"{identifier} harness")
