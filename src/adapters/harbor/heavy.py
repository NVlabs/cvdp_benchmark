# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize public heavy-task context from an explicitly local Git source.

No reference-answer fields are consumed here. Planning validates the checkout in
temporary storage; materialization repeats that validation before publishing a
complete workspace. Neither operation requires Harbor or Docker.

Full-root workspaces retain a usable HEAD, index, and depth-one object graph.
Their sanitized Git metadata deliberately omits native remotes, FETCH_HEAD,
hooks, and host configuration; it is not a byte-for-byte copy of native .git.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from src.config_manager import config
from src.git_utils import resolve_heavy_repo_reference


_PROVENANCE_KEYS = (
    "resolved_source",
    "source_path",
    "source_kind",
    "source_sha256",
    "commit",
    "tree",
    "root_dir",
    "workspace_kind",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_metadata(reference: str, commit: str) -> dict:
    if (
        not isinstance(reference, str)
        or not reference
        or "\x00" in reference
        or ":" in reference
        or reference.startswith("-")
    ):
        raise ValueError("Heavy repository must be a local directory or Git bundle")
    if not isinstance(commit, str) or not re.fullmatch(
        r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", commit
    ):
        raise ValueError(
            "Heavy repository commit must be a full 40- or 64-digit hexadecimal ID"
        )
    try:
        source = Path(reference).resolve(strict=True)
        if source.is_dir():
            kind, source_hash = "directory", None
        elif source.is_file() and reference.endswith(".bundle"):
            kind, source_hash = "bundle", _sha256(source)
        else:
            raise ValueError("Heavy repository must be a local directory or Git bundle")
    except (OSError, RuntimeError) as exc:
        raise ValueError("Heavy local repository is missing or inaccessible") from exc
    # Match AgenticProcessor.create_repo on the native resolver's string, not
    # the basename or the canonical target of a linked local bundle.
    root_dir = (
        "external"
        if ("cvdp_" in reference or "cvdp-" in reference) and "_ext_" not in reference
        else None
    )
    return {
        "resolved_source": reference,
        "source_path": str(source),
        "source_kind": kind,
        "source_sha256": source_hash,
        "commit": commit.lower(),
        "root_dir": root_dir,
        "workspace_kind": "wrapper_external_plus_docs"
        if root_dir
        else "repository_root",
    }


class _Git:
    def __init__(self, root: Path):
        self.root = root
        self.binary = shutil.which("git", path=os.defpath)
        if not self.binary:
            raise ValueError("Git is required for local heavy repository export")
        self.template = root / "empty-template"
        self.template.mkdir()
        # Do not inherit GIT_*, HOME, filters, SSH helpers, or user templates.
        self.env = {
            "PATH": os.defpath,
            "HOME": str(root),
            "XDG_CONFIG_HOME": str(root),
            "LC_ALL": "C",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ALLOW_PROTOCOL": "file",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_OPTIONAL_LOCKS": "0",
        }

    def __call__(self, *args: str, cwd: Path | None = None) -> bytes:
        command = [
            self.binary,
            "-c",
            f"core.hooksPath={os.devnull}",
            "-c",
            "core.fsmonitor=false",
            "-c",
            f"core.attributesFile={os.devnull}",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.eol=lf",
            "-c",
            "protocol.allow=never",
            "-c",
            "protocol.file.allow=always",
            "-c",
            "gc.auto=0",
            "-c",
            "maintenance.auto=false",
            *map(str, args),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=cwd or self.root,
                env=self.env,
                capture_output=True,
                check=True,
                timeout=300,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            # Git diagnostics may contain source paths or committed text.
            raise ValueError("Local heavy repository Git preparation failed") from exc
        return result.stdout


def _validate_links(root: Path, *, forbid_links: bool = False) -> None:
    """Validate in the original public root, before wrapper paths are moved."""
    for directory, names, files in os.walk(root, followlinks=False):
        for name in names + files:
            path = Path(directory) / name
            if not path.is_symlink():
                continue
            if forbid_links or os.path.isabs(os.readlink(path)):
                raise ValueError(
                    "Heavy public workspace contains an unsupported symlink"
                )
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValueError(
                    "Heavy public workspace contains a cyclic or dangling symlink"
                ) from exc
            if not target.is_relative_to(root):
                raise ValueError(
                    "Heavy public workspace symlink escapes its public root"
                )


def _merge_docs(source: Path, destination: Path) -> None:
    """Safe Python equivalent of workspace_copy_command's sibling docs merge."""
    if not os.path.lexists(source):
        return
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Heavy wrapper docs must be a real directory")
    _validate_links(source, forbid_links=True)
    docs = destination / "docs"
    if docs.is_symlink() or (docs.exists() and not docs.is_dir()):
        raise ValueError("Heavy docs conflict with the external workspace")
    # Check all destinations before copying, including symlink ancestors.
    for path in sorted(source.rglob("*")):
        target = docs / path.relative_to(source)
        if target.is_symlink():
            raise ValueError("Heavy docs conflict with a public symlink")
        if target.exists():
            if path.is_dir() and target.is_dir():
                continue
            if (
                path.is_file()
                and target.is_file()
                and path.read_bytes() == target.read_bytes()
            ):
                continue
            raise ValueError("Heavy docs conflict with the external workspace")
    shutil.copytree(source, docs, dirs_exist_ok=True, symlinks=True)


@contextmanager
def _prepared(metadata: dict, *, parent: Path | None = None):
    with tempfile.TemporaryDirectory(prefix="harbor-heavy-", dir=parent) as temporary:
        root = Path(temporary)
        git = _Git(root)
        source = Path(metadata["source_path"])
        mirror = root / "mirror.git"
        checkout = root / "checkout"
        if metadata["source_kind"] == "directory":
            # Local clone copies objects without running upload-pack against
            # source config. Disallow alternate stores and partial repositories.
            objects = Path(
                os.fsdecode(
                    git("-C", source, "rev-parse", "--git-path", "objects")
                ).strip()
            )
            if not objects.is_absolute():
                objects = source / objects
            if any(
                (objects / "info" / name).exists()
                for name in ("alternates", "http-alternates")
            ):
                raise ValueError(
                    "Heavy local repositories with alternate object stores are unsupported"
                )
            git(
                "clone",
                "--mirror",
                "--local",
                "--no-hardlinks",
                "--no-recurse-submodules",
                f"--template={git.template}",
                "--",
                source,
                mirror,
            )
        else:
            git(
                "clone",
                "--mirror",
                "--no-recurse-submodules",
                f"--template={git.template}",
                "--",
                source,
                mirror,
            )
        # Require an actual commit object, not a tag that peels to a commit.
        commit = metadata["commit"]
        if git("--git-dir", mirror, "cat-file", "-t", commit).strip() != b"commit":
            raise ValueError("Heavy repository ID does not identify a commit")
        tree = (
            git("--git-dir", mirror, "rev-parse", f"{commit}^{{tree}}")
            .decode("ascii")
            .strip()
        )
        for record in git("--git-dir", mirror, "ls-tree", "-r", "-z", commit).split(
            b"\0"
        ):
            if record.startswith(b"160000 "):
                raise ValueError("Heavy repository submodules/gitlinks are unsupported")
        object_format = (
            git("--git-dir", mirror, "rev-parse", "--show-object-format")
            .decode("ascii")
            .strip()
        )
        git(
            "init",
            f"--object-format={object_format}",
            f"--template={git.template}",
            checkout,
        )
        git(
            "-C",
            checkout,
            "fetch",
            "--depth=1",
            "--no-tags",
            "--no-recurse-submodules",
            "--no-write-fetch-head",
            mirror,
            commit,
        )
        git("-C", checkout, "checkout", "--detach", "--force", commit)
        if git("-C", checkout, "rev-parse", "HEAD").decode("ascii").strip() != commit:
            raise ValueError("Heavy checkout did not resolve the requested commit")
        workspace = root / "workspace"
        if metadata["root_dir"]:
            public = checkout / "external"
            if public.is_symlink() or not public.is_dir():
                raise ValueError("Heavy wrapper external must be a real directory")
            _validate_links(public)
            shutil.copytree(public, workspace, symlinks=True)
            _merge_docs(checkout / "docs", workspace)
        else:
            _validate_links(checkout)
            shutil.copytree(checkout, workspace, symlinks=True)
        _validate_links(workspace)
        # A bundle must not change between its fingerprint and checkout.
        if (
            metadata["source_kind"] == "bundle"
            and _sha256(source) != metadata["source_sha256"]
        ):
            raise ValueError("Heavy repository bundle changed during preparation")
        yield workspace, {**metadata, "tree": tree}


def plan_repository(context: dict) -> dict:
    """Validate local public repository context and return JSON provenance."""
    if not isinstance(context, dict):
        raise ValueError("Heavy repository context must be an object")
    reference = context.get("repo")
    if not isinstance(reference, str):
        raise ValueError("Heavy repository context requires a local repo")
    resolved = resolve_heavy_repo_reference(
        reference, config.get("CVDP_HEAVY_REPOS_PATH")
    )
    metadata = _source_metadata(resolved, context.get("commit"))
    try:
        with _prepared(metadata) as (_, provenance):
            return provenance
    except (OSError, shutil.Error) as exc:
        raise ValueError("Local heavy public workspace preparation failed") from exc


def materialize_repository(plan: dict, destination: str | Path) -> dict:
    """Publish a fresh public checkout, leaving no destination on failure."""
    if not isinstance(plan, dict) or any(key not in plan for key in _PROVENANCE_KEYS):
        raise ValueError("Heavy repository plan is incomplete")
    metadata = _source_metadata(plan["resolved_source"], plan["commit"])
    if any(metadata[key] != plan[key] for key in metadata):
        raise ValueError("Heavy repository source changed after planning")
    destination = Path(destination).absolute()
    if os.path.lexists(destination) or not destination.parent.is_dir():
        raise ValueError(
            "Heavy workspace destination must be fresh with an existing parent"
        )
    if destination.resolve().is_relative_to(Path(metadata["source_path"])):
        raise ValueError(
            "Heavy workspace destination cannot be inside its source repository"
        )
    try:
        with _prepared(metadata, parent=destination.parent) as (workspace, provenance):
            if any(provenance[key] != plan[key] for key in _PROVENANCE_KEYS):
                raise ValueError("Heavy repository provenance changed after planning")
            if os.path.lexists(destination):
                raise ValueError("Heavy workspace destination already exists")
            workspace.rename(destination)
            return provenance
    except (OSError, shutil.Error) as exc:
        raise ValueError("Local heavy public workspace materialization failed") from exc
