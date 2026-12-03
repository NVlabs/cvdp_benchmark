#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the Codex harness across CVDP agent leaderboard subsets.

Defaults to GPT-6 Astra, xhigh reasoning, and single-run Pass@1. See
tools/CODEX_LEADERBOARD.md. --dry-run never starts Docker or inference.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
DATASET_VERSION = "v1.1.0"
REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class Subset:
    """One complete dataset contributing to an agent leaderboard table."""

    name: str
    count: int
    table: str

    @property
    def commercial(self) -> bool:
        return not self.name.endswith("_no_commercial")

    @property
    def heavy(self) -> bool:
        return self.table == "heavy"


SUBSETS = (
    Subset("nonagentic_code_generation_no_commercial", 302, "limited"),
    Subset("nonagentic_code_generation_commercial", 187, "limited"),
    Subset("agentic_code_generation_no_commercial", 92, "limited"),
    Subset("agentic_code_generation_commercial", 68, "limited"),
    Subset("agentic_heavy_code_generation_no_commercial", 75, "heavy"),
    Subset("agentic_heavy_code_generation_commercial", 25, "heavy"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse launcher options; benchmark sampling is fixed at n=1, k=1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="gpt-6-astra", help="Codex model ID (default: %(default)s)"
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        help="Default: CVDP_CODEX_REASONING_EFFORT or xhigh",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=REPO_ROOT.parent / "cvdp-benchmark-dataset"
    )
    parser.add_argument("--output", type=Path, help="New results directory")
    parser.add_argument("--agent-image", default="codex-agent")
    parser.add_argument("--commercial-agent-image", default="codex-agent-commercial")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--commercial-threads", type=int, default=2)
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Agent container timeout in seconds (default: 1800)",
    )
    parser.add_argument("--table", choices=("all", "limited", "heavy"), default="all")
    parser.add_argument(
        "--oss-only",
        action="store_true",
        help="Exclude commercial subsets; Full is null",
    )
    parser.add_argument(
        "--auth-mode",
        choices=("env", "host"),
        help="Default: CVDP_CODEX_AUTH_MODE or env",
    )
    parser.add_argument(
        "--host-auth-file", type=Path, help="Host login auth.json to mount read-only"
    )
    parser.add_argument(
        "--cadence-dir",
        type=Path,
        help="Optional host tools at /opt/cadence/installs for custom images",
    )
    parser.add_argument(
        "--heavy-repos-path",
        type=Path,
        help="Override the heavy repository/bundle directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check datasets and print commands without running them",
    )
    args = parser.parse_args(argv)
    if min(args.threads, args.commercial_threads, args.timeout) < 1:
        parser.error("Threads and timeout must be positive")
    if not args.model.strip():
        parser.error("--model must not be empty")
    return args


def select_subsets(args: argparse.Namespace) -> tuple[Subset, ...]:
    """Select whole leaderboard tables, optionally retaining only their OSS rows."""
    return tuple(
        subset
        for subset in SUBSETS
        if (args.table == "all" or subset.table == args.table)
        and (not args.oss_only or not subset.commercial)
    )


def _mount_source(env: dict[str, str], target: str) -> Path | None:
    """Find a host source using the runner's source:target[:mode] syntax."""
    for spec in env.get("CVDP_AGENT_MOUNTS", "").split(";"):
        parts = spec.strip().split(":")
        if len(parts) in {2, 3} and parts[1] == target:
            return Path(os.path.expandvars(parts[0])).expanduser().resolve()
    return None


def _set_mount(env: dict[str, str], source: Path | None, target: str) -> None:
    """Replace or remove only this target, retaining unrelated user mounts."""
    mounts = []
    for spec in env.get("CVDP_AGENT_MOUNTS", "").split(";"):
        parts = spec.strip().split(":")
        if spec.strip() and not (len(parts) in {2, 3} and parts[1] == target):
            mounts.append(spec.strip())
    if source is not None:
        mounts.append(f"{source.expanduser().resolve()}:{target}:ro")
    env["CVDP_AGENT_MOUNTS"] = ";".join(mounts)


def prepare_environment(
    args: argparse.Namespace,
    base_env: dict[str, str],
    dataset_dir: Path,
    subsets: tuple[Subset, ...],
) -> dict[str, str]:
    """Resolve settings and explicit container passthrough without invoking tools."""
    env = base_env.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["CVDP_CODEX_MODEL"] = args.model
    env["CVDP_CODEX_REASONING_EFFORT"] = (
        args.reasoning_effort or env.get("CVDP_CODEX_REASONING_EFFORT") or "xhigh"
    )
    if env["CVDP_CODEX_REASONING_EFFORT"] not in REASONING_EFFORTS:
        raise ValueError("Invalid CVDP_CODEX_REASONING_EFFORT")
    mode = (args.auth_mode or env.get("CVDP_CODEX_AUTH_MODE") or "env").strip().lower()
    if mode not in {"env", "host"}:
        raise ValueError("CVDP_CODEX_AUTH_MODE must be env or host")
    if args.host_auth_file and mode != "host":
        raise ValueError("--host-auth-file requires --auth-mode host")
    env["CVDP_CODEX_AUTH_MODE"] = mode
    env["DOCKER_TIMEOUT_AGENT"] = str(args.timeout)
    names = set(filter(None, re.split(r"[,;\s]+", env.get("CVDP_AGENT_ENV", ""))))
    names.update(
        ("CVDP_CODEX_MODEL", "CVDP_CODEX_REASONING_EFFORT", "CVDP_CODEX_AUTH_MODE")
    )
    if mode == "host":
        for name in ("CODEX_API_KEY", "OPENAI_API_KEY"):
            env.pop(name, None)
            names.discard(name)
        host_home = Path(env.get("HOME") or str(Path.home()))
        default_auth = Path(env.get("CODEX_HOME") or host_home / ".codex") / "auth.json"
        auth_file = (
            args.host_auth_file
            or _mount_source(env, "/host-codex/auth.json")
            or default_auth
        )
        _set_mount(env, auth_file, "/host-codex/auth.json")
    else:
        # Switching from host authentication must not expose the old login.
        _set_mount(env, None, "/host-codex/auth.json")
        names.update(
            name for name in ("CODEX_API_KEY", "OPENAI_API_KEY") if env.get(name)
        )

    if any(subset.commercial for subset in subsets):
        names.update(("CDS_LIC_FILE", "LM_LICENSE_FILE"))
        license_value = env.get("CDS_LIC_FILE") or env.get("LM_LICENSE_FILE")
        if license_value:
            for name in ("CDS_LIC_FILE", "LM_LICENSE_FILE"):
                if not env.get(name):
                    env[name] = license_value
        cadence_dir = args.cadence_dir or _mount_source(env, "/opt/cadence/installs")
        if cadence_dir is not None:
            _set_mount(env, cadence_dir, "/opt/cadence/installs")
    env["CVDP_AGENT_ENV"] = ",".join(sorted(names))
    if any(subset.heavy for subset in subsets):
        default_repos = dataset_dir / (
            f"cvdp_{DATASET_VERSION}_agentic_heavy_code_generation_public"
        )
        repos_path = (
            args.heavy_repos_path or env.get("CVDP_HEAVY_REPOS_PATH") or default_repos
        )
        env["CVDP_HEAVY_REPOS_PATH"] = str(Path(repos_path).expanduser().resolve())
    return env


def read_dataset(path: Path, expected_count: int) -> tuple[set[str], set[str]]:
    """Validate full public-subset coverage and collect selected heavy repositories."""
    ids, repos = set(), set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            problem_id = row.get("id") if isinstance(row, dict) else None
            if not isinstance(problem_id, str) or not problem_id or problem_id in ids:
                raise ValueError(f"{path}: missing or duplicate problem ID")
            ids.add(problem_id)
            if "_heavy_" in path.name:
                context = row.get("context", {})
                if not isinstance(context, dict) or not all(
                    isinstance(context.get(key), str) and context[key].strip()
                    for key in ("repo", "commit")
                ):
                    raise ValueError(
                        f"{path}: {problem_id} lacks a heavy repo or commit"
                    )
                repos.add(context["repo"])
    if len(ids) != expected_count:
        raise ValueError(
            f"{path}: expected {expected_count} problems, found {len(ids)}"
        )
    return ids, repos


def validate_heavy_repos(repo_refs: set[str], repos_path: Path) -> None:
    """Reject missing bundles and LFS pointer stubs before any paid subset runs."""
    from src.git_utils import resolve_heavy_repo_reference

    for ref in sorted(repo_refs):
        path = Path(resolve_heavy_repo_reference(ref, str(repos_path)))
        if path.is_dir():
            if not (path / ".git").exists() and not (path / "HEAD").is_file():
                raise ValueError(f"{path}: expected a git repository directory")
            continue
        with path.open("rb") as source:
            header = source.readline(160).strip()
        if header.startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(
                f"{path}: Git LFS pointer; download bundles with git lfs pull"
            )
        if header not in {b"# v2 git bundle", b"# v3 git bundle"}:
            raise ValueError(f"{path}: expected a git bundle or repository directory")


def validate_runtime(
    args: argparse.Namespace, env: dict[str, str], subsets: tuple[Subset, ...]
) -> None:
    """Check credentials, mounts, and local images without building or pulling."""
    if env["CVDP_CODEX_AUTH_MODE"] == "env":
        if not (env.get("CODEX_API_KEY") or env.get("OPENAI_API_KEY")):
            raise ValueError(
                "Set CODEX_API_KEY or OPENAI_API_KEY, or use --auth-mode host"
            )
    else:
        auth_file = _mount_source(env, "/host-codex/auth.json")
        if (
            not auth_file
            or not auth_file.is_file()
            or not os.access(auth_file, os.R_OK)
        ):
            raise ValueError(
                "Host login requires a readable auth.json; use --host-auth-file"
            )

    images = {
        args.commercial_agent_image if s.commercial else args.agent_image
        for s in subsets
    }
    if any(not s.commercial for s in subsets):
        images.update(
            (
                env.get("OSS_SIM_IMAGE") or "nvidia/cvdp-sim:v1.0.0",
                env.get("OSS_PNR_IMAGE") or "nvidia/cvdp-sim:v1.0.0",
            )
        )
    if any(s.commercial for s in subsets):
        cadence_dir = _mount_source(env, "/opt/cadence/installs")
        if cadence_dir is not None and not cadence_dir.is_dir():
            raise ValueError(f"Cadence mount directory not found: {cadence_dir}")
        images.add(env.get("VERIF_EDA_IMAGE") or "cvdp-cadence-verif:latest")
    for image in sorted(images):
        result = subprocess.run(
            ["docker", "image", "inspect", image],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode:
            raise ValueError(
                f"Docker cannot inspect local image {image}; build it before running"
            )


def build_command(
    args: argparse.Namespace, subset: Subset, dataset_dir: Path, output: Path
) -> list[str]:
    """Always use run_samples so each subset produces a composite report."""
    image = args.commercial_agent_image if subset.commercial else args.agent_image
    command = [
        sys.executable,
        "run_samples.py",
        "-f",
        str(dataset_dir / f"cvdp_{DATASET_VERSION}_{subset.name}.jsonl"),
        "-l",
        "-g",
        image,
        "-n",
        "1",
        "-k",
        "1",
        "-t",
        str(args.commercial_threads if subset.commercial else args.threads),
        "-p",
        str(output / subset.name),
    ]
    if subset.name.startswith("nonagentic_"):
        command.append("--force-agentic")
    return command


def file_sha256(path: Path) -> str:
    """Hash dataset bytes without loading their contents into run metadata."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_inputs(
    dataset_dir: Path,
    output: Path,
    fingerprints: dict[str, str],
) -> Path:
    """Keep transformations beside private copies, outside the dataset checkout."""
    inputs = output / "inputs"
    inputs.mkdir(mode=0o700)
    manifest = []
    for filename, expected_hash in fingerprints.items():
        source = dataset_dir / filename
        destination = inputs / filename
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as target, source.open("rb") as original:
            shutil.copyfileobj(original, target)
        copied_hash = file_sha256(destination)
        if copied_hash != expected_hash or file_sha256(source) != expected_hash:
            raise ValueError(f"Dataset changed during preflight: {filename}")
        manifest.append(
            {
                "filename": filename,
                "source_sha256": expected_hash,
                "staged_sha256": copied_hash,
            }
        )
    (output / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return inputs


def verify_source_inputs(
    dataset_dir: Path,
    output: Path,
    fingerprints: dict[str, str],
) -> None:
    """Record source integrity even when a subset run fails or is interrupted."""
    results = []
    for filename, expected_hash in fingerprints.items():
        try:
            actual_hash = file_sha256(dataset_dir / filename)
        except OSError:
            actual_hash = None
        results.append(
            {
                "filename": filename,
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "unchanged": actual_hash == expected_hash,
            }
        )
    (output / "input_integrity.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    if not all(item["unchanged"] for item in results):
        raise ValueError("Source dataset integrity changed; see input_integrity.json")


def check_reports(prefix: Path, expected_ids: set[str]) -> None:
    """Detect partial runs even when run_samples exits successfully."""
    report = json.loads((prefix / "sample_1" / "report.json").read_text())
    composite = json.loads((prefix / "composite_report.json").read_text())
    metadata = composite["metadata"]
    if (
        len(composite["samples"]) != 1
        or metadata["n_samples"] != 1
        or metadata["k_threshold"] != 1
    ):
        raise ValueError(f"{prefix}: expected exactly one sample with n=1, k=1")
    snapshots = []
    for data in (report, composite["samples"][0]):
        details = data["test_details"]
        services = {}
        for group in ("passing_tests", "failing_tests"):
            for row in details[group]:
                test_id, index = row["test_id"], row.get("test_index", 0)
                if (
                    not isinstance(test_id, str)
                    or not test_id
                    or type(index) is not int
                    or index < 0
                ):
                    raise ValueError(f"{prefix}: invalid service identity in report")
                key = (test_id, index)
                if key in services:
                    raise ValueError(
                        f"{prefix}: duplicate or conflicting service result"
                    )
                # Composite generation may add missing difficulty annotations.
                normalized = {k: v for k, v in row.items() if k != "difficulty"}
                services[key] = (group, normalized)
        ids = {test_id for test_id, _ in services}
        if ids != expected_ids:
            raise ValueError(
                f"{prefix}: incomplete report: {len(expected_ids - ids)} missing "
                f"and {len(ids - expected_ids)} unexpected problems"
            )
        summary = {
            k: v for k, v in data.items() if k not in {"test_details", "sample_index"}
        }
        snapshots.append((services, summary))
    if snapshots[0] != snapshots[1]:
        raise ValueError(f"{prefix}: sample and composite reports disagree")
    if not (prefix / "composite_report.txt").read_text().strip():
        raise ValueError(f"{prefix}: empty composite_report.txt")


def load_environment() -> dict[str, str]:
    """Load the repository .env with the runner's environment precedence."""
    from src.config_manager import config  # noqa: F401  # initializes .env

    return os.environ.copy()


def main(argv: list[str] | None = None) -> int:
    """Preflight all selected inputs, then evaluate each subset sequentially."""
    args = parse_args(argv)
    path_options = (
        "dataset_dir",
        "output",
        "host_auth_file",
        "cadence_dir",
        "heavy_repos_path",
    )
    for name in path_options:
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    os.chdir(REPO_ROOT)
    try:
        subsets = select_subsets(args)
        base_env = load_environment()
        env = prepare_environment(args, base_env, args.dataset_dir, subsets)
        effort = env["CVDP_CODEX_REASONING_EFFORT"]
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
        output = (
            args.output
            or REPO_ROOT
            / "results"
            / (
                f"codex_{slug}_{effort}_{DATASET_VERSION}_"
                + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            )
        ).resolve()
        if output == args.dataset_dir or args.dataset_dir in output.parents:
            raise ValueError("Output must be outside the source dataset directory")
        if output.exists():
            raise ValueError(
                f"Output already exists; choose a fresh --output: {output}"
            )
        expected_ids, repo_refs, fingerprints = {}, set(), {}
        for subset in subsets:
            dataset = args.dataset_dir / f"cvdp_{DATASET_VERSION}_{subset.name}.jsonl"
            fingerprints[dataset.name] = file_sha256(dataset)
            ids, repos = read_dataset(dataset, subset.count)
            expected_ids[subset.name] = ids
            repo_refs.update(repos)
        if repo_refs:
            validate_heavy_repos(repo_refs, Path(env["CVDP_HEAVY_REPOS_PATH"]))

        print(
            f"Codex model: {args.model}; reasoning: {effort}; "
            f"agent timeout: {args.timeout}s"
        )
        print(
            f"Pass@1, n=1; {sum(s.count for s in subsets)} problems; output: {output}"
        )
        print(
            f"Container auth: {env['CVDP_CODEX_AUTH_MODE']}; "
            f"passthrough names: {env['CVDP_AGENT_ENV']}"
        )
        if not args.dry_run:
            validate_runtime(args, env, subsets)
            output.mkdir(mode=0o700, parents=True, exist_ok=False)
            stage_inputs(args.dataset_dir, output, fingerprints)
            settings = {
                "model": args.model,
                "reasoning_effort": effort,
                "dataset_version": DATASET_VERSION,
                "n_samples": 1,
                "k_threshold": 1,
                "agent_image": args.agent_image,
                "commercial_agent_image": args.commercial_agent_image,
                "threads": args.threads,
                "commercial_threads": args.commercial_threads,
                "agent_timeout": args.timeout,
                "auth_mode": env["CVDP_CODEX_AUTH_MODE"],
                "subsets": [s.name for s in subsets],
            }
            (output / "run_settings.json").write_text(
                json.dumps(settings, indent=2) + "\n", encoding="utf-8"
            )
        try:
            for subset in subsets:
                command = build_command(args, subset, output / "inputs", output)
                print(shlex.join(command), flush=True)
                if not args.dry_run:
                    # Heavy assets still resolve relative to the original dataset.
                    subset_env = prepare_environment(
                        args, base_env, args.dataset_dir, (subset,)
                    )
                    subprocess.run(command, cwd=REPO_ROOT, env=subset_env, check=True)
                    check_reports(output / subset.name, expected_ids[subset.name])
        finally:
            if not args.dry_run:
                verify_source_inputs(args.dataset_dir, output, fingerprints)
        print(
            "Use each composite_report.txt for scores; "
            "keep the two leaderboard tables separate."
        )
        if any(s.table == "limited" for s in subsets):
            print("Limited context: Full pools 649 problems; OSS pools 394.")
        if any(s.table == "heavy" for s in subsets):
            print("Heavy context: Full pools 100 problems; OSS pools 75.")
        if args.oss_only:
            print("OSS-only: resolved_full=null; Commercial Tool=N/A.")
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
