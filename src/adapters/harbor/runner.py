# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional Harbor CLI orchestration; importing this module needs no Harbor install."""

from contextlib import redirect_stdout
from datetime import datetime, timezone
from fnmatch import fnmatchcase
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
from uuid import uuid4

from src.config_manager import config
from src.docker_resources import parse_memory_limit

HARBOR_VERSION = "0.1.44"
# Harbor eagerly imports Daytona's pre-2.x API even for local Docker jobs.
# Keep this tested pair in sync with requirements-harbor.txt.
DAYTONA_VERSION = "0.121.0"


def add_harbor_arguments(parser):
    group = parser.add_argument_group("Optional Harbor adapter")
    modes = group.add_mutually_exclusive_group()
    modes.add_argument("--convert-to-harbor", action="store_true")
    modes.add_argument("--run-with-harbor", action="store_true")
    modes.add_argument(
        "--harbor-report", type=Path, help="Import an existing Harbor job directory"
    )
    group.add_argument(
        "--harbor-output-dir",
        type=Path,
        help="Fresh export directory (default: <prefix>/harbor_tasks)",
    )
    group.add_argument(
        "--harbor-split",
        choices=["auto", "no_commercial", "commercial"],
        default="auto",
    )
    group.add_argument(
        "--harbor-workspace-hint",
        action="store_true",
        help="Append public workspace layout guidance",
    )
    group.add_argument(
        "--harbor-executable",
        help=f"Path to a preinstalled Harbor {HARBOR_VERSION} CLI; default uses isolated uvx",
    )
    group.add_argument("--harbor-agent", help="Harbor agent name; defaults to --agent")
    group.add_argument("--harbor-agent-import-path")
    group.add_argument("--harbor-model", help="Harbor model name; defaults to --model")
    group.add_argument(
        "--harbor-agent-kwarg", action="append", default=[], metavar="KEY=VALUE"
    )
    group.add_argument("--harbor-n-concurrent", type=int, default=1)
    group.add_argument("--harbor-n-attempts", type=int, default=1)
    group.add_argument(
        "--harbor-pass-k",
        type=int,
        default=1,
        help="Pass@k for imported attempts (default: 1)",
    )
    group.add_argument(
        "--harbor-task-name", help="Include task-directory names matching this glob"
    )
    group.add_argument(
        "--harbor-exclude-task", help="Exclude task-directory names matching this glob"
    )
    group.add_argument("--harbor-n-tasks", type=int)
    group.add_argument(
        "--harbor-job-name", help="New job name (default: unique generated name)"
    )
    group.add_argument(
        "--harbor-dry-run",
        action="store_true",
        help="Export tasks and job config without invoking Harbor",
    )
    group.add_argument("--harbor-reward-threshold", type=float, default=1.0)


def is_harbor_mode(args):
    return bool(args.convert_to_harbor or args.run_with_harbor or args.harbor_report)


def validate_harbor_arguments(parser, args):
    for field in (
        "harbor_n_concurrent",
        "harbor_n_attempts",
        "harbor_n_tasks",
        "harbor_pass_k",
    ):
        value = getattr(args, field)
        if value is not None and value < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.run_with_harbor:
        if not (args.harbor_agent or args.agent or args.harbor_agent_import_path):
            parser.error(
                "--run-with-harbor requires --harbor-agent, --agent, or --harbor-agent-import-path"
            )
        if args.harbor_pass_k > args.harbor_n_attempts:
            parser.error("--harbor-pass-k cannot exceed --harbor-n-attempts")
    if args.harbor_dry_run and not args.run_with_harbor:
        parser.error("--harbor-dry-run requires --run-with-harbor")
    if args.harbor_agent_import_path and (args.harbor_agent or args.agent):
        parser.error("Choose either a Harbor agent name or an agent import path")
    if (
        not math.isfinite(args.harbor_reward_threshold)
        or not 0 < args.harbor_reward_threshold <= 1
    ):
        parser.error("--harbor-reward-threshold must be finite and in (0, 1]")
    if args.harbor_job_name and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.harbor_job_name
    ):
        parser.error("--harbor-job-name must be a simple name without path separators")
    # These native modes would otherwise be silently bypassed by the adapter.
    unsupported = (
        "answers",
        "regenerate_report",
        "no_patch",
        "custom_factory",
        "prompts_responses_file",
        "force_agentic",
        "force_copilot",
        "force_agentic_include_golden",
        "force_agentic_include_harness",
        "copilot_refine",
        "repo_url",
        "commit_hash",
        "network_name",
        "external_network",
    )
    for field in unsupported:
        if getattr(args, field, None):
            parser.error(f"--{field.replace('_', '-')} is not supported in Harbor mode")
    if getattr(args, "_queue_timeout_explicit", False):
        parser.error("--queue-timeout is not supported in Harbor mode")
    # A shared .env may configure the native task queue. Harbor owns its queue.
    args.queue_timeout = None


def select_task_ids(filename, args):
    from .cvdp import task_dir_name

    ids = []
    seen = set()
    for line in Path(filename).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = row["id"]
        if task_id in seen:
            raise ValueError(f"Duplicate dataset id: {task_id}")
        seen.add(task_id)
        name = task_dir_name(task_id)
        if args.id and task_id != args.id:
            continue
        if args.harbor_task_name and not fnmatchcase(name, args.harbor_task_name):
            continue
        if args.harbor_exclude_task and fnmatchcase(name, args.harbor_exclude_task):
            continue
        ids.append(task_id)
    if args.harbor_n_tasks is not None:
        ids = ids[: args.harbor_n_tasks]
    if not ids:
        raise ValueError("No dataset tasks match the Harbor selection")
    return ids


def resource_settings():
    """Harbor uses one shared container; represent caps without silently rounding."""
    limits = [
        parse_memory_limit(config.get(key), key)
        for key in ("DOCKER_AGENT_MEMORY_LIMIT", "DOCKER_HARNESS_MEMORY_LIMIT")
    ]
    active = {value for value in limits if value is not None}
    if len(active) > 1:
        raise ValueError(
            "Harbor shares one container: set equal agent/harness memory limits or configure only one"
        )
    memory_mb = 2048  # Harbor 0.1.44 default, made explicit in each exported task.
    if active:
        value = active.pop()
        if value % (1024**2) or value < 6 * 1024**2:
            raise ValueError(
                "Harbor memory limits must be whole MiB and at least 6 MiB (e.g. 512m or 12g)"
            )
        memory_mb = value // (1024**2)
    settings = {
        "agent_timeout_sec": config.get("DOCKER_TIMEOUT_AGENT"),
        "verifier_timeout_sec": config.get("DOCKER_TIMEOUT"),
        "memory_mb": memory_mb,
        "cpus": 1,
        "storage_mb": 10240,
    }
    for key in ("agent_timeout_sec", "verifier_timeout_sec"):
        value = settings[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Harbor {key} must be a positive finite timeout")
    return settings


def configure_tasks(task_dirs, settings):
    for task_dir in task_dirs:
        (task_dir / "task.toml").write_text(
            'version = "1.0"\n\n[agent]\n'
            f"timeout_sec = {settings['agent_timeout_sec']}\n\n[verifier]\n"
            f"timeout_sec = {settings['verifier_timeout_sec']}\n\n[environment]\n"
            f"memory_mb = {settings['memory_mb']}\ncpus = {settings['cpus']}\n"
            f"storage_mb = {settings['storage_mb']}\nallow_internet = true\n",
            encoding="utf-8",
        )


def agent_kwargs(values):
    result = {}
    for item in values:
        key, separator, value = item.partition("=")
        if not separator or not key or key in result:
            raise ValueError("Harbor agent kwargs must be distinct KEY=VALUE entries")
        try:
            result[key] = json.loads(value)
        except json.JSONDecodeError:
            result[key] = value
    return result


def build_job_config(args, task_dirs, jobs_dir, job_name):
    agent = {"kwargs": agent_kwargs(args.harbor_agent_kwarg)}
    if args.harbor_agent_import_path:
        agent["import_path"] = args.harbor_agent_import_path
    else:
        agent["name"] = args.harbor_agent or args.agent
    if args.harbor_model or args.model:
        agent["model_name"] = args.harbor_model or args.model
    return {
        "job_name": job_name,
        "jobs_dir": str(jobs_dir.resolve()),
        "n_attempts": args.harbor_n_attempts,
        "timeout_multiplier": 1.0,
        "orchestrator": {
            "n_concurrent_trials": args.harbor_n_concurrent,
            "retry": {"max_retries": 0},
        },
        "environment": {"type": "docker", "delete": True},
        "verifier": {"disable": False},
        "agents": [agent],
        "datasets": [],
        "tasks": [{"path": str(task.resolve())} for task in task_dirs],
    }


def harbor_prefix(args):
    if args.harbor_executable:
        return [args.harbor_executable]
    return [
        "uvx",
        "--from",
        f"harbor=={HARBOR_VERSION}",
        "--with",
        f"daytona=={DAYTONA_VERSION}",
        "harbor",
    ]


def require_harbor_version(command):
    try:
        result = subprocess.run(
            [*command, "--version"],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            f"Cannot start Harbor. Install uv or use --harbor-executable with Harbor {HARBOR_VERSION}"
        ) from error
    if result.returncode or result.stdout.strip() != HARBOR_VERSION:
        raise RuntimeError(
            f"This adapter requires Harbor {HARBOR_VERSION}; CLI reported {result.stdout.strip()!r}"
        )


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def fresh_directory(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(
            f"Use a fresh Harbor output directory; refusing to overwrite {path}"
        )


def write_imported_reports(imported, prefix, filename, pass_k, provenance):
    from src.report import Report
    from src.runner_provenance import get_runner_provenance
    from run_reporter import ResultParser, validate_k_threshold

    n_samples = len(imported.samples)
    validate_k_threshold(pass_k, n_samples)
    # Preflight all output locations before writing anything.
    targets = [prefix / "harbor_import.json"]
    sample_dirs = (
        [prefix]
        if n_samples == 1
        else [prefix / f"sample_{i:03d}" for i in range(n_samples)]
    )
    for directory in sample_dirs:
        targets += [directory / "raw_result.json", directory / "report.json"]
    if n_samples > 1:
        targets += [prefix / "composite_report.json"]
    if any(path.exists() for path in targets):
        raise ValueError("Harbor reports already exist; select a fresh output prefix")
    sample_reports = []
    for index, (raw, directory) in enumerate(zip(imported.samples, sample_dirs)):
        write_json(directory / "raw_result.json", raw)
        report = Report(
            raw,
            prefix=str(directory),
            dataset_path=str(filename),
            golden_mode=False,
            model_agent=provenance.get("model_agent", "harbor"),
        )
        report.categories["metadata"]["harbor"] = provenance
        report.categories["sample_index"] = index
        # sample_index is a composite-only field; standard parser expects categories elsewhere.
        sample_reports.append(report.categories)
        standalone = {
            key: value
            for key, value in report.categories.items()
            if key != "sample_index"
        }
        write_json(directory / "report.json", standalone)
    write_json(
        prefix / "harbor_import.json",
        {"metadata": provenance, "trials": imported.trials},
    )
    if n_samples == 1:
        report_path = prefix / "report.json"
    else:
        report_path = prefix / "composite_report.json"
        composite = {
            "metadata": {
                **get_runner_provenance(),
                "composite": True,
                "n_samples": n_samples,
                "k_threshold": pass_k,
                "dataset_path": str(filename),
                "model_agent": provenance.get("model_agent", "harbor"),
                "harbor": provenance,
                "sample_prefixes": [str(path) for path in sample_dirs],
            },
            "samples": sample_reports,
        }
        write_json(report_path, composite)
    parser = ResultParser(str(report_path))
    parser.load_results()
    parser.parse_results()
    if n_samples > 1:
        report_path.write_text(
            json.dumps(parser.raw_results, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    with (
        report_path.with_suffix(".txt").open("w", encoding="utf-8") as output,
        redirect_stdout(output),
    ):
        parser.print_summary()
    print(f"Imported {len(imported.trials)} Harbor trials into {report_path}")
    return report_path


def run_harbor(args, filename):
    from .cvdp import convert_dataset
    from .results import import_harbor_jobs

    prefix = Path(args.prefix).absolute()
    fresh_directory(prefix)
    selected = select_task_ids(filename, args)
    provenance = {
        "adapter_version": 2,
        "harbor_version": HARBOR_VERSION,
        "dataset_sha256": hashlib.sha256(Path(filename).read_bytes()).hexdigest(),
        "selected_ids": selected,
        "reward_threshold": args.harbor_reward_threshold,
    }
    if args.harbor_report:
        # Standalone imports may legitimately cover only a filtered subset of a dataset.
        filtered = any(
            (
                args.id,
                args.harbor_task_name,
                args.harbor_exclude_task,
                args.harbor_n_tasks,
            )
        )
        imported = import_harbor_jobs(
            [args.harbor_report],
            filename,
            args.harbor_reward_threshold,
            expected_ids=selected if filtered else None,
        )
        provenance["source_jobs"] = [str(args.harbor_report.resolve())]
        provenance["harbor_version"] = (
            None  # An external job's version is not inferred from this adapter's pin.
        )
        provenance["selected_ids"] = sorted(imported.samples[0])
        return write_imported_reports(
            imported, prefix, filename, args.harbor_pass_k, provenance
        )

    settings = resource_settings()
    output_dir = (args.harbor_output_dir or prefix / "harbor_tasks").absolute()
    fresh_directory(output_dir)
    conversion = convert_dataset(
        filename,
        output_dir,
        split=None if args.harbor_split == "auto" else args.harbor_split,
        workspace_hint=args.harbor_workspace_hint,
        task_ids=set(selected),
    )
    configure_tasks(conversion.task_dirs, settings)
    provenance["resources"] = settings
    provenance["task_manifests"] = [
        json.loads((directory / "cvdp-manifest.json").read_text(encoding="utf-8"))
        for directory in conversion.task_dirs
    ]
    write_json(output_dir / "cvdp-export.json", provenance)
    print(f"Converted {conversion.count} Harbor tasks into {output_dir}")
    if args.convert_to_harbor:
        return conversion

    job_name = (
        args.harbor_job_name
        or f"cvdp_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    )
    jobs_dir = prefix / "harbor_jobs"
    if (jobs_dir / job_name).exists():
        raise ValueError(
            "Harbor job directory already exists; choose a fresh job/export location"
        )
    job_config = build_job_config(args, conversion.task_dirs, jobs_dir, job_name)
    config_path = prefix / "harbor_job.json"
    write_json(config_path, job_config)
    command = [*harbor_prefix(args), "run", "--config", str(config_path)]
    print(f"Harbor command: {shlex.join(command)}")
    if args.harbor_dry_run:
        print("Dry run complete; tasks and config exported without executing Harbor")
        return config_path
    require_harbor_version(harbor_prefix(args))
    result = subprocess.run(command, check=False)
    provenance.update(
        {
            "model_agent": f"harbor:{args.harbor_agent or args.agent or args.harbor_agent_import_path}",
            "model": args.harbor_model or args.model,
            "job_config": str(config_path),
            "harbor_exit_code": result.returncode,
        }
    )
    job_dir = jobs_dir / job_name
    try:
        imported = import_harbor_jobs(
            [job_dir],
            filename,
            args.harbor_reward_threshold,
            expected_ids=selected,
            expected_attempts=args.harbor_n_attempts,
        )
    except (ValueError, OSError) as error:
        if result.returncode:
            raise RuntimeError(
                f"Harbor exited with status {result.returncode}; unable to import complete "
                f"trial results from {job_dir}: {error}"
            ) from error
        raise
    report_path = write_imported_reports(
        imported, prefix, filename, args.harbor_pass_k, provenance
    )
    if result.returncode:
        raise RuntimeError(
            f"Harbor exited with status {result.returncode}; recovered trial reports are at {report_path}"
        )
    return report_path
