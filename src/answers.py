# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Legacy file-map replay. Text completions use the separate local_import API."""

import json
from pathlib import Path

from .preparation import (
    is_repository_task,
    output_paths,
    read_dataset,
    task_workspace_key,
    validate_datapoint_files,
    validate_files,
)


def load_answers(filename, dataset, issue=None):
    """Validate the whole input before constructing any workspace."""
    records = {}
    with open(filename, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            label = f"Answers line {number}"
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{label}: invalid JSON") from error
            if not isinstance(entry, dict) or len(entry) != 1:
                raise ValueError(
                    f"{label}: expected one task ID mapped to input/output files"
                )
            identifier, record = next(iter(entry.items()))
            task_workspace_key(identifier)
            if identifier not in dataset:
                raise ValueError(f"{label}: task {identifier!r} is not in the dataset")
            if identifier in records:
                raise ValueError(f"{label}: duplicate task {identifier!r}")
            if is_repository_task(dataset[identifier]):
                raise ValueError(
                    f"{label}: heavy repository replay is unsupported by --answers; a file map is not a repository snapshot"
                )
            if not isinstance(record, dict) or not {"input", "output"} <= record.keys():
                raise ValueError(f"{label}: expected input and output file mappings")
            row = dataset[identifier]
            validate_datapoint_files(row)
            original = row.get("context", row.get("input", {}).get("context", {}))
            validate_files(
                record["input"],
                f"{label} input",
                nullable={
                    name for name in output_paths(row) if original.get(name) is None
                },
            )
            validate_files(record["output"], f"{label} output")
            missing = {
                name for name, text in original.items() if text is not None
            } - record["input"].keys()
            if missing:
                raise ValueError(
                    f"{label}: missing starter files in input: {', '.join(sorted(missing))}"
                )
            records[identifier] = record
    if not records:
        raise ValueError("Answers file contains no records")
    if issue is not None:
        if issue not in records:
            raise ValueError(f"Selected task {issue!r} has no answer record")
        return {issue: records[issue]}
    return records


def preflight_answers(args):
    """Reject malformed replay before model creation, Docker, or report setup."""
    conflicts = [
        name
        for name in (
            "agent",
            "no_patch",
            "regenerate_report",
            "force_agentic",
            "force_copilot",
            "force_agentic_include_golden",
            "force_agentic_include_harness",
            "copilot_refine",
            "prompts_responses_file",
            "repo_url",
            "commit_hash",
        )
        if getattr(args, name, None)
    ]
    if conflicts:
        raise ValueError(
            "--answers cannot be combined with "
            + ", ".join("--" + name.replace("_", "-") for name in conflicts)
        )
    dataset = read_dataset(args.filename.replace('"', "").replace("'", ""))
    return load_answers(args.answers, dataset, args.id)


def reject_replay_cache(prefix):
    """Prevent later golden/model runs from relabeling or mixing saved replay."""
    path = Path(prefix) / "raw_result.json"
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            results = json.load(stream)
        if isinstance(results, dict) and any(
            isinstance(value, dict) and value.get("metadata", {}).get("answers_replay")
            for value in results.values()
        ):
            raise ValueError(
                "This prefix contains answers replay results; use a fresh prefix for another evaluation"
            )


def replay_answers(benchmark, filename, issue=None):
    """Prepare and grade only supplied tasks, without generating new candidates."""
    processor = benchmark.repo
    processor.process_json()
    records = load_answers(filename, processor.context, issue)
    root = Path(processor.prefix)
    # Refuse cached scores and old workspace files instead of mixing candidates.
    if any((root / name).exists() for name in ("raw_result.json", "report.json")):
        raise ValueError(
            "--answers requires a fresh output prefix; existing reports found"
        )
    for identifier in records:
        parts = identifier.split("_")
        workspace = (
            root / ("cvdp_" + "_".join(parts[1:-1])) / "harness" / str(int(parts[-1]))
        )
        if workspace.exists() and any(workspace.iterdir()):
            raise ValueError(
                f"{identifier}: --answers requires a fresh workspace/output prefix"
            )
    processor.context = {key: processor.context[key] for key in records}
    processor.files = {}
    processor.runs = {}
    processor.golden = benchmark.golden = False
    for identifier, record in records.items():
        obj, repo = processor.set_repo(identifier, record)
        processor.runs[identifier] = {
            "obj": obj,
            "repo": repo,
            "input": record["input"],
            "output": record["output"],
        }
    results = processor.all_run(benchmark.model)
    for result in results.values():
        result.setdefault("metadata", {}).update(
            {
                "golden_mode": False,
                "model_agent": "answers_replay",
                "answers_replay": True,
            }
        )
    root.mkdir(parents=True, exist_ok=True)
    with (root / "raw_result.json").open("w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
    return results[issue] if issue is not None else results
