# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import Harbor trials without dropping failed or repeated attempts.

Each returned sample contains exactly one outcome per observed task. Within a
task, attempts are ordered by their stable trial identity; that ordering does
not assert which attempts across different tasks ran together. Per-task Pass@k
depends only on the preserved outcomes, not on this ordering.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass
class HarborImportResult:
    """Raw CVDP samples and complete trial provenance, with zero-based indices."""

    samples: list[dict]
    trials: list[dict]


def _json_safe(value: Any) -> Any:
    """Keep invalid nonfinite source values inspectable in valid output JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _read_json(path: Path) -> tuple[Any, str | None, list[str]]:
    """Return parsed JSON, original text, and explicit read/parse diagnostics."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        return None, None, [f"Cannot read {path.name}: {error}"]
    try:
        return _json_safe(json.loads(text)), text, []
    except (json.JSONDecodeError, ValueError) as error:
        return None, text, [f"Malformed {path.name}: {error}"]


def _mapping(value: Any, field: str, diagnostics: list[str]) -> dict:
    """Treat nullable Harbor sections as absent and flag malformed sections."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        diagnostics.append(f"Harbor {field} must be an object or null")
        return {}
    return value


def _task_name(
    trial_dir: Path, result: dict, diagnostics: list[str], trial_config: dict
) -> tuple[str, bool]:
    """Resolve task metadata without silently accepting conflicting paths."""
    task = _mapping(result.get("task_id"), "task_id", diagnostics)
    config = _mapping(result.get("config"), "config", diagnostics)
    configured_task = _mapping(config.get("task"), "config.task", diagnostics)
    saved_task = _mapping(trial_config.get("task"), "config.json task", diagnostics)
    paths = [
        task.get("path"),
        configured_task.get("path"),
        saved_task.get("path"),
        result.get("task_name"),
    ]
    names = set()
    for path in paths:
        if path is None:
            continue
        if not isinstance(path, str) or not path.strip():
            diagnostics.append("Harbor task path/name must be a nonempty string")
            continue
        names.add(Path(path).name.lower())
    if len(names) > 1:
        raise ValueError(f"Conflicting task identities in {trial_dir}: {sorted(names)}")
    return (
        (next(iter(names)), True)
        if names
        else (trial_dir.name.rsplit("__", 1)[0].lower(), False)
    )


def _trial_identity(
    trial_dir: Path, result: dict, diagnostics: list[str]
) -> tuple[str, str]:
    """Prefer Harbor's trial UUID, then recorded trial name, then directory name."""
    for field in ("id", "trial_name"):
        value = result.get(field)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():
            return ("id" if field == "id" else "name", value)
        diagnostics.append(f"Harbor {field} must be a nonempty string")
    return "name", trial_dir.name


def _execution_time(verifier: dict, diagnostics: list[str]) -> float:
    """Read optional verifier timing, retaining invalid timing as diagnostics."""
    start, finish = verifier.get("started_at"), verifier.get("finished_at")
    if start is None or finish is None:
        return 0.0
    try:
        started = datetime.datetime.fromisoformat(start.replace("Z", "+00:00"))
        finished = datetime.datetime.fromisoformat(finish.replace("Z", "+00:00"))
        return max((finished - started).total_seconds(), 0.0)
    except (AttributeError, TypeError, ValueError) as error:
        diagnostics.append(f"Invalid Harbor verifier timing: {error}")
        return 0.0


def _read_trial(
    trial_dir: Path,
    dataset_index: dict,
    reward_threshold: float,
    expected_ids: set[str] | None,
) -> tuple[str, dict, dict]:
    """Produce one raw outcome and provenance record, preserving all failures."""
    parsed_result, result_text, diagnostics = _read_json(trial_dir / "result.json")
    result = _mapping(parsed_result, "result", diagnostics)
    if parsed_result is None and not diagnostics:
        diagnostics.append("Harbor result.json must contain an object")
    trial_config, config_text = None, None
    if (trial_dir / "config.json").exists():
        trial_config, config_text, config_diagnostics = _read_json(
            trial_dir / "config.json"
        )
        diagnostics.extend(config_diagnostics)
    config = _mapping(trial_config, "config.json", diagnostics)
    task_name, explicit_name = _task_name(trial_dir, result, diagnostics, config)
    if (
        task_name not in dataset_index
        and not explicit_name
        and expected_ids is not None
        and len(task_name) == 32
    ):
        # Harbor 0.1.44 truncates the directory's task name to 32 characters.
        # Only recover it when the caller's expected selection is unambiguous.
        matches = [
            name
            for name, item in dataset_index.items()
            if name[:32] == task_name and item["id"] in expected_ids
        ]
        if len(matches) == 1:
            task_name = matches[0]
    if task_name not in dataset_index:
        raise ValueError(
            f"Unknown Harbor task {task_name!r} in {trial_dir}; "
            "unexpected tasks outside the selected dataset cannot be discarded"
        )
    metadata = dataset_index[task_name]
    identity = _trial_identity(trial_dir, result, diagnostics)
    verifier_result = _mapping(
        result.get("verifier_result"), "verifier_result", diagnostics
    )
    verifier = _mapping(result.get("verifier"), "verifier", diagnostics)

    reward_text = None
    rewards = verifier_result.get("rewards")
    reward_source = "result.json:verifier_result.rewards"
    if rewards is None:
        rewards, reward_text, reward_diagnostics = _read_json(
            trial_dir / "verifier" / "reward.json"
        )
        diagnostics.extend(reward_diagnostics)
        reward_source = "verifier/reward.json"
    reward_mapping = _mapping(rewards, "rewards", diagnostics)
    reward = reward_mapping.get("reward")
    score = None
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        diagnostics.append("Harbor reward must be a finite number in [0, 1]")
    elif not 0 <= reward <= 1 or not math.isfinite(reward):
        diagnostics.append(
            f"Harbor reward is outside the finite [0, 1] range: {reward!r}"
        )
    else:
        score = float(reward)

    warnings = []
    exception = result.get("exception_info")
    if exception is not None and not isinstance(exception, dict):
        diagnostics.append("Harbor exception_info must be an object or null")
    elif exception:
        message = "Harbor trial exception: " + json.dumps(exception, sort_keys=True)
        if exception.get("exception_type") == "AgentTimeoutError":
            # Harbor still runs verification after an agent timeout. Like the
            # native runner, score the completed harness and retain agent status.
            warnings.append(message)
            # Harbor preserves its first exception even if verification later
            # fails. A reward file alone cannot prove that verification finished.
            if reward_source != "result.json:verifier_result.rewards":
                diagnostics.append(
                    "Harbor verifier did not complete after agent timeout; "
                    "a fallback reward file is not an authoritative result"
                )
        else:
            diagnostics.append(message)
    execution = _execution_time(verifier, diagnostics)
    failed = bool(diagnostics) or score is None or score < reward_threshold
    if not diagnostics and failed:
        diagnostics.append(
            f"Harbor reward {score} is below threshold {reward_threshold}"
        )
    logfile = trial_dir / "verifier" / "test-stdout.txt"
    if not logfile.is_file():
        logfile = trial_dir / "verifier" / "reward.json"
    record = {
        "task_id": metadata["id"],
        "task_name": task_name,
        "job_dir": str(trial_dir.parent),
        "trial_dir": str(trial_dir),
        "identity_kind": identity[0],
        "identity": identity[1],
        "trial_result": parsed_result,
        "result_json": result_text,
        "trial_config": trial_config,
        "config_json": config_text,
        "rewards": rewards,
        "reward_source": reward_source,
        "reward_json": reward_text,
        "diagnostics": diagnostics,
        "warnings": warnings,
        "failed": failed,
    }
    outcome = {
        "category": metadata["category"],
        "difficulty": metadata["difficulty"],
        "tests": [
            {
                "result": int(failed),
                "log": str(logfile) if logfile.is_file() else None,
                "error_msg": "; ".join(diagnostics + warnings)
                if diagnostics or warnings
                else None,
                "execution": execution,
                "harbor_score": score,
                "harbor_rewards": rewards,
                "harbor_trial": record,
            }
        ],
        "errors": int(failed),
    }
    if warnings:
        # Standard reports retain native-style agent status even when the
        # verifier passes; passing-test summaries omit test error_msg fields.
        outcome.update(agent_status="timeout", agent_error="; ".join(warnings))
    return metadata["id"], outcome, record


def import_harbor_jobs(
    job_dirs: Iterable[str | Path],
    dataset_path: str | Path,
    reward_threshold: float = 1.0,
    *,
    expected_ids: Iterable[str] | None = None,
    expected_attempts: int | None = None,
) -> HarborImportResult:
    """Import balanced attempts; reject ambiguous identity or incomplete runs.

    ``expected_ids`` and ``expected_attempts`` should describe a runner's actual
    selection. Omit them only for standalone imports of intentionally filtered
    jobs. Missing or extra observations are errors, never invented successes or
    failures. Present trials without usable rewards remain failed observations.
    """
    if (
        isinstance(reward_threshold, bool)
        or not isinstance(reward_threshold, (int, float))
        or not 0 < reward_threshold <= 1
        or not math.isfinite(reward_threshold)
    ):
        raise ValueError("Harbor reward_threshold must be finite and in (0, 1]")
    if expected_attempts is not None and (
        isinstance(expected_attempts, bool)
        or not isinstance(expected_attempts, int)
        or expected_attempts < 1
    ):
        raise ValueError("Harbor expected_attempts must be a positive integer")

    # Local import keeps the converter's compatibility shim free of cycles.
    from .cvdp import load_dataset_index

    expected = set(expected_ids) if expected_ids is not None else None
    if expected is not None and not expected:
        raise ValueError(
            "Harbor expected_ids must be a nonempty subset of dataset task IDs"
        )
    dataset_index = load_dataset_index(dataset_path, task_ids=expected)
    known_ids = {metadata["id"] for metadata in dataset_index.values()}
    if expected is not None and (not expected or not expected <= known_ids):
        raise ValueError(
            "Harbor expected_ids must be a nonempty subset of dataset task IDs"
        )
    jobs = sorted(Path(path).resolve() for path in job_dirs)
    if len(set(jobs)) != len(jobs):
        raise ValueError("Duplicate Harbor job directory supplied")
    attempts: dict[str, list[tuple[dict, dict]]] = {}
    identities: dict[tuple[str, str], str] = {}
    agent_signatures = set()
    for job in jobs:
        if not job.is_dir():
            raise ValueError(f"Harbor job directory does not exist: {job}")
        for trial_dir in sorted(job.iterdir()):
            if not trial_dir.is_dir():
                continue
            # Administrative directories are not trials. Keep this allowlist
            # narrow, and never skip one carrying task identity or trial files.
            if (
                trial_dir.name in {".cache", ".harbor", "__pycache__", "logs"}
                and trial_dir.name not in dataset_index
                and not any(
                    (trial_dir / name).exists()
                    for name in ("result.json", "config.json", "verifier")
                )
            ):
                continue
            task_id, outcome, record = _read_trial(
                trial_dir, dataset_index, reward_threshold, expected
            )
            # A composite must not pool outcomes from different agents/models.
            result_data = record.get("trial_result")
            agent_info = (
                result_data.get("agent_info") if isinstance(result_data, dict) else None
            )
            if isinstance(agent_info, dict) and agent_info:
                agent_signatures.add(json.dumps(agent_info, sort_keys=True))
                if len(agent_signatures) > 1:
                    raise ValueError(
                        "Harbor import contains different agents/models; import each agent's trials separately"
                    )
            identity = (record["identity_kind"], record["identity"])
            if identity in identities:
                raise ValueError(
                    f"Duplicate Harbor trial identity {identity[1]!r}: "
                    f"{identities[identity]} and {trial_dir}"
                )
            identities[identity] = str(trial_dir)
            attempts.setdefault(task_id, []).append((outcome, record))
    if not attempts:
        raise ValueError("No Harbor trial outcomes found")
    if expected is not None and set(attempts) != expected:
        raise ValueError(
            f"Harbor task selection mismatch: missing={sorted(expected - set(attempts))}, "
            f"unexpected={sorted(set(attempts) - expected)}"
        )
    counts = {task_id: len(trials) for task_id, trials in attempts.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(
            f"Unequal Harbor attempt counts; no trials can be discarded or invented: {counts}"
        )
    n_samples = next(iter(counts.values()))
    if expected_attempts is not None and n_samples != expected_attempts:
        raise ValueError(
            f"Harbor attempt count mismatch: expected {expected_attempts}, observed {n_samples}"
        )

    samples = [{} for _ in range(n_samples)]
    records = []
    for task_id in sorted(attempts):
        ordered = sorted(
            attempts[task_id],
            key=lambda pair: (pair[1]["identity_kind"], pair[1]["identity"]),
        )
        for sample_index, (outcome, record) in enumerate(ordered):
            record["sample_index"] = sample_index
            samples[sample_index][task_id] = outcome
            records.append(record)
    return HarborImportResult(samples=samples, trials=records)


def build_raw_results_from_harbor_job(
    job_dir: str | Path,
    dataset_path: str | Path,
    reward_threshold: float = 1.0,
) -> dict:
    """Compatibility API for exactly one attempt; repeated trials need samples."""
    result = import_harbor_jobs([job_dir], dataset_path, reward_threshold)
    if len(result.samples) != 1:
        raise ValueError(
            "Multiple Harbor attempts require import_harbor_jobs; a single raw_result would lose trials"
        )
    return result.samples[0]
