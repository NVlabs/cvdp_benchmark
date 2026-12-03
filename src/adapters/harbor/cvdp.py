# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export supported standard and local-repository CVDP tasks to Harbor.

Compose is deliberately not emulated generally. Unsupported execution semantics
fail during export, before a Harbor job can spend resources on invalid grading.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from dotenv.parser import parse_stream

from src.config_manager import config
from src.constants import CODE_GEN_CATEGORIES, VERIF_EDA_CATEGORIES

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STANDARD_DIRS = ("rtl", "verif", "docs", "rundir")
SUPPORTED_CATEGORIES = set(CODE_GEN_CATEGORIES) - set(VERIF_EDA_CATEGORIES)
CODE_ROOT = "/sandbox/workspace/code"
TEST_ROOT = "/tests"
PLAN_NAME = ".harbor_verifier_plan.json"
RESERVED_TEST_FILES = {"test.sh", "verifier.py", PLAN_NAME, ".harbor_verifier_plan"}
PATH_REWRITES = (
    ("/code/src", "/tests/src"),
    ("/code", CODE_ROOT),
    ("/src", "/tests/src"),
    ("/rundir", f"{CODE_ROOT}/rundir"),
)


@dataclass
class HarborConversionResult:
    output_dir: Path
    split: str
    count: int = 0
    task_dirs: list[Path] = field(default_factory=list)
    task_ids: list[str] = field(default_factory=list)


def ensure_dict(value: Any) -> dict:
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def task_dir_name(task_id: str) -> str:
    if not isinstance(task_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", task_id
    ):
        raise ValueError(f"Unsafe CVDP task id: {task_id!r}")
    name = re.sub(r"^cvdp_agentic_", "", task_id).lower()
    if not name:
        raise ValueError("Task directory name cannot be empty")
    return name


def split_name(name: str) -> str:
    return (
        "commercial"
        if "commercial" in name and "no_commercial" not in name
        else "no_commercial"
    )


def _categories(value: Any) -> list:
    value = json.loads(value) if isinstance(value, str) else value
    if not isinstance(value, list):
        raise ValueError("categories must be a list")
    return value


def extract_category(categories: Any) -> str:
    found = [
        item
        for item in _categories(categories)
        if isinstance(item, str) and re.fullmatch(r"cid[0-9]{3}", item)
    ]
    if len(found) != 1:
        raise ValueError("Exactly one cidXXX category is required")
    return found[0]


def extract_difficulty(categories: Any) -> str:
    found = [
        item for item in _categories(categories) if item in ("easy", "medium", "hard")
    ]
    return found[0] if found else "medium"


def validate_task_metadata(row: dict) -> dict:
    """Validate public task identity without inspecting reference answers."""
    task_id = row.get("id")
    name = task_dir_name(task_id)
    category = extract_category(row.get("categories"))
    heavy = task_id.startswith("cvdp_agentic_heavy_")
    if "heavy" in task_id.lower() and not heavy:
        raise ValueError("Heavy tasks must use the agentic heavy task identity")
    context = ensure_dict(row.get("context"))
    if "input" in row:
        context = ensure_dict(ensure_dict(row["input"]).get("context"))
    if heavy:
        # Imports validate identity without opening a repository or inspecting
        # reference patches. Export resolves the local repository separately.
        if "input" in row or set(context) != {"repo", "commit"}:
            raise ValueError("Heavy agentic context must contain only repo and commit")
        if not isinstance(context["repo"], str) or not context["repo"].strip():
            raise ValueError("Heavy context requires a nonempty repository reference")
        if not isinstance(context["commit"], str) or not re.fullmatch(
            r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", context["commit"]
        ):
            raise ValueError("Heavy context requires a full commit hash")
    elif any(key in context for key in ("repo", "commit")):
        raise ValueError(
            f"{task_id}: repository/commit context is unsupported by Harbor"
        )
    if int(category[3:]) not in SUPPORTED_CATEGORIES:
        raise ValueError(
            f"{task_id}: category {category} is unsupported; only noncommercial binary code generation is supported"
        )
    return {
        "id": task_id,
        "task_name": name,
        "category": category,
        "difficulty": extract_difficulty(row["categories"]),
        "workspace_kind": "heavy" if heavy else "standard",
    }


def _safe_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"Unsafe task file path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError(f"Unsafe task file path: {value!r}")
    return str(path)


def _files(value: Any, *, harness: bool = False) -> dict[str, str]:
    files = ensure_dict(value)
    if harness and "files" in files:
        if set(files) != {"files"}:
            raise ValueError("Unsupported mixed harness files/metadata object")
        files = ensure_dict(files["files"])
    result = {}
    for name, content in files.items():
        name = _safe_path(name)
        if content is None:
            continue
        if not isinstance(content, str):
            raise ValueError(f"File {name!r} must contain text")
        if harness and (
            name in RESERVED_TEST_FILES or name.split("/")[0] in RESERVED_TEST_FILES
        ):
            raise ValueError(
                f"Harness path collides with generated verifier file: {name}"
            )
        if not harness and name in STANDARD_DIRS:
            raise ValueError(f"Context path collides with workspace directory: {name}")
        result[name] = content
    for name in result:
        if any(
            str(parent) in result
            for parent in PurePosixPath(name).parents
            if str(parent) != "."
        ):
            raise ValueError(f"File/directory collision in task files: {name}")
    return result


def row_to_harbor_fields(row: dict) -> tuple[dict, dict, str]:
    if "input" in row:
        source = ensure_dict(row["input"])
    elif "context" in row and "prompt" in row:
        source = row
    else:
        raise ValueError(f"Unsupported CVDP row shape: {row.get('id')}")
    prompt = source.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Task prompt must be nonempty text")
    return (
        _files(source.get("context")),
        _files(row.get("harness"), harness=True),
        prompt,
    )


def remap_harness_paths(value: str) -> str:
    for old, new in PATH_REWRITES:
        # HDL tools commonly attach paths to flags (-I/code/rtl, -y/code/rtl).
        # Keep the token boundary so ../src and -I../rtl remain relative.
        value = re.sub(
            r"(?<![\w/\.~-])(?P<option>--?[A-Za-z][A-Za-z0-9_-]*)?"
            + re.escape(old)
            + r"(?=/|$|[\s'\"])",
            lambda match: (match.group("option") or "") + new,
            value,
        )
    return value


def normalize_instruction_paths(prompt: str) -> str:
    return prompt.replace("/code/", "")


def build_workspace_hint(prompt: str, output_paths: list[str] | None = None) -> str:
    """Use only public layout and explicitly supplied public output filenames."""
    lines = [
        "",
        "## Workspace layout",
        "",
        "Work in `/sandbox/workspace/code`.",
        "Public project directories are `docs/`, `rtl/`, `verif/`, and `rundir/`.",
    ]
    paths = [path for path in (output_paths or []) if path not in prompt]
    if paths:
        lines += ["", "Requested output files:"] + [f"- `{path}`" for path in paths]
    return "\n".join(lines)


def _compose_literal(value: str) -> str:
    """Support Compose escaped dollars; reject dependence on host interpolation."""
    sentinel = "\x00"
    if sentinel in value:
        raise ValueError("NUL bytes are unsupported")
    value = value.replace("$$", sentinel)
    if re.search(r"\$(?:[A-Za-z_]|\{)", value):
        raise ValueError(
            "Compose variable interpolation is unsupported; use literal values or escape dollars as $$"
        )
    return value.replace(sentinel, "$")


def parse_env_file(content: str, *, remap_paths: bool = True) -> dict[str, str]:
    """Parse dotenv values as data, never as shell commands.

    Single-quoted values are literal. Interpolated unquoted/double-quoted values
    are rejected because Harbor must not silently import the exporter's host env.
    """
    result = {}
    for binding in parse_stream(io.StringIO(content)):
        if binding.error:
            raise ValueError(f"Invalid dotenv syntax at line {binding.original.line}")
        if binding.key is None:
            continue
        if (
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", binding.key)
            or binding.value is None
        ):
            raise ValueError("env_file must define literal KEY=value entries")
        raw = re.sub(
            r"^\s*(?:export\s+)?[^=]*=\s*", "", binding.original.string, count=1
        )
        value = (
            binding.value if raw.startswith("'") else _compose_literal(binding.value)
        )
        result[binding.key] = remap_harness_paths(value) if remap_paths else value
    return result


def _inline_environment(value: Any, *, remap_paths: bool = True) -> dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, list):
        entries = {}
        for item in value:
            if not isinstance(item, str) or "=" not in item:
                raise ValueError("Compose environment cannot inherit host variables")
            key, val = item.split("=", 1)
            entries[key] = val
    elif isinstance(value, dict):
        entries = value
    else:
        raise ValueError("Compose environment must be a mapping or KEY=value list")
    result = {}
    for key, val in entries.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError("Invalid environment key")
        if (
            val is None
            or isinstance(val, bool)
            or not isinstance(val, (str, int, float))
        ):
            raise ValueError(
                f"Environment {key} must have a literal string or numeric value"
            )
        literal = _compose_literal(str(val))
        result[key] = remap_harness_paths(literal) if remap_paths else literal
    return result


def configured_docker_image(split: str) -> str:
    if split != "no_commercial":
        raise ValueError("Only no_commercial Harbor exports are supported")
    return config.get("OSS_SIM_IMAGE")


def _image(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Compose image must name the configured OSS image")
    images = {
        "__OSS_SIM_IMAGE__": config.get("OSS_SIM_IMAGE"),
        "__OSS_PNR_IMAGE__": config.get("OSS_PNR_IMAGE"),
    }
    if value in images:
        value = images[value]
    if (
        value not in images.values()
        or not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@-]*", value)
    ):
        raise ValueError("Only the configured OSS_SIM_IMAGE/OSS_PNR_IMAGE is supported")
    return value


def _dockerfile(
    harness: dict, *, remap_paths: bool = True
) -> tuple[str, dict[str, str]]:
    content = harness.get("Dockerfile")
    if not content:
        raise ValueError("Compose build requires a Dockerfile")
    image = None
    environment = {}
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        op, _, arguments = line.partition(" ")
        op = op.upper()
        if op == "FROM" and image is None:
            image = _image(arguments.strip())
        elif op == "WORKDIR":
            # Native Repository.docker_cmd overrides Dockerfile WORKDIR.
            if not arguments.startswith("/") or "$" in arguments:
                raise ValueError(
                    "Only literal absolute Dockerfile WORKDIR is supported"
                )
        elif op == "ENV":
            fields = shlex.split(arguments)
            if (
                not fields
                or any("=" not in item for item in fields)
                or "$" in arguments
            ):
                raise ValueError(
                    "Only literal Dockerfile ENV KEY=value syntax is supported"
                )
            environment.update(_inline_environment(fields, remap_paths=remap_paths))
        elif op == "COPY":
            fields = (
                json.loads(arguments)
                if arguments.startswith("[")
                else shlex.split(arguments)
            )
            if (
                len(fields) != 2
                or fields[0].rstrip("/").removeprefix("./") != "src"
                or fields[1].rstrip("/") not in ("/src", "/code/src")
            ):
                raise ValueError(
                    "Only Dockerfile COPY src/ to /src/ or /code/src/ is supported"
                )
            # Hidden src is supplied by Harbor after the agent, never baked in.
        else:
            raise ValueError(f"Unsupported Dockerfile instruction: {op}")
    if image is None:
        raise ValueError("Dockerfile must have one configured OSS FROM image")
    return image, environment


def _validate_volumes(volumes: Any, *, heavy: bool = False) -> list[dict]:
    if volumes is None:
        return []
    if not isinstance(volumes, list):
        raise ValueError("Compose volumes must be a list")
    standard = {(f"./{root}", f"/code/{root}") for root in (*STANDARD_DIRS, "src")}
    standard |= {("./src", "/src"), ("./rundir", "/rundir")}
    if heavy:
        # Native replaces Compose /code mounts with the complete repository.
        # Some wrapper harnesses also declare this legacy nested external
        # mount. Repository.restore_files removes it before native execution;
        # accept the declaration without resolving or mounting its host source.
        standard |= {
            ("./external", "/code"),
            (".", "/code"),
            ("../../external", "/code/external"),
        }
    mounts = []
    for volume in volumes:
        fields = volume.split(":") if isinstance(volume, str) else []
        if len(fields) not in (2, 3):
            raise ValueError(f"Unsupported Compose volume mapping: {volume!r}")
        source, target = (value.rstrip("/") for value in fields[:2])
        mode = fields[2] if len(fields) == 3 else "rw"
        if (source, target) not in standard or mode not in ("ro", "rw"):
            raise ValueError(f"Unsupported Compose volume mapping: {volume!r}")
        # Native removes /code mounts and supplies its own writable mounts.
        # The /src read-only alias survives there, but Harbor supplies one
        # hidden source tree. Record that limitation rather than implying that
        # chmod would reproduce two aliases with different mount permissions.
        if mode == "ro" and target == "/rundir" and not heavy:
            raise ValueError("Read-only /rundir mounts are unsupported")
        mounts.append({"source": source, "target": target, "read_only": mode == "ro"})
    return mounts


def extract_verifier_plan(harness: dict, *, heavy: bool = False) -> dict:
    compose = yaml.safe_load(harness.get("docker-compose.yml", ""))
    if not isinstance(compose, dict) or set(compose) - {"services", "version"}:
        raise ValueError("Compose must contain only services and optional version")
    services = compose.get("services")
    if not isinstance(services, dict) or not services:
        raise ValueError("Compose requires at least one verifier service")
    plan = []
    selected_image = None
    allowed = {
        "image",
        "build",
        "command",
        "env_file",
        "environment",
        "working_dir",
        "volumes",
    }
    for name in services:
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", name
        ):
            raise ValueError("Invalid Compose service name")
    limitations = {"shared_container_between_services"}
    workdir_root = "/rundir" if heavy else f"{CODE_ROOT}/rundir"
    # Repository.restore_files writes Compose with yaml.dump's sorted keys.
    for name in sorted(services):
        service = services[name]
        if not isinstance(service, dict) or set(service) - allowed:
            raise ValueError(
                f"Service {name}: unsupported Compose fields {sorted(set(service or {}) - allowed)}"
            )
        environment = {}
        if "build" in service:
            build = service["build"]
            if (
                build != "."
                and build != {"context": "."}
                and build != {"context": ".", "dockerfile": "Dockerfile"}
            ):
                raise ValueError(
                    "Only Compose build of ./Dockerfile without build arguments is supported"
                )
            image, environment = _dockerfile(harness, remap_paths=not heavy)
            if "image" in service and _image(service["image"]) != image:
                raise ValueError("Compose image and Dockerfile FROM disagree")
        else:
            image = _image(service.get("image"))
        if selected_image is not None and selected_image != image:
            raise ValueError("All verifier services must use the same OSS image")
        selected_image = image
        workdir = service.get("working_dir", "/code/rundir")
        if (
            not isinstance(workdir, str)
            or not workdir.startswith("/")
            or "\x00" in workdir
        ):
            raise ValueError("Only literal absolute Compose working_dir is supported")
        _compose_literal(workdir)
        # Native docker compose run -w /code/rundir overrides this declaration.
        mounts = _validate_volumes(service.get("volumes"), heavy=heavy)
        if not heavy and any(
            mount["target"] == "/src" and mount["read_only"] for mount in mounts
        ):
            limitations.add("hidden_source_read_only_mount_not_enforced")
        env_files = service.get("env_file", [])
        if isinstance(env_files, str):
            env_files = [env_files]
        if not isinstance(env_files, list):
            raise ValueError("env_file must be a string or list of strings")
        for env_file in env_files:
            if not isinstance(env_file, str):
                raise ValueError("Extended Compose env_file options are unsupported")
            filename = _safe_path(env_file.removeprefix("./"))
            if filename not in harness:
                raise ValueError(f"Missing required env_file: {filename}")
            environment.update(parse_env_file(harness[filename], remap_paths=not heavy))
        environment.update(
            _inline_environment(service.get("environment"), remap_paths=not heavy)
        )
        # Native launcher supplies these after Compose service env settings.
        environment.update(HOME=workdir_root, XDG_CACHE_HOME=f"{workdir_root}/.cache")
        command = service.get("command")
        if isinstance(command, str):
            argv = shlex.split(_compose_literal(command))
        elif isinstance(command, list) and all(
            isinstance(item, str) for item in command
        ):
            argv = [_compose_literal(item) for item in command]
        else:
            raise ValueError(
                f"Service {name}: explicit command string or argv list is required"
            )
        if not argv or not argv[0] or any("\x00" in item for item in argv):
            raise ValueError(f"Service {name}: command must not be empty")
        plan.append(
            {
                "name": name,
                "argv": argv if heavy else [remap_harness_paths(item) for item in argv],
                "environment": environment,
                "workdir": workdir_root,
                "source_mounts": mounts,
            }
        )
    return {
        "version": 1,
        "image": selected_image,
        "services": plan,
        "workspace_kind": "heavy" if heavy else "standard",
        "execution_limitations": sorted(limitations),
    }


def _prepare_task(row: dict, split: str, workspace_hint: bool) -> dict:
    if split != "no_commercial":
        raise ValueError("Only no_commercial Harbor exports are supported")
    metadata = validate_task_metadata(row)
    heavy = metadata["workspace_kind"] == "heavy"
    if heavy:
        context = {}
        harness = _files(row.get("harness"), harness=True)
        if any(name in harness for name in ("src", "rundir")):
            raise ValueError("Heavy harness src/ and rundir/ must be directories")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Task prompt must be nonempty text")
    else:
        context, harness, prompt = row_to_harbor_fields(row)
    if not heavy and any(path.split("/")[0] == "src" for path in context):
        raise ValueError(
            "Public context cannot use src/: native CVDP reserves /code/src for the verifier"
        )
    if any(
        marker in text
        for text in harness.values()
        for marker in ("__VERIF_EDA_IMAGE__", "__LICENSE_NETWORK__")
    ):
        raise ValueError("Commercial EDA templates are unsupported")
    if heavy:
        # Native applies these substitutions when restoring hidden harness
        # files. Repository worktree bytes are copied without substitutions.
        for marker in ("OSS_SIM_IMAGE", "OSS_PNR_IMAGE"):
            value = config.get(marker)
            if value:
                harness = {
                    name: text.replace(f"__{marker}__", value)
                    for name, text in harness.items()
                }
    plan = extract_verifier_plan(harness, heavy=heavy)
    instruction = (
        prompt if heavy else normalize_instruction_paths(prompt)
    ).strip() + "\n"
    if workspace_hint:
        output_paths = []
        if "input" in row:
            # Filenames are public output contract; never read output contents.
            output_paths = [
                _safe_path(path)
                for path in ensure_dict(ensure_dict(row.get("output")).get("context"))
            ]
        if heavy:
            instruction += "\n## Workspace layout\n\nWork in `/code`, the prepared public repository.\n"
        else:
            instruction += build_workspace_hint(instruction, output_paths) + "\n"
    prepared = {
        "metadata": metadata,
        "context": context,
        "harness": harness,
        "plan": plan,
        "instruction": instruction,
    }
    if heavy:
        from .heavy import plan_repository

        # Neither reference patch values nor output values enter this path.
        prepared["repository"] = plan_repository(ensure_dict(row["context"]))
    return prepared


def _write_task(prepared: dict, output_dir: Path, split: str, source: dict) -> Path:
    metadata = prepared["metadata"]
    task_dir = output_dir / split / metadata["category"] / metadata["task_name"]
    for parent in (output_dir, output_dir / split, task_dir.parent, task_dir):
        if parent.is_symlink():
            raise ValueError(f"Export target cannot contain symlinks: {parent}")
    if task_dir.exists():
        raise ValueError(f"Task export target already exists: {task_dir}")
    task_dir.mkdir(parents=True, exist_ok=False)
    (task_dir / "instruction.md").write_text(prepared["instruction"], encoding="utf-8")
    shutil.copy2(TEMPLATES_DIR / "task.toml", task_dir / "task.toml")
    env_dir = task_dir / "environment"
    code_dir = env_dir / "workspace" / "code"
    heavy = metadata["workspace_kind"] == "heavy"
    repository = None
    if heavy:
        from .heavy import materialize_repository

        try:
            code_dir.parent.mkdir(parents=True)
            repository = materialize_repository(prepared["repository"], code_dir)
        except Exception:
            # This task directory was just created by this conversion. Never
            # leave a valid-looking task after a failed repository materialization.
            shutil.rmtree(task_dir)
            raise
    else:
        for directory in STANDARD_DIRS:
            (code_dir / directory).mkdir(parents=True, exist_ok=True)
        for name, content in prepared["context"].items():
            dest = code_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
    image = prepared["plan"]["image"]
    if heavy:
        # Native mounts hide these image paths. Clear them in the disposable
        # task image, keeping the hidden harness out until verification starts.
        dockerfile = f"FROM {image}\nRUN rm -rf /code /src /rundir && mkdir /code\nCOPY workspace/code/ /code/\nWORKDIR /code\n"
    else:
        dockerfile = (
            f"FROM {image}\nCOPY workspace/ /sandbox/workspace/\nWORKDIR {CODE_ROOT}\n"
        )
    (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    tests_dir = task_dir / "tests"
    tests_dir.mkdir()
    shutil.copy2(TEMPLATES_DIR / "test.sh", tests_dir / "test.sh")
    shutil.copy2(
        TEMPLATES_DIR / ("heavy_verifier.py" if heavy else "verifier.py"),
        tests_dir / "verifier.py",
    )
    harness_dir = tests_dir / "harness" if heavy else tests_dir
    if heavy:
        for directory in ("src", "rundir"):
            (harness_dir / directory).mkdir(parents=True)
    for name, content in prepared["harness"].items():
        if name in ("Dockerfile", "docker-compose.yml"):
            continue
        dest = harness_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            content if heavy else remap_harness_paths(content), encoding="utf-8"
        )
    (tests_dir / PLAN_NAME).write_text(
        json.dumps(prepared["plan"], indent=2) + "\n", encoding="utf-8"
    )
    (task_dir / "cvdp-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                **metadata,
                **source,
                "execution_limitations": prepared["plan"]["execution_limitations"],
                **({"repository": repository} if heavy else {}),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return task_dir


def convert_task(
    row: dict, output_dir: Path, split: str, workspace_hint: bool = False
) -> Path:
    return _write_task(
        _prepare_task(row, split, workspace_hint), Path(output_dir), split, {}
    )


def convert_dataset(
    dataset_path: str | Path,
    output_dir: str | Path,
    split: str | None = None,
    workspace_hint: bool = False,
    task_ids: set[str] | None = None,
    source_version: str | None = None,
) -> HarborConversionResult:
    """Preflight every selected row, then create fresh task directories only."""
    dataset_path, output_dir = Path(dataset_path), Path(output_dir)
    resolved_split = split or split_name(dataset_path.name)
    data = dataset_path.read_bytes()
    source = {
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "source_version": source_version,
    }
    selected = []
    names, ids = set(), set()
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("Each dataset line must contain an object")
        if task_ids is not None and row.get("id") not in task_ids:
            continue
        prepared = _prepare_task(row, resolved_split, workspace_hint)
        metadata = prepared["metadata"]
        if metadata["id"] in ids or metadata["task_name"] in names:
            raise ValueError(f"Duplicate or colliding task identity: {metadata['id']}")
        ids.add(metadata["id"])
        names.add(metadata["task_name"])
        target = (
            output_dir / resolved_split / metadata["category"] / metadata["task_name"]
        )
        if target.exists() or target.is_symlink():
            raise ValueError(f"Task export target already exists: {target}")
        selected.append(prepared)
    if task_ids is not None and ids != task_ids:
        raise ValueError(
            f"Requested task IDs missing from dataset: {sorted(task_ids - ids)}"
        )
    if not selected:
        raise ValueError("No tasks selected for Harbor export")
    result = HarborConversionResult(output_dir=output_dir, split=resolved_split)
    for prepared in selected:
        result.task_dirs.append(
            _write_task(prepared, output_dir, resolved_split, source)
        )
        result.task_ids.append(prepared["metadata"]["id"])
    result.count = len(result.task_dirs)
    return result


def load_dataset_index(
    dataset_path: str | Path, task_ids: set[str] | None = None
) -> dict[str, dict]:
    index, ids = {}, set()
    with Path(dataset_path).open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Each dataset line must contain an object")
            if task_ids is not None and row.get("id") not in task_ids:
                continue
            metadata = validate_task_metadata(row)
            if metadata["id"] in ids or metadata["task_name"] in index:
                raise ValueError(
                    f"Duplicate or colliding task identity: {metadata['id']}"
                )
            ids.add(metadata["id"])
            index[metadata["task_name"]] = metadata
    return index


def build_raw_results_from_harbor_job(*args, **kwargs):
    """Compatibility import; result accounting is maintained independently."""
    from .results import build_raw_results_from_harbor_job as build_results

    return build_results(*args, **kwargs)
