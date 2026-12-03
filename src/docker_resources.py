# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose resource overrides for generated benchmark workspaces."""

from decimal import Decimal
import os
from pathlib import Path
import re
import shlex
import tempfile
from typing import Optional

import yaml


def parse_memory_limit(
    value: Optional[str], setting: str, *, allow_zero: bool = False
) -> Optional[int]:
    """Return positive whole bytes, or None for an unset/blank limit.

    Accept byte counts and binary-unit suffixes b, k/kb, m/mb, g/gb. Parse
    explicitly rather than interpolating configuration into shell commands.
    ``allow_zero`` is for validating existing optional memory reservations.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    match = re.fullmatch(
        r"([0-9]+(?:\.[0-9]+)?)(b|[kmg]b?)?", str(value).strip().lower()
    )
    if match is not None:
        amount, suffix = match.groups()
        multiplier = {"b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}[(suffix or "b")[0]]
        numerator, denominator = Decimal(amount).as_integer_ratio()
        byte_count, remainder = divmod(numerator * multiplier, denominator)
        minimum = 0 if allow_zero else 1
        if minimum <= byte_count <= 2**63 - 1 and not remainder:
            return byte_count
    raise ValueError(
        f"{setting} must be a positive byte count or memory size such as "
        "512m or 12g; leave it unset for the existing service limits"
    )


def compose_file_args(
    compose_path: str, memory_limit: Optional[str], setting: str
) -> str:
    """Return quoted Compose file arguments, adding an opt-in memory override.

    The original file is never rewritten. Matching service and deploy limits
    avoid Compose rejecting contradictory memory settings. Equal memory and
    memory-plus-swap limits disable container swap. Applying the override to
    every service also bounds dependencies started by ``compose run``.
    """
    path = Path(compose_path).absolute()
    args = f"-f {shlex.quote(str(path))}"
    limit = parse_memory_limit(memory_limit, setting)
    if limit is None:
        return args

    with path.open(encoding="utf-8") as source:
        data = yaml.safe_load(source)
    services = data.get("services") if isinstance(data, dict) else None
    if not isinstance(services, dict) or not services:
        raise ValueError(f"No Compose services found in {path}")

    # Reservations survive Compose merging. A reservation above the new cap
    # cannot be honored; fail clearly before creating or launching anything.
    for name, service in services.items():
        service = service or {}
        deploy = service.get("deploy") or {}
        resources = deploy.get("resources") or {}
        reservations = resources.get("reservations") or {}
        for field, value in (
            ("mem_reservation", service.get("mem_reservation")),
            ("deploy.resources.reservations.memory", reservations.get("memory")),
        ):
            try:
                reservation = parse_memory_limit(
                    value, f"Service {name!r} {field}", allow_zero=True
                )
            except ValueError as error:
                raise ValueError(
                    f"Cannot apply {setting}: service {name!r} {field} "
                    "must be a literal memory size so its reservation can "
                    "be checked against the limit"
                ) from error
            if reservation is not None and reservation > limit:
                raise ValueError(
                    f"{setting}={limit} bytes is below service {name!r} "
                    f"{field}={reservation} bytes; increase the limit or "
                    "lower the reservation"
                )

    override = {"services": {}}
    for name, service in services.items():
        service = service or {}
        existing_limits = ((service.get("deploy") or {}).get("resources") or {}).get(
            "limits"
        ) or {}
        limits = {"memory": str(limit)}
        # Creating deploy limits also activates Compose's checks for the CPU
        # and PID limits declared on the service. Keep those equivalent fields
        # aligned without replacing an explicitly configured deploy value.
        for service_field, deploy_field in (("cpus", "cpus"), ("pids_limit", "pids")):
            if (
                service.get(service_field) is not None
                and existing_limits.get(deploy_field) is None
            ):
                limits[deploy_field] = service[service_field]
        override["services"][name] = {
            "mem_limit": limit,
            "memswap_limit": limit,
            "deploy": {"resources": {"limits": limits}},
        }
    override_path = path.with_name(f"{path.stem}.memory-limit.yml")
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as output:
            temporary_path = output.name
            yaml.safe_dump(override, output, sort_keys=False)
        os.replace(temporary_path, override_path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    print(f"Using {setting}={limit} bytes (requesting no container swap)")
    return f"{args} -f {shlex.quote(str(override_path))}"
