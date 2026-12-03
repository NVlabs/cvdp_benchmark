# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal allocation for native batch agents with redirected output."""


def agent_run_terminal_flags(value: str | None) -> str:
    """Return fixed Compose flags without interpolating configuration into shell.

    ``auto`` preserves Compose's terminal detection. Explicit modes do not attach
    host stdin: a batch agent must finish without interactive user input even
    when it needs a terminal for its output. Interactive debug shells use their
    existing launch path instead.
    """
    mode = (value.strip().lower() or "auto") if isinstance(value, str) else value
    flags = {
        None: "",
        "auto": "",
        "always": "--no-TTY=false --interactive=false ",
        "never": "--no-TTY --interactive=false ",
    }
    if not isinstance(mode, (str, type(None))) or mode not in flags:
        raise ValueError("CVDP_AGENT_TTY must be auto, always, or never")
    return flags[mode]
