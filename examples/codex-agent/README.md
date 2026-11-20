# Codex Agent for CVDP

A Docker adapter for [Codex CLI](https://learn.chatgpt.com/docs/codex/cli),
following the Claude Code adapter's benchmark workspace conventions. It runs
`codex exec` against the task in `/code/prompt.json` and leaves project changes
for the benchmark harness to evaluate.

## Build

Docker and a local `nvidia/cvdp-sim:v1.0.0` base image are required. Build the
base from the repository root if needed:

```bash
docker build -f docker/Dockerfile.sim -t nvidia/cvdp-sim:v1.0.0 .
```

Run these commands from the repository root. The build script also works from
other directories because its build context is relative to the script.

```bash
# Build the OSS image.
./examples/codex-agent/build_agent.sh

# Build both OSS and commercial images.
./examples/codex-agent/build_agent.sh --commercial
# Equivalent: BUILD_COMMERCIAL=1 ./examples/codex-agent/build_agent.sh
```

| Image | Base | Tools |
|---|---|---|
| `codex-agent` | `nvidia/cvdp-sim:v1.0.0` | Icarus, Verilator, Yosys, Python test tools |
| `codex-agent-commercial` | Local `VERIF_EDA_IMAGE` (`cvdp-cadence-verif:latest` by default) | Existing Cadence installation and Python, plus Codex CLI |

The commercial image extends the existing verification image. Its Cadence
installation, `PATH`, `MDV`, and license environment settings are inherited
unchanged; no host installation mount or Cadence repackaging is needed. The
build script resolves `VERIF_EDA_IMAGE` from the environment, then the
repository `.env`, then `cvdp-cadence-verif:latest`, and passes it as a Docker
build argument. The base must provide the Rocky Linux `dnf` package manager
and Python 3.12, as in `examples/cadence_docker`. Build this Codex derivative
once using `--commercial`, with the benchmark Python environment active.
The resulting image contains your licensed tools; keep it local.

`CODEX_VERSION` defaults to the validated CLI version `0.155.0`. Override it
with another published `@openai/codex` version when needed, for example
`CODEX_VERSION=<version> ./examples/codex-agent/build_agent.sh`. Record the CLI
version, model, and reasoning effort with benchmark results.

## Authentication

The runner forwards only environment variables named in `CVDP_AGENT_ENV`.
Adapter settings and credentials must be exported on the host and included in
that list. Use one of the following authentication setups.

### API key (default)

```bash
export CODEX_API_KEY=<your-api-key>
export CVDP_AGENT_ENV=CODEX_API_KEY
```

`CVDP_CODEX_AUTH_MODE=env` accepts `CODEX_API_KEY`, with `OPENAI_API_KEY` as a
fallback. If both are present, `CODEX_API_KEY` takes precedence. The adapter
reports a configuration error if neither key is set.

### Host login

Use a file-backed Codex login and mount only its credential file read-only:

```bash
# Run on the host if you need a file-backed login.
codex -c 'cli_auth_credentials_store="file"' login

export CVDP_CODEX_AUTH_MODE=host
export CVDP_AGENT_ENV=CVDP_CODEX_AUTH_MODE
export CVDP_AGENT_MOUNTS="${CODEX_HOME:-$HOME/.codex}/auth.json:/host-codex/auth.json:ro"
```

Host mode requires `/host-codex/auth.json` and rejects API keys passed into the
container. The wrapper copies only that file into its temporary Codex home
with permissions `0600` and forces file-based credential storage. Host settings,
plugins, and history are not copied. Keyring-only credentials cannot be used
through this mount; create a file-backed login first. Refreshed credentials
are not written back to the host, so renew the host login if later runs fail
authentication. The CLI and its shell commands run as the same container user,
so that user can read the credentials. Read-only mounting protects the host
file from writes; it does not hide credentials from agent code. See the [Codex authentication guide](https://learn.chatgpt.com/docs/auth).

## Configuration

| Setting | Default | Behavior |
|---|---|---|
| `CVDP_CODEX_AUTH_MODE` | `env` | Select `env` API credentials or `host` credential-file authentication. |
| `CODEX_API_KEY` / `OPENAI_API_KEY` | Unset | API credentials; `CODEX_API_KEY` takes precedence. |
| `CVDP_CODEX_MODEL` | CLI default | Optional model override. |
| `CVDP_CODEX_REASONING_EFFORT` | CLI default | Optional reasoning effort supported by the selected model. |
| `CVDP_CODEX_INCLUDE_WORKSPACE_RULES` | Enabled | Set to `0` to omit the generic benchmark workspace rules. |
| `CVDP_AGENT_ENV` | Unset | Runner setting: comma-separated host variable names to forward. |
| `CVDP_AGENT_MOUNTS` | Unset | Runner setting: semicolon-separated `source:target[:mode]` mounts. |
| `DOCKER_TIMEOUT_AGENT` | `600` | Runner timeout in seconds; set on the host or in `.env`, often `1800` for agent runs. |

For example, add explicit model and reasoning settings to API-key mode:

```bash
export CVDP_CODEX_MODEL=<model>
export CVDP_CODEX_REASONING_EFFORT=high
export CVDP_AGENT_ENV=CODEX_API_KEY,CVDP_CODEX_MODEL,CVDP_CODEX_REASONING_EFFORT
export DOCKER_TIMEOUT_AGENT=1800
```

The wrapper imposes no separate time, turn, or cost budget. The runner enforces
`DOCKER_TIMEOUT_AGENT`; this runner setting does not need to be forwarded to
the agent container.

## Evaluate

For a sequential sweep of the agent leaderboard subsets, use the [Codex leaderboard launcher](../../tools/CODEX_LEADERBOARD.md).

Activate `cvdp_env` and run from the repository root with authentication set
as above. Agent evaluations use Pass@1 with `-n 1 -k 1`; `run_samples.py` writes
the composite report needed for leaderboard submissions.

```bash
DATASET_DIR=<dataset-dir>

# Native agentic subset.
python run_samples.py -f "$DATASET_DIR/cvdp_v1.1.0_agentic_code_generation_no_commercial.jsonl" \
    -l -g codex-agent -n 1 -k 1 -t 2 -p work_codex_agentic_no_commercial

# Stage non-agentic inputs privately: conversion creates an adjacent sidecar.
CODEX_RUN_INPUTS=$(mktemp -d)
cp "$DATASET_DIR/cvdp_v1.1.0_nonagentic_code_generation_no_commercial.jsonl" "$CODEX_RUN_INPUTS/"
python run_samples.py -f "$CODEX_RUN_INPUTS/cvdp_v1.1.0_nonagentic_code_generation_no_commercial.jsonl" \
    -l -g codex-agent -n 1 -k 1 -t 2 -p work_codex_nonagentic_no_commercial --force-agentic

# Heavy tasks require the dataset's real git bundles, downloaded with Git LFS.
export CVDP_HEAVY_REPOS_PATH="$DATASET_DIR/cvdp_v1.1.0_agentic_heavy_code_generation_public"
python run_samples.py -f "$DATASET_DIR/cvdp_v1.1.0_agentic_heavy_code_generation_no_commercial.jsonl" \
    -l -g codex-agent -n 1 -k 1 -t 2 -p work_codex_heavy_no_commercial
```

For a single-problem check, add `-i <datapoint-id>` and use a fresh work prefix.
Scored runs must not use `--force-agentic-include-golden` or
`--force-agentic-include-harness`.

### Commercial subsets

Build the commercial adapter from the existing local `VERIF_EDA_IMAGE`, then
run the leaderboard launcher with a file-backed Codex login:

```bash
./examples/codex-agent/build_agent.sh --commercial
python tools/run_codex_leaderboard.py --auth-mode host
```

The adapter uses the tools and license settings already baked into that image.
The commercial test harness continues using `VERIF_EDA_IMAGE` separately and
requires the license network described in the [full setup guide](../../README_FULL.md).
The runner attaches commercial agent containers to that network.

For a single commercial subset, with authentication configured as above:

```bash
python run_samples.py -f "$DATASET_DIR/cvdp_v1.1.0_agentic_code_generation_commercial.jsonl" \
    -l -g codex-agent-commercial -n 1 -k 1 -t 2 -p work_codex_agentic_commercial
```

If you explicitly set `CDS_LIC_FILE` or `LM_LICENSE_FILE` on the host, the
leaderboard launcher forwards them as overrides and fills a missing one from
the other. Direct `run_samples.py` invocations require adding any such
overrides to `CVDP_AGENT_ENV` yourself. Non-agentic commercial subsets also
require `--force-agentic`; heavy commercial subsets use the same bundle-path
configuration as heavy OSS runs.

## Execution and logs

The wrapper validates the prompt, prepends generic workspace rules unless
disabled, and passes the task on stdin to `codex exec` in `/code`. It uses
`--skip-git-repo-check`, `--ephemeral`, `--color never`, and
`--dangerously-bypass-approvals-and-sandbox`, relying on the benchmark Docker
container for isolation. Run the adapter in the benchmark container.

Each invocation gets a private temporary home under `/opt/cvdp-runtime`,
writable even when the runner selects the host UID. This avoids Codex disabling
its shell helper aliases under `/tmp`; the per-run home has mode `0700`. Built-in web search, analytics, and
history persistence are disabled. The container still needs network access
for model requests. CLI output streams into the benchmark logs, and CLI
failures propagate as the container's exit status. Harness scores remain
separate from agent execution status.

See the [agentic workflow guide](../../README_AGENTIC.md) for accepted project
changes, output layout, and `run_docker_agent.sh` debugging.
