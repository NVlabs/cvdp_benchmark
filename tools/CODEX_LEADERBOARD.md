# Codex with GPT-6 Astra for the Si2 leaderboard

From the repository root, with `cvdp_env` active:

```bash
source cvdp_env/bin/activate
python tools/run_codex_leaderboard.py --dry-run
python tools/run_codex_leaderboard.py
```

The launcher uses the Dockerized [Codex adapter](../examples/codex-agent/README.md)
with model `gpt-6-astra` and reasoning effort `xhigh` by default. The
[GPT-6 Astra model documentation](https://developers.openai.com/api/docs/models/gpt-6-astra)
describes its reasoning settings; availability still depends on the Codex
account used for the run.

Defaults are Pass@1 with **n=1, k=1**, two threads per subset, a 1,800-second
agent timeout, and sequential execution. The six subsets cover both
leaderboard tables relevant to agents:

| Table | Subsets | Problems |
|---|---|---|
| Code generation, limited context | Nonagentic and agentic, each commercial and OSS | 649 |
| Code generation, heavy context | Heavy agentic, commercial and OSS | 100 |

The two nonagentic subsets use `--force-agentic`; the four agentic subsets run
natively. Comprehension is excluded because its leaderboard is for model
evaluations. No comprehension judge is needed.

## Authentication and prerequisites

For API-key authentication, set `CODEX_API_KEY` or `OPENAI_API_KEY` in the
environment or the repository `.env`. `CODEX_API_KEY` takes precedence. The
launcher merges the credentials and required Codex settings into
`CVDP_AGENT_ENV` automatically, preserving other forwarded settings.

```bash
export CODEX_API_KEY=<your-api-key>
python tools/run_codex_leaderboard.py
```

To reuse a file-backed host login:

```bash
python tools/run_codex_leaderboard.py --auth-mode host
# Or use a different credential file:
python tools/run_codex_leaderboard.py --auth-mode host --host-auth-file /path/to/auth.json
```

Host mode first reuses an existing `CVDP_AGENT_MOUNTS` entry targeting
`/host-codex/auth.json`, otherwise it uses `${CODEX_HOME:-$HOME/.codex}/auth.json`.
An explicit `--host-auth-file` overrides both. The file is mounted read-only;
the launcher removes API-key variables from the child process and forwarded
variable list to keep host authentication unambiguous. Other custom mounts
are preserved. See the adapter's [host-login setup](../examples/codex-agent/README.md#host-login)
for file-backed login and credential-refresh behavior.
Switching to `--auth-mode env` removes any existing mount targeting
`/host-codex/auth.json`, so the API-key run does not also receive the host login.

Build the adapter images separately using its README. Full evaluations need
local `codex-agent` and `codex-agent-commercial` images, the OSS harness image,
and the commercial `VERIF_EDA_IMAGE`. Build the Codex derivative once from
your existing verification image, then run with a file-backed host login:

```bash
./examples/codex-agent/build_agent.sh --commercial
python tools/run_codex_leaderboard.py --auth-mode host
```

The build script selects `VERIF_EDA_IMAGE` from the environment, then the
repository `.env`, then `cvdp-cadence-verif:latest`. The commercial Codex image
inherits that image's Cadence installation, Python, `PATH`, `MDV`, and license
environment unchanged. The original verification image is still used
separately by the test harness. Commercial runs need working license access
through the harness's license network; host license exports and Cadence
installation mounts are not required when the base image is already set up.
If you explicitly supply `CDS_LIC_FILE` or `LM_LICENSE_FILE`, the launcher
forwards them as overrides, filling a missing one from the other. It checks
selected images locally before starting and does not build or pull them.

The launcher adds no Cadence installation mount by default. For custom images
whose tool paths expect `/opt/cadence/installs`, `--cadence-dir PATH` optionally
mounts that host directory read-only for commercial subsets. An explicit
`CVDP_AGENT_MOUNTS` entry with that target is also preserved and validated when
commercial subsets are selected. Such a mount does not configure tool paths
inside a custom image.

The default dataset checkout is the sibling `cvdp-benchmark-dataset` directory;
override it with `--dataset-dir PATH`. Heavy runs require real git bundles,
not Git LFS pointer files. Their location is `--heavy-repos-path PATH`, then
`CVDP_HEAVY_REPOS_PATH`, then the dataset checkout's
`cvdp_v1.1.0_agentic_heavy_code_generation_public` directory. The launcher copies
the selected JSONL files into a private `inputs/` directory under the new result
directory. Forced-agentic sidecars are written beside those copies; the source
dataset checkout can be read-only. Heavy repositories still resolve from the
original location and are not copied into `inputs/`.

## Selecting runs and settings

```bash
# Both tables, OSS only (three subsets).
python tools/run_codex_leaderboard.py --oss-only

# The four limited-context subsets only.
python tools/run_codex_leaderboard.py --table limited

# Heavy OSS only.
python tools/run_codex_leaderboard.py --table heavy --oss-only

# Lower commercial concurrency and allow longer agent sessions.
python tools/run_codex_leaderboard.py --commercial-threads 1 --timeout 3600

# Override the Codex model and reasoning settings.
python tools/run_codex_leaderboard.py --model gpt-6-astra --reasoning-effort high
```

`--table` accepts `all` (default), `limited`, and `heavy`. `--threads` controls
OSS concurrency; `--commercial-threads` controls commercial concurrency.
`--agent-image` and `--commercial-agent-image` override the two adapter image
names. Samples and k remain fixed at one to match the agent evaluation
convention.

`--model` defaults to `gpt-6-astra` and sets `CVDP_CODEX_MODEL` for the agent,
overriding any existing value. Reasoning effort and authentication mode use
CLI arguments first, then environment, then repository `.env`, then defaults.
Their environment settings are `CVDP_CODEX_REASONING_EFFORT` and
`CVDP_CODEX_AUTH_MODE`; defaults are `xhigh` and `env`. Reasoning choices are
`low`, `medium`, `high`, `xhigh`, and `max`.

`--dry-run` checks dataset inputs and heavy repository assets, then prints the
planned commands. It does not require credentials or Docker prerequisites,
call Docker or model APIs, or write results or dataset sidecars. A real run
checks authentication, required mounts, and local images before starting any
subset. Each invocation uses its own staged dataset paths and result directory.

## Results and leaderboard arithmetic

Results use a fresh timestamped directory under
`results/codex_<model>_<reasoning>_v1.1.0_<timestamp>/`, or a new directory passed
with `--output PATH`. Existing output directories and paths inside the source
dataset directory (including symlink aliases) are rejected. Result and input
directories are private (mode `0700`), and staged dataset files use mode `0600`.
The launcher records non-secret settings in `run_settings.json`, matching source
and staged SHA-256 hashes in `input_manifest.json`, and source hashes at the end
of execution in `input_integrity.json`, including after a subset failure.
It rejects source changes during staging or execution. These files contain
filenames and hashes, never dataset contents or credentials.

Each subset is checked for complete expected problem IDs in its sample and
composite reports, duplicate or conflicting service results, agreement between
the two reports, n=1/k=1 composite metadata, and a nonempty
`composite_report.txt`. Multiple services for one problem are supported.
The private result directory also contains copied datasets and agent logs;
review and redact any artifacts separately before sharing them.

These completeness checks do not certify the absence of authentication,
model, or simulator errors. Review the per-problem logs and raw results before
submitting, including result 137/-9 on commercial subsets. The script does
not package, upload, or publish results.

Read passed and total counts from **Overall Problem Statistics** in each
`composite_report.txt`, and pool counts rather than averaging percentages:

| Table | Full | OSS |
|---|---|---|
| Limited context | Sum passed across four subsets / 649 | Sum passed across both OSS subsets / 394 |
| Heavy context | Sum passed across two subsets / 100 | Passed in the heavy OSS subset / 75 |

With `--oss-only`, report Full as `null` and tag `Commercial Tool: N/A`.
Create a separate leaderboard entry for each table. Record
`Agentic single-run evaluation (n=1)`, Pass@1, the Codex CLI/image version,
model, reasoning effort, timeout, and subset arithmetic in submission notes.
