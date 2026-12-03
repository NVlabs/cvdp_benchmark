# Experimental Harbor integration

This adapter exports supported CVDP tasks, runs them through Harbor, and imports
trial outcomes into CVDP reports. It does not modify the input JSONL or the
Hugging Face dataset. This is an opt-in experimental backend; the native runner
remains the default.

After upgrading the runner, regenerate task exports before starting new jobs.
Existing task directories contain copied verifier templates and do not inherit
fixes from the updated checkout. Keep prior job directories for result provenance
and reimport.

## Installation and scope

The runner uses
`uvx --from harbor==0.1.44 --with daytona==0.121.0 harbor`
in an isolated environment.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first.
Harbor requires Python 3.12 or later. Do not install Harbor into the existing
CVDP Python environment: its dependency requirements differ. Harbor 0.1.44 loads
Daytona's pre-2.x API even for Docker jobs; the Daytona pin prevents fresh
installs from selecting an incompatible SDK. This pins the tested Harbor/Daytona
pair, not the complete transitive dependency tree.

For a separately managed installation, run these commands from the repository
root and select that environment's executable:

```bash
python3.12 -m venv /path/to/harbor-env
/path/to/harbor-env/bin/python -m pip install -r requirements-harbor.txt
python run_benchmark.py -f tasks.jsonl --run-with-harbor --harbor-agent nop \
  --harbor-executable /path/to/harbor-env/bin/harbor -p work_harbor_nop
```

The same requirements command repairs an existing isolated environment that
resolved an incompatible Daytona version. The runner checks Harbor's version
before starting a job; it does not install or repair dependencies for an explicit
`--harbor-executable`. A successful `harbor --version` alone does not establish
dependency compatibility: use the synthetic live smoke test below to exercise
job startup and verification. No Daytona credentials or service are needed for
the local Docker backend.

The adapter supports noncommercial binary code tasks in
categories **cid002, cid003, cid004, cid005, cid007, and cid016**, from agentic
rows or copilot rows with explicit public context. Heavy agentic tasks with
pinned local repository or Git bundle contexts are also supported. All Harbor executions use
an agent that edits the exported workspace. This differs from native copilot
response generation and must be identified separately when comparing scores.

Remote repository contexts, comprehension scoring, commercial EDA tasks,
and other categories are rejected before launch. The supported Compose subset
uses one configured OSS image across services, explicit commands, literal
environment values, and standard workspace mounts. Unsupported images,
entrypoints, networking, custom mounts, build arguments, Dockerfile `RUN`
instructions, and host-variable interpolation are rejected rather than ignored.
Simple Dockerfiles using the configured OSS `FROM`, literal `ENV`, `WORKDIR`,
and `COPY src/ /src/` or `/code/src/` are supported. The native harness workdir
and HOME/cache settings are retained. Hidden harness files enter the workspace
only when verification starts.

Standard mount paths may include trailing slashes and explicit `:rw` or `:ro`
modes; read-only `/rundir` mounts remain unsupported. Services run in the native
runner's alphabetical service-name order;
literal absolute Compose workdir declarations are overridden by `/code/rundir`,
as they are in native runs. Harbor maps both hidden source aliases to one
directory and does not enforce the native `/src:ro` mount separately from the
writable `/code/src` alias. Affected exports record
`hidden_source_read_only_mount_not_enforced` in `cvdp-manifest.json` and the
verifier plan. Harnesses that depend on that distinction are not equivalent.

## Heavy repository tasks

Heavy export requires Git and an existing local repository or `.bundle`, pinned
by a full commit ID. Bare task references resolve through
`CVDP_HEAVY_REPOS_PATH`, as in native runs. Remote URLs, submodules/gitlinks,
external-network declarations, and custom image builds remain unsupported.
Repository preparation uses isolated Git configuration and does not change the
source checkout or bundle. The exporter never reads dataset reference patch
fields or adds their contents to the task image.

The native layout rule is preserved: a resolved reference containing `cvdp_`
or `cvdp-`, without `_ext_`, exposes the wrapper's `external/` contents plus
sibling `docs/`. Other references expose the full repository root. Wrapper
metadata and other sibling files are omitted. Full-root exports retain a usable
Git HEAD, index, and depth-one object graph; remotes, FETCH_HEAD, hooks, host
configuration, and unrelated history are omitted. Git metadata is therefore
usable but not byte-identical to native metadata. Public worktree symlinks must
resolve inside the exported workspace; sibling docs must contain no symlinks.
Unsafe links and conflicting docs are rejected.

The public heavy workspace is `/code`, including any project-owned `src/`.
Heavy harnesses may declare the legacy `../../external:/code/external` mount,
including trailing slashes and `:ro` or `:rw`. Native execution removes this
declaration and supplies the prepared repository at `/code`; Harbor follows
that behavior. It does not read the declared host source or create an additional
`/code/external` alias. Other custom mounts remain unsupported.
Hidden verifier files appear at `/src` and initial scratch files at `/rundir`
only when verification starts. Commands and public paths keep these native
absolute paths; the verifier runs in `/rundir`, with HOME and cache there.
Scratch is shared between services and reset to its initial state before a
new verification invocation. An overlapping verifier invocation fails closed
without resetting active scratch or allowing a late success to overwrite its
failure reward. This does not make Harbor's timeout budgets identical to native
per-service budgets.

Task manifests and export/run report metadata record the source location,
bundle hash when applicable, requested commit, tree, and selected workspace
layout. Completed jobs can be imported without the original repository or
bundle being available.

## Export, run, and import

Use a fresh output prefix for each operation. Existing task directories and
report files are never replaced automatically.

```bash
# Export only; neither Harbor nor Docker is invoked.
python run_benchmark.py -f tasks.jsonl --convert-to-harbor -p work_harbor_export

# Export local heavy tasks; Git is required, Harbor and Docker are not.
CVDP_HEAVY_REPOS_PATH=/path/to/local/repos \
  python run_benchmark.py -f heavy_tasks.jsonl --convert-to-harbor -p work_heavy_export

# Inspect exported tasks and the exact job configuration without launching.
python run_benchmark.py -f tasks.jsonl --run-with-harbor \
  --harbor-agent claude-code --harbor-model anthropic/MODEL_NAME \
  --harbor-dry-run -p work_harbor_preview

# Execute three attempts per task; calculate Pass@2 from all three outcomes.
python run_benchmark.py -f tasks.jsonl --run-with-harbor \
  --harbor-agent claude-code --harbor-model anthropic/MODEL_NAME \
  --harbor-n-attempts 3 --harbor-pass-k 2 --harbor-n-concurrent 2 \
  -p work_harbor_run

# Import a completed job without installing or invoking Harbor.
python run_benchmark.py -f tasks.jsonl --harbor-report /path/to/job \
  --harbor-pass-k 2 -p work_harbor_import
```

Supply provider credentials using the selected Harbor agent's documented
configuration. Native CVDP model credential variables are not translated by
this adapter. Replace `MODEL_NAME` with a model supported by that agent.

Use `--id CVDP_ID`, `--harbor-task-name 'glob'`,
`--harbor-exclude-task 'glob'`, or `--harbor-n-tasks N` to select tasks. Glob
filters match exported task names (the `cvdp_agentic_` prefix is removed and
names are lowercased). Selection happens before conversion and is written as
an explicit list of task paths in `harbor_job.json`, preventing stale tasks
from entering a run. A mixed input dataset can be used when the selection
contains only supported tasks.

`--harbor-output-dir DIR` selects a fresh export directory. The default is
`<prefix>/harbor_tasks`. `--harbor-job-name NAME` sets a new job name;
otherwise one is generated. Jobs use the local Docker backend and are saved
under `<prefix>/harbor_jobs`. Native transformation, reference-patch, network,
and explicit queue-timeout options are not accepted in Harbor mode. An inherited
`QUEUE_TIMEOUT` setting from the environment or `.env` is ignored because Harbor
manages its own queue.

Legacy `--answers` file-map replay is native-only. Harbor export, execution,
and report import reject it; see the
[native replay guide](LOCAL_INFERENCE_GUIDE.md#legacy-file-map-replay).

`--harbor-agent-import-path MODULE:CLASS` selects a custom agent instead of a
named agent. `--harbor-agent-kwarg KEY=VALUE` may be repeated with distinct keys;
JSON values are decoded, and other values remain strings. `--agent` and
`--model` are aliases for the Harbor agent/model options in Harbor mode.
`--harbor-workspace-hint` appends public layout guidance; copilot output
filenames may be included, but reference output contents are never exported.

## Results and failures

Single-attempt imports produce `raw_result.json`, `report.json`, and
`report.txt`. Multiple attempts produce `sample_000/`, `sample_001/`, etc.,
each with raw results and a standard report, plus `composite_report.json` and
`composite_report.txt`. The corrected CVDP reporter calculates Pass@k from
every observed attempt; `k` defaults to 1 and must not exceed the attempt count.

`harbor_import.json` retains trial identities, source paths, original result
metadata, rewards, diagnostics, and the assigned sample index. Per-task
attempts are ordered by stable trial identity; sample indices do not imply
that different tasks ran at the same time. Source hashes, selected task IDs,
resource settings, and the requested Harbor version are recorded separately
from dataset identity. Standalone imports do not infer the installed Harbor
version from the adapter's pin. Report metadata also records the report-generating
runner's Git version, full commit, and dirty status, separately from the dataset
and Harbor identities. For reimports, this identifies the importer, not the code
that originally evaluated the trials.

Present trials with missing/malformed rewards, verifier timeouts, or other trial
exceptions remain explicit failed observations. Harbor continues verification
after an `AgentTimeoutError`: in that case the verifier reward determines the
score, matching native harness scoring, and the agent timeout remains recorded
as a warning and in the standard report's `agent_details`. A missing verifier
reward still fails. After an agent timeout, a pass requires completed
`verifier_result.rewards` in Harbor's result; a fallback reward file cannot hide
a subsequent verification failure.
Rewards must be finite numbers in `[0, 1]`; the default passing threshold is
1.0 (`--harbor-reward-threshold` can select a value in `(0, 1]`). Unknown or
conflicting task identities, duplicate trial identities, mixed agents/models, unequal attempt
counts, and incomplete expected runs cause a clear import error. No attempts
are silently discarded or invented. For a failed Harbor command, complete
recoverable trial reports are written before the runner returns an error.

For externally filtered jobs, use the same dataset and selection arguments
when importing. A standalone import without filters validates the supplied
dataset and reports only observed tasks; it cannot infer tasks that were never
scheduled. Keep the original Harbor job directory for diagnosis or reimport.

## Resource settings and validation limits

`DOCKER_TIMEOUT_AGENT` maps to the task's agent timeout and `DOCKER_TIMEOUT`
maps to its verifier timeout. The defaults are 600 seconds each. Harbor applies
the verifier budget to the entire trial's verification; the native runner grants
the harness budget separately to each Compose service. Equal numeric values
therefore do not imply equal budgets for tasks with multiple services.
Harbor 0.1.44 retries a timed-out verifier once in the same trial workspace,
independently of the adapter's zero job retries. A timeout can therefore invoke
the verifier twice and consume more than one configured verifier budget.

Harbor uses a shared container for the agent and verifier. If either native
memory-limit variable is configured, it becomes the shared cap. If both are
configured they must agree. Limits must be whole MiB and at least 6 MiB.
Without a configured limit, this adapter explicitly uses Harbor 0.1.44's
2048 MiB default, with one CPU. The task declares 10240 MiB storage, but Harbor
0.1.44's Docker backend does not enforce it or the native directory-size quota.
Harbor backend swap
behavior and container user differ from the native runner; native swap-disable
behavior is not promised by the adapter. Record these settings with results.

Verifier services also share that container, including `/tmp` and processes;
native services use fresh containers while sharing the mounted workspace.
Harnesses that depend on container isolation can therefore receive different
scores. Exports record `shared_container_between_services` as an execution
limitation. Equal scores on a sample do not establish equivalence for other
harnesses or for runs that reach different time, memory, or storage limits.

Offline validation uses synthetic exports, local harmless verifier processes,
mocked Harbor commands, and real CVDP report generation. Synthetic live
Harbor 0.1.44/Docker checks exercise Verilog compilation, successful and failed
verification, timeouts, resource settings, and reporting. A separate two-attempt
live check with Claude Code 2.1.268 and a Claude model verified agent-created
RTL, hidden-test execution, repeated-trial reporting, and standalone reimport.
These synthetic checks do not establish benchmark score parity or compatibility
with every Harbor agent/model.

A separate replay check covered 28 tasks across all six supported
categories and both agentic and copilot formats. Identical golden and unchanged
candidates produced matching scores in all 56 paired comparisons (112 total
task executions): goldens passed 28/28 and unchanged candidates passed 0/28 on
each backend. Pre-grading file hashes and all 70 paired service pass/fail
outcomes matched. This deterministic sample covered supported noncommercial
tasks. Custom builds, unsupported images, and known timeout/quota cases were
excluded. These results establish sampled grading parity, not equivalence for
other tasks or execution limits. Synthetic controls still demonstrate score
differences for container isolation and read-only hidden-source aliases.

Heavy support was checked through the production CLI on two local OSS tasks:
one full-root repository with Git metadata, and one wrapper with public docs
and multiple verifier services. Both goldens passed and both unchanged
candidates failed on each backend. All four paired task/mode comparisons and
six paired service outcomes matched. Independent audits verified unpatched
exports, public candidate bytes/types/executable bits, Git HEAD/index, hidden
harness contents, and initial scratch. Production imports and reporting controls
also matched. This is a two-task grading sample, not validation of every heavy
harness or model-generated solution.

Live synthetic heavy checks cover pass, explicit failure, and an overlapping
timeout retry. A delayed successful verifier cannot overwrite the retry's zero
reward. These checks also verify that container-created rewards and command
summaries are readable by the host-side Harbor importer.

Both standard and heavy verifiers invalidate an earlier invocation's reward
when a retry starts. An overlapping retry fails closed while the original
service retains its lock, including if its verifier parent was killed. A late
success cannot overwrite the retry's zero reward. Standard retries also replace
the artifact snapshot so deleted candidate files do not remain in the capture.

The versioned CLI and config fields were checked against the installed package
and the upstream 0.1.44 source at
[`5f28b28`](https://github.com/harbor-framework/harbor/tree/5f28b287628db8db2bcf0a2dbcdccbfcf74cd36c).

## Synthetic live smoke test

With Docker available and Harbor installed in a separate environment, run:

```bash
python tools/verify_harbor_live.py --output-dir /tmp/cvdp-harbor-smoke \
  --harbor-executable /path/to/isolated/bin/harbor
```

Use `--image LOCAL_TAG` to select an already built OSS image; the default is
`nvidia/cvdp-sim:v1.0.0`. The check records its local image ID and Docker/Compose
versions. It uses Harbor's `nop` agent,
with no model requests or benchmark/reference data. Three synthetic tasks
(pass, exit status 9, and verifier timeout) run twice each. Assertions check
all six imported attempts, Pass@2, environment quoting/precedence, relative
harness paths, attached compiler include paths, EDA Python package visibility,
and the actual 512 MiB container memory cap. A standalone report import must
reproduce the same six observations and Pass@2. The timeout is deliberate; its
failed observation must survive reporting. Harbor 0.1.44 internally retries
verification once, independently of job-level retries, so a timeout trial can
take more than the configured 15 seconds. Keep the fresh
output directory for the run log, job/trial artifacts, reports, and
`verification.json`. Add `--prepare-only` to export and check the configuration
without installing Harbor or invoking Docker.

Both this check and `tools/verify_native_live.py --image LOCAL_TAG --output-dir
/tmp/cvdp-native-smoke` run with a fresh home and working directory, an allow-listed
environment, and `.env` loading disabled. The native check exercises generated
agent launchers in all three terminal modes with host stdin connected to `/dev/null` and redirected
logs, then checks pass, explicit failure, and timeout harness outcomes with two
workers. Timed-out terminal probes are removed by their exact Compose project.
These tools currently require a Git checkout and the default local Docker daemon
with a globally available Compose plugin; host Docker contexts, registry
credentials, rootless endpoints, and proxy settings are not forwarded.
These are synthetic infrastructure checks, not real-task or live-model
validation. CI builds the OSS image from `docker/Dockerfile.sim` using a minimal
context containing only `docker/requirements.txt`, and runs both checks against
that same image.

To exercise a model-backed agent, configure that agent's credentials and run:

```bash
python tools/verify_harbor_agent.py --output-dir /tmp/cvdp-harbor-agent-smoke \
  --harbor-executable /path/to/isolated/bin/harbor \
  --agent claude-code --model anthropic/MODEL_NAME --agent-version CLI_VERSION
```

Replace `MODEL_NAME` and `CLI_VERSION` with supported versions. This makes model
requests in two disposable Docker containers, using a 2 GiB cap and a 300-second
agent timeout. Each attempt must create a missing adder RTL file, which a hidden
synthetic testbench checks over all 256 input pairs. The script asserts both
outcomes, saved agent files, and Pass@2, and writes `verification.json` on success.
It uses no benchmark/reference data. `--prepare-only` previews this task without
model requests or Docker.
