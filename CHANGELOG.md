# Changelog

Versions before v1.2.0 follow the [published dataset release history][dataset-history]
and linked infrastructure commits. Dataset-only changes are labeled separately.
Historical dates are omitted where a release date is not recorded; unversioned
runner updates are listed separately.

## v1.2.2 (2026-12-03)

This infrastructure update leaves Hugging Face data, checked-in example datasets,
task specifications, and graders unchanged.

### Fixed

- Add opt-in terminal allocation for native batch agents that require a PTY
  while output is redirected to logs ([#34](https://github.com/NVlabs/cvdp_benchmark/issues/34),
  [#35](https://github.com/NVlabs/cvdp_benchmark/pull/35)). Set
  `CVDP_AGENT_TTY=always`; the default `auto` preserves Compose detection, and
  `never` disables terminal allocation. Explicit modes detach host stdin, so
  agents must still run unattended. Invalid settings fail before preparation.
  Both native script generators retain exit codes and their existing interactive
  debug-shell behavior. Harbor manages its own agent terminal.
- Complete Ruff formatting and baseline lint checks for maintained infrastructure
  Python, including entrypoints, examples, and shipped Harbor verifier templates
  ([#26](https://github.com/NVlabs/cvdp_benchmark/issues/26)). Keep formatting in a
  separate mechanical commit and preserve configuration-loading import side
  effects. Dataset-embedded harness formatting remains a separate workstream.

### Validation

- Expand CI formatting checks to all maintained Python files and add synthetic
  Docker smoke checks through native execution and Harbor. Both use the same
  explicitly selected local OSS image, record its image ID, and run without
  model credentials or benchmark/reference inputs.
- Check redirected-output terminal behavior, chosen agent exit codes, synthetic
  workspace edits, timeout cleanup, concurrent native harness execution,
  positive/negative/timeout controls, Harbor's repeated attempts and Pass@2,
  and standalone report reimport. Smoke subprocesses use isolated environments
  with `.env` loading disabled and bounded execution times.
- Local validation passed **307 offline tests on each of Python 3.11 and 3.12**,
  **12 native launcher probes** (including timeout cleanup), **three native
  harness controls**, and **six Harbor trials plus standalone reimport**. Both
  Docker paths used the same freshly built OSS image. Ten default-mode generated
  agent/harness scripts matched v1.2.1 byte for byte across the checked paths.

The local checks exercised `3cf466d`. Subsequent release metadata and README
updates leave the runtime files unchanged.

These checks cover synthetic infrastructure behavior. They do not establish
real-task score parity, live-model performance, or commercial-tool coverage.
Hosted CI on the final release commit remains a publication gate.

### Acknowledgements

- @Surya-Gunukula — [#35](https://github.com/NVlabs/cvdp_benchmark/pull/35)

## v1.2.1 (2026-12-02)

v1.2.1 fixes replay, workspace preparation, patch application, and Harbor
installation. Hugging Face data, checked-in example datasets, task specifications,
and graders are unchanged.

### Fixed

- Repair legacy `--answers` replay: load metadata before preparation, restore
  replacements deterministically, evaluate only supplied/selected tasks, and
  persist selected-task results. Replay uses a fresh prefix and is identified
  separately from golden evaluation and model generation. Malformed records
  and unsupported heavy repository replay fail explicitly. See the
  [file-map replay guide](LOCAL_INFERENCE_GUIDE.md#legacy-file-map-replay).
- Validate required workspace files before grading and propagate preparation
  and write failures instead of silently creating empty files. Declared null
  output placeholders remain absent; withheld references are not needed for
  candidate evaluation. Golden mode requires reference text unless using
  `--no-patch`: empty or all-blank code-generation reference maps are treated
  as withheld, including before forced format conversion. Converted dataset
  sidecars preserve withheld references; regenerate older sidecars from their
  original datasets before golden evaluation. Individual empty files in otherwise
  meaningful reference maps remain valid. Failed sample
  processes stop aggregation of stale reports.
- Omit absent generated Python bytecode caches when the corresponding Python
  source is present in the harness. Missing required source files still fail
  preparation; cache placeholders no longer abort heavy dataset batches.
- Correct unified-diff application for empty ranges, including clearing every
  line in a file and applying patches in reverse. Preserve hunk contents that
  resemble file headers and honor explicit end-of-file newline markers.
  Legacy patches without those markers retain their newline convention.
  Regenerate converted datasets and prepared candidates to pick up these fixes.
- Correct “helpful assistance” to “helpful assistant” in both system-prompt
  definitions. Use fresh response caches when comparing this runner revision.
- Pin the compatible Daytona SDK for Harbor 0.1.44 in both the default isolated
  launcher and optional installation requirements. Fresh installs can start
  local Docker jobs without importing the incompatible Daytona 2.x API.

### Validation and compatibility

- Add pinned Ruff correctness checks and CI for the synthetic offline suite on
  Python 3.11/3.12, plus an isolated Harbor dependency-installation and job-import
  check. Formatting checks cover the new replay/preparation code; broader
  formatting and dataset harness linting remain separate work.
- Local offline checks passed **297 tests on each of Python 3.11 and 3.12**,
  along with Ruff checks. Independent synthetic patch checks matched Git on
  **2,680 forward and reverse applications**.
- Production file-map validation passed for **3,188 rows across 22 published
  dataset files**, with input hashes unchanged. This checks preparation inputs;
  it does not execute every harness or grade every task.
- Production-generated saved answers replayed successfully for standard copilot
  and agentic synthetic tasks. Checks compared all restored file contents;
  these two roundtrips did not launch Docker or call a model.
- Real controls covered **12 tasks, including four heavy tasks**, through native
  and Harbor execution: **48 evaluations** in total. Each backend passed all
  12 golden controls and failed all 12 no-patch controls as expected. All
  **24 candidate comparisons and 30 named service outcomes** matched. Harbor
  replayed identical prepared candidates; these checks establish sampled grading
  parity, not model-generation or general execution equivalence.
- Fresh pip and isolated-launcher installs resolved Harbor **0.1.44** with
  Daytona **0.121.0**, passed job imports and dependency checks, and matched
  native synthetic pass/fail controls.

The offline and real-control checks exercised runtime contents committed in
`efc76a3`; subsequent documentation updates leave those runtime files unchanged.
Four earlier live Codex smoke checks at `a05fa82` passed on a standard task and
a heavy task through both native and Harbor, using host-login authentication.
Those live checks predate the final preparation and patch-parser fixes. Live
stock Harbor API-key authentication was not validated.

Execution coverage is a representative OSS sample, not a full-dataset or
commercial-tool sweep. Private reference solutions and validation artifacts are
not release assets. Publication is gated on hosted CI for the release commit.

The historical preparation failure and 0% result in
[#15](https://github.com/NVlabs/cvdp_benchmark/issues/15) were not reproduced
with the available inputs. This release hardens preparation but does not
establish the cause of that report.

Use fresh response caches after the system-prompt correction and regenerate
converted datasets and prepared candidates after the preparation/parser fixes.
For golden tasks whose patches clear every output file, retain the native
agentic format: an all-empty converted replacement map is indistinguishable
from withheld references and is rejected. Legacy `--answers` replay is native-only;
Harbor export, execution, and report import reject it. Replay requires a fresh
prefix; `--regenerate-report` on a replay prefix is currently rejected.

## v1.2.0 (2026-12-02)

v1.2.0 updates CVDP runner infrastructure,
reporting, and agent integrations. The Hugging Face v1.1.0 datasets, task
specifications, and reference solutions are unchanged. Private reference
solutions and validation artifacts are not release assets.

### Fixed

- **Heavy workspace ownership:** each preparation creates a unique, owned Docker
  volume. Cleanup and generated replay scripts check ownership before deletion,
  preventing collisions between runs of the same problem and deletion of other
  runs' workspaces. Run replay create/destroy scripts after the originating
  benchmark has exited.
- **Heavy repository preparation:** wrapper workspaces include sibling public
  `docs/`. Required checkout or preparation failures stop the task instead of
  silently falling back to incomplete context. Directory and bundle preparation
  use the same layout. These changes affect agent-visible inputs and may affect
  scores.
- **Prompts and output filenames:** copilot assertion generation and overlapping
  input/output files explicitly request a complete replacement file. Converting
  copilot code-generation tasks to agentic mode preserves their declared output
  filenames without exposing reference contents. Generated files are not
  automatically renamed between `.v` and `.sv`.
- **Pass@k:** reports use the unbiased estimator, validate `k` against available
  samples, and recalculate cached metrics when source samples are available.
  Pass@1 is unchanged by the estimator correction; higher-k results can change.
  Legacy metrics without their source samples cannot be verified.
- **Timeouts and resources:** harness timeouts retain exit status `124` and count
  each failed service once. Optional Docker memory caps preserve existing CPU
  and PID limits. Native memory caps remain unset by default; configured caps
  disable container swap and must be recorded with results.
- **Report provenance:** reports identify the reporting runner's Git version,
  full commit, and dirty state separately from dataset identity. Importing old
  results does not establish the runner that originally executed them.

### Added

#### Experimental Harbor backend

The opt-in backend exports tasks, executes them with **Harbor 0.1.44** in a
separate Python environment, and imports repeated trial results into CVDP
reports. The native runner remains the default.

Supported tasks include noncommercial binary code tasks in cid002, cid003,
cid004, cid005, cid007, and cid016, plus heavy tasks with pinned local repository
or Git bundle contexts. Heavy exports support full repository roots and CVDP
wrappers with public docs. Heavy tasks containing the legacy
`../../external:/code/external` mount declaration are now accepted. Harbor
supplies the prepared repository at `/code`, matching native execution, and
ignores the obsolete mount declaration without reading or mounting its host path.

Both verifiers prevent late success from overwriting a failed overlapping retry.
Standard retries replace stale artifact snapshots, and reward/command summaries
remain readable by the host importer under restrictive umasks.

**Regenerate Harbor task exports after upgrading.** Existing task directories
contain copies of the verifier templates and do not inherit these fixes.

Harbor support excludes remote repository contexts, commercial tools,
comprehension scoring, custom image builds, and unsupported network or mount
declarations. Services share a container and a verifier time budget, unlike
native per-service containers and budgets. CPU, swap, user, storage enforcement,
hidden-source mount permissions, and retry behavior also differ. Sampled grading
parity does not establish general execution or model-performance equivalence.
See [Harbor scope and configuration](README_HARBOR.md).

#### Codex CLI adapter

The new native Docker adapter is a counterpart to the Claude Code adapter. It
pins Codex CLI **0.155.0**, supports model and reasoning-effort settings, and
provides API-key and explicit host-login authentication modes with isolated
runtime state. OSS and local commercial verification image variants are
available. Licensed commercial images must remain local.

An optional sequential launcher stages evaluation inputs privately and checks
report consistency. It does not provide a validated full leaderboard sweep or
automatic resume. See the [Codex adapter](examples/codex-agent/README.md) and
[launcher guide](tools/CODEX_LEADERBOARD.md).

### Validation and limits

| Area | Evidence and scope |
| --- | --- |
| Final runtime regression checks | 239 offline tests passed. Six controlled Docker retry tests and six production Harbor pass/fail/timeout trials passed on the same runtime contents. |
| Native sanity | Earlier candidate revisions passed 1327/1328 golden code-generation controls initially; the remaining synthesis case passed a separate 6 GiB retry. A separate negative-control memory retry also completed without resource termination. Timeout and directory-quota negatives remain bounded failure outcomes. LLM judge-dependent comprehension scoring was not run. |
| Harbor grading parity | A sample of 28 standard and two heavy tasks matched across 60 paired task/mode comparisons: 30/30 golden controls and 0/30 unchanged controls passed on each backend. This is 120 primary executions and 76 paired service outcomes. |
| Heavy mount fix | Four additional paired verification checks matched native and Harbor results. These are grading checks, not new model scores. |
| Codex execution | Native live checks covered OSS, heavy, and local commercial tasks. Three tasks exercised through both native and Harbor Codex had matching pass/fail outcomes; replaying the exact Harbor candidates through the native grader also agreed in all three cases. |

The broad sanity and parity runs span earlier candidate revisions. Later
changes received focused reruns; the whole benchmark was not rerun on the final
release tree. Six GiB per harness was sufficient for the documented native
resource retries, but is not a guarantee for all tasks or concurrency levels.

Live Codex checks used host-login authentication. The native API-key path was
checked with a loopback API fixture; live stock Harbor Codex API-key
authentication was not validated. The Harbor live runs used a custom
host-login adapter. These small samples validate execution and grading paths,
not model rankings or reproducible model-generation parity.

For comparisons, retain dataset hashes, runner commits, backend and CLI
versions, resource settings, and the original reports. Use a fresh output prefix
when prompts change so cached model responses are not reused. See
[evaluation compatibility](README_FULL.md#v120-evaluation-compatibility).

### Acknowledgments

- [@wh31607](https://github.com/wh31607): [PR #54](https://github.com/NVlabs/cvdp_benchmark/pull/54)
- [@Surya-Gunukula](https://github.com/Surya-Gunukula): [PR #36](https://github.com/NVlabs/cvdp_benchmark/pull/36)
- [@innocentmchry](https://github.com/innocentmchry): [PR #43](https://github.com/NVlabs/cvdp_benchmark/pull/43)
- [@jan-o-e](https://github.com/jan-o-e): [PR #51](https://github.com/NVlabs/cvdp_benchmark/pull/51)

## Unversioned infrastructure updates (May–June 2026)

- Added local repository contexts for heavy agentic tasks, followed by direct
  Git bundle support. See [PR #47](https://github.com/NVlabs/cvdp_benchmark/pull/47)
  and the [bundle support commit](https://github.com/NVlabs/cvdp_benchmark/commit/d54edc9c6d568f37cc58ae5c7e7cd1a6352405d2).
- Added an OpenRouter provider factory. See
  [PR #48](https://github.com/NVlabs/cvdp_benchmark/pull/48).
- Added the Claude Code agent adapter, with authentication and
  environment passthrough, writable runtime directories, and heavy workspace
  selection. See [PR #49](https://github.com/NVlabs/cvdp_benchmark/pull/49).

## v1.1.0

- Added a pinned OSS simulation toolchain image and updated default image settings.
  The toolchain uses cocotb 2.0.1, Icarus Verilog 13, Verilator 5.038, and Yosys
  0.40. Refreshed the checked-in v1.1.0 example harnesses. See
  [PR #46](https://github.com/NVlabs/cvdp_benchmark/pull/46).
- **Dataset changes:** published heavy agentic tasks with sanitized Git context
  bundles, split them into commercial and noncommercial variants, and updated
  harnesses for the pinned toolchain. See the [dataset release notes][dataset-history].

## v1.0.4

- Refreshed the checked-in examples for v1.0.4. See the
  [example update](https://github.com/NVlabs/cvdp_benchmark/commit/f34c7d15f51e66927aab62b5e13beaf8eabbe22c).
- Accompanying infrastructure updates pinned Python dependencies, improved
  subjective scoring and error logging, fixed patch application for missing
  end-of-file newlines, and preserved dots in problem identifiers when generating
  reports. See the [runner fixes](https://github.com/NVlabs/cvdp_benchmark/commit/35d3713ae8f8db8e7db32854cf2b3de834e60d0f).
- **Dataset changes:** corrected cocotb, pytest, and Docker image version pinning.
  See the [dataset release notes][dataset-history].

## v1.0.3

- **Dataset-only update:** corrected a code-generation test harness. See the
  [dataset release notes][dataset-history].

## v1.0.2

- **Dataset-only update:** split datasets into commercial and noncommercial
  variants. See the [dataset release notes][dataset-history].

## v1.0.1

- Added checked-in example datasets and expanded the getting-started
  documentation. See the [examples and documentation update](https://github.com/NVlabs/cvdp_benchmark/commit/c69d4b19df857d3e2be75dbc46214b2003bfcf08).
- **Dataset changes:** added code-generation tasks and improved test harnesses.
  See the [dataset release notes][dataset-history].

## v1.0.0

- Initial public infrastructure for non-agentic evaluation and Docker-based
  agent workflows, including sample generation, benchmark execution, and reports.
  See the [initial infrastructure commit](https://github.com/NVlabs/cvdp_benchmark/commit/b0f7c6796ce2c8e7ab1a4cafdc12359218857689).
- **Dataset release:** introduced code-generation and design/verification
  comprehension tasks. See the [dataset release notes][dataset-history].

[dataset-history]: https://huggingface.co/datasets/nvidia/cvdp-benchmark-dataset/blob/main/CHANGELOG
