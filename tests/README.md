Run the offline regression suite from the repository root with the project
Python environment active:

```bash
python -m unittest discover -s tests -v
```

Install development dependencies and run the same checks as CI:

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

Ruff is pinned in `requirements-dev.txt`. Its rule set checks syntax,
invalid comparisons/control flow, undefined names, and unused imports/locals.
Linting and formatting cover all maintained Python entrypoints (`run_*.py`),
`src/` including shipped Harbor verifier templates, `tests/`, `tools/`, and
`examples/`. Embedded dataset harnesses remain outside this infrastructure scope.
GitHub Actions runs these checks on Python 3.11 and 3.12 with synthetic fixtures,
read-only repository permissions, and no model credentials or private inputs.
A separate Python 3.12 job installs `requirements-harbor.txt` into a fresh
isolated environment, checks dependency consistency, and imports Harbor's job
and environment factory. This catches dependency API failures hidden by
`harbor --version`; it does not launch containers or call model APIs.

The suite covers Git bundle handling, copilot prompt/writeback behavior,
filename contracts for non-agentic tasks converted to agentic mode,
Pass@k reporting, timeout accounting, early configuration validation, generated
Docker memory settings, report provenance, and public heavy-workspace docs.
Replay tests exercise file replacement, selected/batch CLI and wrapper paths,
malformed records, stale output rejection, and propagation of sample failures.
Preparation tests check required file contents, declared absent outputs,
write failures, and errors crossing worker-thread boundaries before grading.
Patch-parser tests cover empty ranges, clearing files, reverse application,
header-like hunk contents, explicit EOF markers, and legacy newline behavior.
They compare synthetic boundary cases with Git and exercise native and converted
golden preparation without reading benchmark references.
Harbor tests cover conversion, verifier command execution, failed/repeated
trial imports, selection, and composite reporting. Harbor CLI calls are mocked;
the generated verifier runs only harmless synthetic commands in temporary files.
It uses synthetic fixtures and mocked model/process calls; it does not call
model APIs, launch containers, or read reference solutions. Compose
configuration checks require the Docker Compose CLI and skip when unavailable.

The separate `tools/verify_native_live.py` and `tools/verify_harbor_live.py`
smoke checks launch real Docker containers using only synthetic fixtures. CI
builds a shared OSS simulator image and runs both; local runs are opt-in. See
[README_HARBOR.md](../README_HARBOR.md#synthetic-live-smoke-test) for setup and
the `--prepare-only` option. `tools/verify_harbor_agent.py` additionally makes
model requests to verify agent-created RTL over two attempts. The model-backed tool is not run by CI. None of these smoke tools is part of
unittest discovery.
