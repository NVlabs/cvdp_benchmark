Run the offline regression suite from the repository root with the project
Python environment active:

```bash
python -m unittest discover -s tests -v
```

The suite covers Git bundle handling, copilot prompt/writeback behavior,
filename contracts for non-agentic tasks converted to agentic mode,
Pass@k reporting, timeout accounting, early configuration validation, generated
Docker memory settings, report provenance, and public heavy-workspace docs.
Harbor tests cover conversion, verifier command execution, failed/repeated
trial imports, selection, and composite reporting. Harbor CLI calls are mocked;
the generated verifier runs only harmless synthetic commands in temporary files.
It uses synthetic fixtures and mocked model/process calls; it does not call
model APIs, launch containers, or read reference solutions. Compose
configuration checks require the Docker Compose CLI and skip when unavailable.

The separate, opt-in `tools/verify_harbor_live.py` smoke test launches real
Harbor/Docker trials with synthetic fixtures and the no-op agent. See
[README_HARBOR.md](../README_HARBOR.md#synthetic-live-smoke-test) for setup and
the `--prepare-only` option. `tools/verify_harbor_agent.py` additionally makes
model requests to verify agent-created RTL over two attempts. Both smoke tools
are opt-in and are not part of unittest discovery.
