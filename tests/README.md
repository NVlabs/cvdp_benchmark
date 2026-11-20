Run the offline regression suite from the repository root with the project
Python environment active:

```bash
python -m unittest discover -s tests -v
```

The suite covers Git bundle handling, copilot prompt/writeback behavior,
Pass@k reporting, timeout accounting, and generated Docker memory settings.
It uses synthetic fixtures and mocked model/process calls; it does not call
model APIs, launch containers, or read reference solutions. Compose
configuration checks require the Docker Compose CLI and skip when unavailable.
