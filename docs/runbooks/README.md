# Runbooks

## Local

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/pytest
.venv/bin/seahaze toy-check
python3 scripts/check_portable_paths.py .
```

## Pro6000

The exact remote plan is in
`docs/project/PRO6000_PROJECT_CONTRACT.md`. Execution remains blocked until
that contract is explicitly approved.

The first approved remote action is a preflight, not a formal run:

```bash
bash scripts/pro6000_preflight.sh
```

The first compute action is a tiny smoke job on GPU0 or GPU1 after the model,
data, environment, and GPU UUID are recorded.
