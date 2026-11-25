# Runbooks

## Local

```bash
uv sync --frozen --extra dev
.venv/bin/pytest
.venv/bin/seahaze toy-check
python3 scripts/check_portable_paths.py .
```

The 2026-11-25 local checkout move is recorded in
`docs/runbooks/MIGRATION_20261125.md`.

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

At each launch:

```bash
eval "$(
  "$PROJECT_DATA/envs/acl-seahaze/bin/python" \
    "$CODE_ROOT/scripts/select_pro6000_gpu.py" --shell
)"
```

GPU0/1 may be shared with other users. The selector chooses an allowed GPU with
at least 24 GB free by default and prefers GPU1 when both qualify. It never
uses GPU2/GPU3. If neither allowed GPU has headroom, wait. Never preempt another
job.

After every stage:

```bash
python "$CODE_ROOT/scripts/decide_from_csv.py" "$RUN_DIR" \
  --stage a --require-pass
```

Exit code `2` stops the pipeline. Stage A must first run the 50-message refusal
check and write `refusal_check.json`.
