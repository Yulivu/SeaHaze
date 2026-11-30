# Supplement 21 model and runtime source table

This table uses the loaded directory and runtime metadata. Where a directory
name disagrees with the rendered-template or architecture evidence, both are
reported. Missing evidence is marked `CANNOT_FIND`.

| Step | Actual loaded 27B directory | Version/content evidence | Evidence | Report label |
|---|---|---|---|---|
| E0 generation and judge | `/data/models/Qwen/Qwen3.8-27B` | Old directory version not retained | `logs/s12-a-original-20261126-r1.log`; `HANDOFF_20261125.md` | Qwen3.8-27B |
| Supplement 12 | `/data/models/Qwen/Qwen3.8-27B` | Old directory version not retained | `logs/s12-a-original-20261126-r1.log` | Qwen3.8-27B |
| Supplement 13 | `CANNOT_FIND` | `CANNOT_FIND` | No separately named run artifact | `CANNOT_FIND` |
| Supplement 14 | `/data/models/Qwen/Qwen3.8-27B` | Old directory version not retained | `logs/s14_t3_20261127.log`; `logs/s14_55_20261127.log` | Qwen3.8-27B |
| Supplement 15 | `/data/models/Qwen/Qwen3.8-27B` | Old directory version not retained | `logs/s15-shortctx-20261127-r1.log`; `scripts/s15_supp15.py` | Qwen3.8-27B |
| Supplement 16, 59 read heads + 32 answer heads | `/data/models/Qwen/Qwen3.8-27B` path | Runtime metadata says Qwen3.5 text template; 64 layers, 24 heads, head dim 256 | `runs/s16/s16-20261127-r5/s16_section2_metrics.json`; `runs/s16/s16-20261127-s34-r1/s16_section4_metrics.json` | Qwen3.8-27B |
| Supplement 17 | `/data/models/Qwen/Qwen3.8-27B` path | Uses Supplement 16 Qwen3.5-template runtime and selected heads | `runs/s17/s17-20261127-a-r1/s17a_metrics.json`; `logs/s17a-20261127-run.log` | Qwen3.8-27B |
| Supplement 18 natural wording + B none/explicit | `/data/models/Qwen/Qwen3.8-27B` path | Reuses Supplement 16 Qwen3.5-template runtime; exact old weight hash not retained | `runs/s18/s18-20261127-b-r1/s18_b_metrics.json` | Qwen3.8-27B |
| Supplement 19 k*, natural, rewrite | `/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9` | `Qwen/Qwen3.5-27B@81a287ca...` | `runs/s19/.../s19_add_a_metrics.json`, `s19_add_b_metrics.json` | Qwen3.5-27B |
| Supplement 20 hard negatives, A/B/C | `/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9` | `Qwen/Qwen3.5-27B@81a287ca...` | S20 metrics metadata | Qwen3.8-27B in some reports; actual 3.5 |
| Addendum Part 2 detection probe | `/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9` | `Qwen/Qwen3.5-27B@81a287ca...` | `probe/s20_probe_metrics.json` | Qwen3.8-27B in report; actual 3.5 |
| Addendum Part 3 detection/rewrite | `/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9` | `Qwen/Qwen3.5-27B@81a287ca...` | Part 3 log and script command | Qwen3.8-27B in report; actual 3.5 |

## Conclusions

- All Supplement 19, Supplement 20, and addendum model-dependent results are
  valid **Qwen3.5-27B** results. They are relabelled, not invalidated.
- Supplement 18 used the `/data/models/Qwen/Qwen3.8-27B` directory label, while
  Supplement 19 used `/data/yuli/models/qwen3.5-27b/81a287c`. The old
  `/data/models/Qwen/Qwen3.8-27B` weight bytes were not archived, so exact
  weight identity cannot be re-proven now. Runtime evidence indicates the
  Qwen3.5 template and architecture. The `1/76` versus `17/76` difference
  therefore cannot be attributed to a proven model-version change.
- The 59 read-time heads and 32 answer-time heads were selected under the
  `/data/models/Qwen/Qwen3.8-27B` directory label, but the runtime metadata and
  template evidence identify Qwen3.5 behavior. Supplement 21 does not reselect
  them.

## Runtime

- Supplement 20 B and addendum Part 3 interpreter:
  `/data/yuli/envs/vllm/bin/python`
- Environment snapshot:
  `artifacts/migration_20261128/pip-freeze/vllm.txt`
- `transformers 5.17.0`, `torch 2.13.0+cu130`, `vllm 0.31.0`
- Supplement 16/17 logs explicitly show
  `causal_conv1d ... falling back to reference PyTorch`.
- Every Supplement 20 log contains no fallback/causal-conv1d warning, and the
  frozen environment contains `causal_conv1d==1.7.0`. The 11-28 S20 runs are
  therefore recorded as using the fast kernel implementation.
