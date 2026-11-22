# PatchKV Official Implementation Audit

Audit date: 2026-11-22

## Pinned revision

- Repository: `https://github.com/cusasak/PatchKV`
- Commit: `fd9f49063b905aea22b2d6d3cc429795fd1bea5b`
- License: MIT

The repository is fetched at runtime by `scripts/fetch_patchkv.sh` into
`<PROJECT_DATA_ROOT>/artifacts/third_party/PatchKV/<commit>`. It is not copied
into the tracked source tree.

The pinned official requirements are:

```text
transformers==4.57.1
datasets==4.4.1
accelerate==1.12.0
numpy==2.1.3
pandas==2.2.3
```

SeaHaze pins the same compatibility set so the official `RidgeAccumulator`
import can be exercised in the same project environment.

## Required implementation details

### Reference construction

`patching/references.py` implements three modes:

- `repeat-context`: the model repeats context chunks.
- `self_study`: fixed summary, fact aggregation, and JSON-format tasks; a
  generated question request is parsed into up to three questions, and the
  teacher answers each with the context available.
- `joint`: concatenates repeat-context and self-study sequences.

The P0b implementation follows `joint`.

### Keys and targets

`patching/patch.py` computes the key from the input to each layer's
`mlp.down_proj`, after the gate/up projection and activation. The target is the
teacher block output minus the corresponding student block output on aligned
reference tokens. Fitting is sequential from shallow to deep; each solved layer
is installed before the next layer is fitted.

### Ridge scaling and default

The default `--lam` is `0.001`. For a layer Gram matrix
`S_H = H.T @ H`, the official code computes:

```text
alpha = lambda0 * ||S_H||_F^2 / trace(S_H)
```

The diagonal of `S_H` is then incremented by `alpha`. Cholesky is the primary
solver; the current official code falls back to a general solve when Cholesky
fails.

## Differences in SeaHaze

- SeaHaze uses forward hooks and keeps patches in float32 instead of merging
  them into bf16 weights.
- SeaHaze adds an estimator-memory matrix `R` and six `R-tilde` variants.
- SeaHaze aligns reference suffixes by encoding a shared suffix separately for
  teacher and student, then asserting exact token equality.
- The B2 consistency gate compares SeaHaze against the pinned official solver
  and sequential-fit procedure before any Stage C or D evidence is accepted.
