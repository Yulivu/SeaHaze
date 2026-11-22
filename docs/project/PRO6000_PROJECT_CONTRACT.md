# Pro6000 Project Contract

Status: `setup-complete-waiting-experiment-approval-2026-11-22`

Project: ACL SeaHaze / P0b

Code root: `/home/wml/Yuli/ACL_SeaHaze` (currently absent on Pro6000)

Code revision:

```text
Baseline setup commit: 538e772b450801b7bf87fcdabaabe14906a0aa34
Supplementary pre-run commit: resolve from `git rev-parse HEAD`
Working-tree manifest: see `docs/project/LOCAL_CODE_MANIFEST.json`
Manifest file: docs/project/LOCAL_CODE_MANIFEST.json
```

The remote transfer must reproduce this manifest before any smoke or formal
run.

Project data root: `/data/yuli/projects/ACL_SeaHaze` (currently absent)

Project data layout:

```text
data/staging/
data/processed/
models/staging/
envs/acl-seahaze/
runs/
checkpoints/
logs/
cache/
artifacts/
```

Raw-data candidate IDs and pinned revisions:

```text
/data/yuli/raw_data/longmemeval-cleaned/98d7416c24c778c2fee6e6f3006e7a073259d48f/
/data/yuli/raw_data/memoryagentbench/7ea066982b140a19337e17e60d45d4076e042faf/
/data/yuli/raw_data/pippa/6412b0cae4d879b678e7a33df3ba076b9581f4d4/
/data/yuli/raw_data/squad/7b6d24c440a36b6815f21b70d25016731768db1f/
```

Selected download bytes before manifests:

```text
LongMemEval oracle + S: 292,771,945 bytes
MemoryAgentBench Conflict_Resolution: 1,491,588 bytes
PIPPA deduplicated JSONL: 256,837,235 bytes
SQuAD train parquet: 14,458,314 bytes
Qwen3-8B model files: 16,397,431,693 bytes
Qwen3-4B model files: 8,060,896,856 bytes
Total selected payload: approximately 25.0 GB
```

Raw publication is approved after staging manifests are verified. Existing raw
versions are never overwritten.

Shared model IDs:

```text
Qwen/Qwen3-8B
Qwen/Qwen3-4B
```

Model revisions and approved final locations:

```text
Qwen3-8B  b968826d9c46dd6066d109eabc6255188de91218
          /data/yuli/weights/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218/
Qwen3-4B  1cfa9a7208912126459214e8b04321603b3df60c
          /data/yuli/weights/qwen3-4b/1cfa9a7208912126459214e8b04321603b3df60c/
```

Models are downloaded first under project staging, hashed, and verified. Only
then are they published as new immutable versions under `/data/yuli/weights`.
No existing shared model is overwritten:

```text
/data/yuli/projects/ACL_SeaHaze/models/staging/<model-id>/<revision>/
```

Allowed GPUs and observed UUIDs:

```text
GPU0  GPU-78066ba6-1d3d-7e54-0312-882b96d49650
GPU1  GPU-c2bb592a-88ad-a45a-fdb7-f174dbdc81d9
```

GPU2 and GPU3 are forbidden. At the 2026-11-22 read-only preflight, GPU0 was
carrying a vLLM engine; GPU1 later became free. At each experiment launch,
select whichever of GPU0/GPU1 is free. A later preflight must still confirm
clean state. If only one allowed GPU is free, run A -> B -> C -> D serially; if
two are free, run A on one and B1/B2 on the other. This project will not kill
or preempt anyone else's process.

Environment lock: project venv at
`/data/yuli/projects/ACL_SeaHaze/envs/acl-seahaze`, with package and CUDA
versions recorded in the run metadata.

Smoke run: not started; setup checks did not run model forward passes

Formal run: forbidden until explicit experiment approval after setup

Log: `/data/yuli/projects/ACL_SeaHaze/logs/<run-id>.log`

Output directory: `/data/yuli/projects/ACL_SeaHaze/runs/<stage>/<run-id>/`

Result checksum: generated after each run

Connection values stay outside the repository. Private keys and secrets are
never tracked. The shared Pro6000 machine is not shut down by this project.

## Approved setup scope

- Transfer source code and verify the local working-tree manifest.
- Create the project data, cache, environment, staging, run, log, checkpoint,
  and artifact directories.
- Install the project Python environment and test dependencies.
- Download the pinned public datasets and models through `hf-mirror.com`.
- Verify byte counts and SHA-256 manifests.
- Publish approved dataset versions under `/data/yuli/raw_data`.
- Publish approved model versions under `/data/yuli/weights`.
- Run code tests and infrastructure checks that do not perform the research
  experiment.
- Include the 50-message PIPPA refusal check at the start of Stage A.
- Record the Git commit in every stage result note.

Experiments A, B, C, and D remain blocked pending separate approval.

## Setup result

The approved setup phase is complete. Dataset and model manifests verify,
official PatchKV imports at the pinned commit, and remote code tests pass.
GPUs were not used for a research task. The ignored setup report records the
exact asset paths, hashes, environment versions, and GPU snapshot.
