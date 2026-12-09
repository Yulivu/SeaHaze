# P5 forum cleaning pilot

Date: 2026-12-09. Aggregate counts only; no thread text is included.

## Scope

- One Roleplay-Forums one-on-one parquet shard.
- 131,322 rows, 2,921 threads.
- HTML stripping, adult-marker filtering, conservative explicit/minor keyword
  filtering, strict two-user alternation, and 3K-32K token filtering.
- The pilot wrote 17 private cleaned dialogues with 1,345 messages to a
  mode-0600 JSONL file. The file is not part of the aggregate report.

## Aggregate funnel

| Stage | Threads | Share of prior stage |
|---|---:|---:|
| All threads | 2,921 | 1.0000 |
| Exactly two non-empty usernames | 2,529 | 0.8658 |
| At least 30 messages | 802 | 0.3171 |
| No adult metadata marker | 801 | 0.9988 |
| No conservative minor keyword | 73 | 0.0911 |
| No conservative explicit keyword | 24 | 0.3288 |
| Strict two-user alternation | 18 | 0.7500 |
| 3K-32K stripped-HTML tokens | 17 | 0.9444 |

The minor stage has very low yield because the pilot uses a deliberately broad
keyword filter. The rejection count is not an estimate of the actual minor
prevalence. The adult and explicit stages are also keyword filters, not
content classifiers.

## Limits

- This is a one-shard pilot, not a full-corpus cleaning run.
- The pilot does not establish that retained text is risk-free.
- No vLLM generation, benchmark construction, or method change was performed.
- Existing raw data and private source files were preserved.
