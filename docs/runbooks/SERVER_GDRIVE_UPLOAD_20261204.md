# Server To Google Drive Upload Runbook

Date: 2026-12-04

Use this runbook for another project on the same server. Google Drive OAuth is
already configured on the server as the rclone remote named `gdrive`. Do not run
OAuth again and do not copy or display the rclone configuration file.

## Safety Rules

- Upload only from the server. The local Mac browser was used only for the
  one-time OAuth callback; file data does not need to pass through the Mac.
- Do not use `rclone sync`, `rclone delete`, or any destructive command.
- Use a project-specific Drive folder.
- Never upload `.env`, SSH keys, access tokens, cloud credentials, cookie jars,
  or `rclone.conf`.
- Do not paste OAuth token JSON into chat or logs.
- If a share link is not appropriate, upload without `rclone link` and set
  permissions explicitly in the Drive UI.

## 1. Confirm The Existing Remote

```bash
rclone listremotes
rclone about gdrive: --json
rclone lsd gdrive: --max-depth 1
```

Expected remote name: `gdrive:`.

The configured `drive.file` scope allows access to files and folders created by
this rclone client. It does not expose the whole Drive tree.

## 2. Pack The Project

Use a unique project and date in every path. Example:

```bash
PROJECT=OTHER_PROJECT
DATE=$(date +%Y%m%d)
STAGE=/data/yuli/runs/s34/${PROJECT}_${DATE}
ARCHIVE=/data/yuli/${PROJECT}_${DATE}.tar.gz

mkdir -p "$STAGE"
# Build the project-specific staging tree here.
find "$STAGE" -type f ! -name manifest.tsv \
  -printf '%P\t%s\n' | LC_ALL=C sort > "$STAGE/manifest.tsv"

tar --numeric-owner -czf "$ARCHIVE" -C "$(dirname "$STAGE")" "$(basename "$STAGE")"
stat -c '%s %n' "$ARCHIVE"
```

Before packing, replace absolute symlinks with real copies. A portable archive
must contain no symlinks:

```bash
find "$STAGE" -type l -print
```

The expected result is no output.

## 3. Scan For Credentials

Run a filename check and a token-pattern check. Report counts only; do not print
matching content.

```bash
find "$STAGE" -type f \( \
  -name '.env' -o -name '.env.*' -o \
  -iname '*credential*' -o -iname '*secret*' -o \
  -iname 'id_rsa' -o -iname 'id_ed25519*' \
\) | wc -l

grep -RIlE \
  'hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|OPENAI_API_KEY[[:space:]]*=|AWS_SECRET_ACCESS_KEY[[:space:]]*=' \
  "$STAGE" 2>/dev/null | wc -l
```

Both counts must be zero. If not, remove or redact the item from the staging
copy before packing. Never modify the only source copy.

## 4. Upload From The Server

Choose a unique Drive folder and file name:

```bash
DRIVE_DIR=gdrive:OTHER_PROJECT_20261204
DRIVE_FILE=${DRIVE_DIR}/OTHER_PROJECT_20261204.tar.gz

rclone mkdir "$DRIVE_DIR"
rclone copyto "$ARCHIVE" "$DRIVE_FILE" \
  --drive-chunk-size 16M \
  --retries 8 \
  --low-level-retries 20 \
  --stats 15s \
  --stats-one-line
```

If the network breaks, rerun the same `copyto` command. rclone resumes or checks
the existing upload instead of starting a separate manual process.

## 5. Verify The Upload

```bash
rclone lsjson "$DRIVE_DIR" --files-only
rclone check "$(dirname "$ARCHIVE")" "$DRIVE_DIR" \
  --include "$(basename "$ARCHIVE")" \
  --size-only --one-way
```

Compare the Drive-reported byte size with `stat -c %s "$ARCHIVE"`.

## 6. Create A Share Link

Only do this when anyone with the link is allowed to read the file:

```bash
rclone link "$DRIVE_FILE"
```

The Google default OAuth client can occasionally return a short-lived
`RATE_LIMIT_EXCEEDED` error on `rclone link`. The upload itself is already
complete if `lsjson` shows the correct size. Wait 60 seconds and retry once:

```bash
sleep 60
rclone link "$DRIVE_FILE"
```

Record the returned Google Drive URL. Do not rerun OAuth to work around a
per-minute quota error.

## 7. Final Report To Return

Report:

- source path on the server;
- Drive folder and file name;
- archive and extracted-payload byte counts;
- manifest entry count;
- missing, wrong-size, extra, and symlink counts;
- credentials filename count and token-pattern match count;
- Google Drive share URL, if sharing is permitted.

Do not report private generated text, prompts, judgments, tokens, credentials,
host details, or SHA256 values.
