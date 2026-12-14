#!/usr/bin/env bash
# Runs on the AWS server: Haiku's tournament entry, copying results to S3 every minute.
# The entry resumes from its run dir, so a restart only replays unfinished matches.
set -euo pipefail
sync_results() { aws s3 sync results "s3://$BUCKET/results" --only-show-errors; }
(while sleep 60; do sync_results || true; done) &
trap 'kill %1 2>/dev/null || true; sync_results || true' EXIT

# ENTRY_ARGS comes from terraform (var.entry_args): the full entry, or a short trial
# shellcheck disable=SC2086 # split into separate arguments on purpose
uv run --frozen python scripts/llm_entry.py --model haiku --style neutral $ENTRY_ARGS

sync_results
shutdown -h now # terminates the instance
