#!/usr/bin/env bash
# Runs on the AWS server: the three pilots in order, copying results to S3 every minute.
# Each pilot resumes from its run dir, so a restart only replays unfinished matches.
set -euo pipefail
sync_results() { aws s3 sync results "s3://$BUCKET/results" --only-show-errors; }
(while sleep 60; do sync_results || true; done) &
trap 'kill %1 2>/dev/null || true; sync_results || true' EXIT

uv run --frozen python scripts/llm_pilot.py --style neutral --run-dir results/pilot/neutral-forced
uv run --frozen python scripts/llm_pilot.py --style framed --run-dir results/pilot/framed
uv run --frozen python scripts/llm_pilot.py --style neutral+reasoning --run-dir results/pilot/reasoning

sync_results
shutdown -h now # terminates the instance
