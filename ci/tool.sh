#!/usr/bin/env bash
# Runs the app's own noise tool on one public sample photo, start to finish.
# NAME, PHOTO, LEVEL and EXTRA (further arguments of the tool, for a quick try) come from the workflow.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
case "$NAME" in *[!A-Za-z0-9_-]*|"") echo "odd name"; exit 1;; esac
case "$LEVEL" in clean|balanced|strong) ;; *) echo "odd level"; exit 1;; esac
lscpu | grep -E "^Model name|^CPU\(s\)"
cd engine
echo "=== $(date -u +%H:%M:%S) the tool: photo $PHOTO, $LEVEL $EXTRA"
# shellcheck disable=SC2086  # EXTRA is a list of arguments
nice -n 10 python -u tests/tool_run.py "$PHOTO" "$LEVEL" "../results/real/$NAME" --threads 4 $EXTRA
echo "=== $(date -u +%H:%M:%S) over"
