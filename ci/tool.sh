#!/usr/bin/env bash
# Runs the app's own noise tool on one public sample photo, start to finish.
# NAME, PHOTO, LEVEL and EXTRA (further arguments of the tool, for a quick try) come from the workflow.
# FILES=laptop: while it works, only the model files the owner's laptop has are here (the judges get the others back).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
case "$NAME" in *[!A-Za-z0-9_-]*|"") echo "odd name"; exit 1;; esac
case "$LEVEL" in clean|balanced|strong) ;; *) echo "odd level"; exit 1;; esac
lscpu | grep -E "^Model name|^CPU\(s\)"
case "${FILES:-all}" in all|laptop) ;; *) echo "FILES is all or laptop"; exit 1;; esac
OTHERS=(weights/google weights/finders weights/people weights/crowd code/DIS code/TRACER code/InSPyReNet)
if [ "${FILES:-all}" = laptop ]; then
  for part in "${OTHERS[@]}"; do
    if [ -e "models/$part" ]; then mkdir -p "aside/$(dirname "$part")"; mv "models/$part" "aside/$part"; fi
  done
fi
cd engine
echo "=== $(date -u +%H:%M:%S) the tool: photo $PHOTO, $LEVEL $EXTRA"
# shellcheck disable=SC2086  # EXTRA is a list of arguments
nice -n 10 python -u tests/tool_run.py "$PHOTO" "$LEVEL" "../results/real/$NAME" --threads 4 $EXTRA
if [ "${FILES:-all}" = laptop ]; then
  for part in "${OTHERS[@]}"; do
    if [ -e "../aside/$part" ]; then mv "../aside/$part" "../models/$part"; fi
  done
fi
echo "=== $(date -u +%H:%M:%S) over"
