#!/usr/bin/env bash
# One machine's share of teaching the painter: marks the people in its photos, then practises.
# GROUP, WORKER, MINUTES, SHELF (number of the shared shelf, or empty) and MORE (further settings) come from the workflow.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
case "$GROUP$WORKER$SHELF" in *[!A-Za-z0-9_-]*|"") echo "odd name"; exit 1;; esac
lscpu | grep -E "^Model name|^CPU\(s\)"
if [ -n "${BEGAN:-}" ]; then # the machine is switched off after six hours: be done, and have everything handed in, before
  LEFT=$(( 340 - ($(date +%s) - BEGAN) / 60 ))
  if [ "$MINUTES" -gt "$LEFT" ]; then echo "only $LEFT minutes are left"; MINUTES=$LEFT; fi
fi
SIGN_IN="${GH_TOKEN:-}"; unset GH_TOKEN  # only the practice itself needs it, for the shelf
cd engine
echo "=== $(date -u +%H:%M:%S) who is in the photos"
python -u tests/painter_masks.py ../practice threads=2 part=0 parts=2 & ONE=$!
python -u tests/painter_masks.py ../practice threads=2 part=1 parts=2
wait "$ONE"
START=""
if [ -f ../earlier/painter.pt ]; then START="start=../earlier/painter.pt"; fi
echo "=== $(date -u +%H:%M:%S) practice, $MINUTES minutes: $MORE"  # MORE is a list of name=value settings
if [ -n "$SHELF" ]; then export GH_TOKEN="$SIGN_IN"; fi
# shellcheck disable=SC2086
nice -n 10 python -u tests/painter_train.py ../practice ../out "minutes=$MINUTES" "worker=$WORKER" threads=4 ${SHELF:+"shelf=$SHELF"} $START $MORE
echo "=== $(date -u +%H:%M:%S) over"
