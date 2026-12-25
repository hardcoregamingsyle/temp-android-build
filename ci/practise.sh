#!/usr/bin/env bash
# Practises the protective noise on one public sample photo.
# NAME, PHOTO, TEAM (the cut-out AIs), STEPS and MORE (further settings) come from the workflow.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
case "$NAME" in *[!A-Za-z0-9_-]*|"") echo "odd name"; exit 1;; esac
lscpu | grep -E "^Model name|^CPU\(s\)"
mkdir -p results/real
cd engine
echo "=== $(date -u +%H:%M:%S) practice: photo $PHOTO, $TEAM, $STEPS steps $MORE"
# shellcheck disable=SC2086  # MORE is a list of name=value settings
nice -n 10 python -u tests/screen.py . "$TEAM" 1.5-24 "$STEPS" "../results/real/$NAME" views=shrink_pad,local_crop share=1.0 chroma=0.25 \
  threads=4 blotch=0 edges=0 band=2 cap=32 soften=1 bandtex=1 "photo=$PHOTO" $MORE
echo "=== $(date -u +%H:%M:%S) over"
