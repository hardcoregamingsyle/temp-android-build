#!/usr/bin/env bash
# Practises the face layer on public sample photos and asks every face recogniser about the result.
# NAME, PHOTOS (like 1,2,3), PRACTISE (recognisers, or none) and MORE (further settings) come from the workflow.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
case "$NAME" in *[!A-Za-z0-9_-]*|"") echo "odd name"; exit 1;; esac
mkdir -p results/faces
cd engine
echo "=== $(date -u +%H:%M:%S) $NAME: photos $PHOTOS, practised on $PRACTISE $MORE"
# shellcheck disable=SC2086
nice -n 10 python -u tests/face_layer.py out=../results/faces "name=$NAME" "photos=$PHOTOS" "practise=$PRACTISE" threads=4 $MORE
echo "=== $(date -u +%H:%M:%S) over"
