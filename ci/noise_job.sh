#!/usr/bin/env bash
# One measuring run: practise the noise on a sample photo, add the finder layer, judge the result.
# NAME, PHOTO, TEAM, STEPS, MORE (settings of the practice) and LAYER (settings of the finder layer) come from the workflow.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
case "$NAME" in *[!A-Za-z0-9_-]*|"") echo "odd name"; exit 1;; esac
lscpu | grep -E "^Model name|^CPU\(s\)|^L3" ; free -g | sed -n 2p
OUT=../results/real
mkdir -p results/real
cd engine
at() { echo "=== $(date -u +%H:%M:%S) $*"; }

at "practice: photo $PHOTO, $TEAM, $STEPS steps $MORE"
# shellcheck disable=SC2086  # MORE is a list of name=value settings
python -u tests/screen.py . "$TEAM" 1.5-24 "$STEPS" "$OUT/$NAME" views=shrink_pad,local_crop share=1.0 chroma=0.25 \
  threads=4 blotch=0 edges=0 band=2 cap=32 soften=1 bandtex=1 "photo=$PHOTO" $MORE

at "finder layer: $LAYER"
mkdir -p "$OUT/${NAME}_final"
cp "$OUT/$NAME/results.json" "$OUT/${NAME}_final/"
python -u tests/finder_layer.py "$PHOTO" "$OUT/${NAME}_final/photo${PHOTO}_protected.png" \
  "base=$OUT/$NAME/photo${PHOTO}_protected.png" threads=4 judge=2 $LAYER

at "finders never practised on"
python -u tests/finders_exam.py "$OUT/${NAME}_final" threads=4

at "all cut-out questions"
python -u tests/rejudge.py "$OUT/${NAME}_final" threads=4
python tests/compare_judged.py "$OUT" "${NAME}_final"
at "over"
