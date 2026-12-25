#!/usr/bin/env bash
# Asks further AIs about finished pictures of one photo. PHOTO and PANELS come from the workflow:
# "far" = three AIs nothing is practised on by default, "meta" = SAM 2.1 in all four sizes, "far meta" = both.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
for panel in $PANELS; do
  case "$panel" in far|meta) ;; *) echo "there is no panel called $panel"; exit 1;; esac
done
OUT=results/real
rm -f $OUT/_judged_far_* $OUT/_judged_meta_* $OUT/*/judged_far.json $OUT/*/judged_meta.json
ls $OUT
mkdir -p out && cd engine
failed=0 asked=0
for run in ../$OUT/*_p"${PHOTO}"_*/; do
  name="$(basename "$run")"
  if [ ! -f "$run/photo${PHOTO}_protected.png" ] || [ ! -f "$run/results.json" ]; then echo "$name: no picture, left out"; continue; fi
  for panel in $PANELS; do
    echo "=== $(date -u +%H:%M:%S) $name, $panel panel"
    nice -n 10 python -u tests/rejudge.py "$run" threads=4 "panel=$panel" || { failed=1; continue; }
    asked=$((asked + 1))
    mkdir -p "../out/$name" && cp "$run/judged_$panel.json" "../out/$name/"
    cp "../$OUT/_judged_${panel}_unprotected_photo${PHOTO}.json" ../out/
  done
done
if [ "$asked" = 0 ]; then echo "no picture of photo $PHOTO was found to ask about"; exit 1; fi
exit $failed
