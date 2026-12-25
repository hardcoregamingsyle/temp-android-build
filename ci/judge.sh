#!/usr/bin/env bash
# Adds one version of the finder layer to a practised picture and asks every AI about the result.
# NAME, PHOTO, LAYER (its settings; "none" = no layer) and TURN (a short name for this version) come from the workflow.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
case "$NAME$TURN" in *[!A-Za-z0-9_-]*|"") echo "odd name"; exit 1;; esac
lscpu | grep -E "^Model name|^CPU\(s\)"
OUT=../results/real
RUN="$OUT/${NAME}_$TURN"
cd engine
at() { echo "=== $(date -u +%H:%M:%S) $* ($(free -m | awk '/^Mem/ {print $7}') MB free, least so far $(cat /tmp/least 2>/dev/null || echo ?))"; }
( least=999999; while sleep 5; do now=$(free -m | awk '/^Mem/ {print $7}'); if [ "$now" -lt "$least" ]; then least=$now; echo "$least" > /tmp/least; fi; done ) &
WATCH=$!
trap 'kill $WATCH' EXIT
mkdir -p "$RUN"
cp "$OUT/$NAME/results.json" "$RUN/"
if [ "$LAYER" = none ]; then
  cp "$OUT/$NAME/photo${PHOTO}_protected.png" "$RUN/"
else
  at "finder layer: $LAYER"
  BASE="base=$OUT/$NAME/photo${PHOTO}_protected.png"
  case " $LAYER " in *" bare=1 "*)  # this layer alone, on the untouched photo: the practised picture is not used
    BASE="nobase=1"
    printf '{"photo": %d, "practised": [], "finders practised": []}' "$PHOTO" > "$RUN/results.json";;
  esac
  # shellcheck disable=SC2086
  nice -n 10 python -u tests/finder_layer.py "$PHOTO" "$RUN/photo${PHOTO}_protected.png" "$BASE" threads=4 judge=1 $LAYER
fi
at "main-subject AIs and Google's phone models"
broken=0  # a finder that breaks down makes the job red at the end, but the rest is still asked
nice -n 10 python -u tests/finders_exam.py "$RUN" threads=4 || broken=$?
at "all cut-out questions"
nice -n 10 python -u tests/rejudge.py "$RUN" threads=4
at "the face on its own"
nice -n 10 python -u tests/facecut.py "$RUN" "photo=$PHOTO" threads=4 || broken=$?
cp "$OUT/looks/facecut_photo${PHOTO}.json" "$RUN/facecut.json" || true
at "result"
python tests/tally_runs.py "$OUT" "${NAME}_$TURN"
python tests/tally_runs.py "$OUT" "${NAME}_$TURN" bar=0.4 | tail -n 1
at "over"
exit "$broken"
