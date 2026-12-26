#!/usr/bin/env bash
# Runs the app's own noise tool on one public sample photo, start to finish.
# NAME, PHOTO, LEVEL and EXTRA (further arguments of the tool, for a quick try) come from the workflow.
# FILES=laptop: while it works, only the model files the owner's laptop has are here (the judges get the others back).
# FILES=small: those, and the ones the laptop would have after "tools/fetch_for_app.py --get small".
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
case "$NAME" in *[!A-Za-z0-9_-]*|"") echo "odd name"; exit 1;; esac
case "$LEVEL" in clean|balanced|strong) ;; *) echo "odd level"; exit 1;; esac
lscpu | grep -E "^Model name|^CPU\(s\)"
FILES=${FILES:-all}
case "$FILES" in all|laptop|small) ;; *) echo "FILES is all, laptop or small"; exit 1;; esac
OTHERS=(weights/google weights/finders weights/people weights/crowd code/DIS code/TRACER code/InSPyReNet)
if [ "$FILES" != all ]; then
  for part in "${OTHERS[@]}"; do
    if [ -e "models/$part" ]; then mkdir -p "aside/$(dirname "$part")"; mv "models/$part" "aside/$part"; fi
  done
fi
if [ "$FILES" = small ]; then  # the list is the laptop's own
  python -I -c "import sys; sys.path.insert(0, 'tools'); import fetch_for_app as f; print('\n'.join(place for place, *_ in f.GROUPS['small'][1]))" | tr -d '\r' > small.txt
  while read -r file; do mkdir -p "models/$(dirname "$file")"; ln "aside/$file" "models/$file"; done < small.txt
fi
cd engine
echo "=== $(date -u +%H:%M:%S) the tool: photo $PHOTO, $LEVEL $EXTRA"
# shellcheck disable=SC2086  # EXTRA is a list of arguments
nice -n 10 python -u tests/tool_run.py "$PHOTO" "$LEVEL" "../results/real/$NAME" --threads 4 $EXTRA
if [ "$FILES" != all ]; then
  for part in "${OTHERS[@]}"; do
    if [ -e "../aside/$part" ]; then rm -rf "../models/$part"; mv "../aside/$part" "../models/$part"; fi
  done
fi
echo "=== $(date -u +%H:%M:%S) over"
