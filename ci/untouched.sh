#!/usr/bin/env bash
# Asks every AI about an untouched sample photo once, so that the runs need not repeat it.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
mkdir -p "results/real/untouched_photo$PHOTO"
cd engine
python - <<'PY'
import json, os, sys
sys.path.insert(0, "tests")
photo = int(os.environ["PHOTO"])
import run_real as R
from PIL import Image
run = R.PROJECT / "results" / "real" / f"untouched_photo{photo}"
Image.fromarray(R.load_photo(R.SAMPLES / R.PHOTOS[photo - 1])).save(run / f"photo{photo}_protected.png")
(run / "results.json").write_text(json.dumps({"photo": photo, "practised": [], "finders practised": []}))
PY
broken=0  # a finder that breaks down makes the job red at the end, but the rest is still asked
nice -n 10 python -u tests/finders_exam.py "../results/real/untouched_photo$PHOTO" threads=4 || broken=$?
nice -n 10 python -u tests/rejudge.py "../results/real/untouched_photo$PHOTO" threads=4
python tests/tally_runs.py ../results/real "untouched_photo$PHOTO"
exit "$broken"
