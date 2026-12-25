"""The real noise tool with very few steps: the same program, files and messages as on the
laptop, in minutes instead of hours. For the phone test."""
import runpy
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "engine" / "protect_photo.py"
sys.path.insert(0, str(TOOL.parent))
if "--levels" not in sys.argv:
    sys.argv += ["--steps", "3", "--finder-steps", "3"]
sys.argv[0] = str(TOOL)
runpy.run_path(str(TOOL), run_name="__main__")
