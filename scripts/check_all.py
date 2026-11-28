"""Run algorithm tests and both legacy/research provenance checks without HTTP."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for arguments in (["-m", "unittest", "discover", "-s", "tests", "-v"],
                  ["scripts/verify_data.py"], ["app.py", "verify"]):
    subprocess.run([sys.executable, *arguments], check=True, cwd=ROOT)
print("All checks passed.")
