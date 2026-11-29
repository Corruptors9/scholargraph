"""Run algorithm tests and both legacy/research provenance checks without HTTP."""
import subprocess
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for arguments in (["-m", "unittest", "discover", "-s", "tests", "-v"],
                  ["scripts/verify_data.py"], ["app.py", "verify"]):
    subprocess.run([sys.executable, *arguments], check=True, cwd=ROOT)
node = shutil.which("node")
if node:
    subprocess.run([node, "--test", "tests/test_graph_view.js"], check=True, cwd=ROOT)
else:
    print("Node.js is unavailable; browser graph tests skipped. Run node --test tests/test_graph_view.js when available.")
print("All checks passed.")
