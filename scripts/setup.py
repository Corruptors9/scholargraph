"""Create a local environment without replacing existing Python/GPU installations."""
import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--download-reranker", action="store_true")
    parser.add_argument("--minimal", action="store_true", help="Install only offline LSA/corpus/test dependencies")
    args = parser.parse_args()
    if args.minimal and (args.download_model or args.download_reranker):
        parser.error("--minimal cannot download neural models")
    environment = ROOT / ".venv"
    interpreter = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not interpreter.exists():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(environment)
    requirements = "requirements-minimal.txt" if args.minimal else "requirements.txt"
    subprocess.run([str(interpreter), "-m", "pip", "install", "--index-url", "https://pypi.org/simple", "-r", str(ROOT / requirements)], check=True, cwd=ROOT)
    if not (ROOT / ".env").exists():
        shutil.copyfile(ROOT / ".env.example", ROOT / ".env")
    if args.download_model:
        subprocess.run([str(interpreter), str(ROOT / "app.py"), "download-model"], check=True, cwd=ROOT)
    if args.download_reranker:
        subprocess.run([str(interpreter), str(ROOT / "app.py"), "download-reranker"], check=True, cwd=ROOT)
    print("Ready. Run .venv/Scripts/python.exe app.py serve on Windows, or .venv/bin/python app.py serve on Linux/macOS.")


if __name__ == "__main__":
    main()
