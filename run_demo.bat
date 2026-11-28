@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run: python scripts\setup.py --download-model
  exit /b 1
)
echo Open http://127.0.0.1:8765 after the server starts.
".venv\Scripts\python.exe" app.py serve --port 8765
