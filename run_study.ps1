$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

.venv\Scripts\python.exe -m pip install -r requirements.txt pytest==9.0.2
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe run_experiments.py `
    --profile paper --hikers 10 --iterations 10 --folds 3 --runs 5

Write-Host "Study complete. Artifacts are in results/."
