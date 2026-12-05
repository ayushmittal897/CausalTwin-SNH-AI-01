# Local startup script for CausalTwin (Windows PowerShell)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating Python virtual environment..."
    python -m venv .venv
    .\.venv\Scripts\pip.exe install -r requirements.txt
}

if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "Building frontend production bundle..."
    Push-Location frontend
    npm install
    npm run build
    Pop-Location
}

Write-Host "Starting CausalTwin on http://127.0.0.1:8000 ..."
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
