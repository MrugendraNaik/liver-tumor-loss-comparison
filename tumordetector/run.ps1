# Start the TumorDetector workstation.
#
#   .\run.ps1          production - serves the built UI from the API on :8077
#   .\run.ps1 -Dev     development - API on :8077 plus Vite hot reload on :5173

param([switch]$Dev)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'

if (-not (Test-Path $python)) {
    Write-Error "No virtualenv found at $python. Create it with:  python -m venv .venv"
}

if (-not $Dev -and -not (Test-Path (Join-Path $root 'frontend\dist\index.html'))) {
    Write-Host 'Building the frontend...' -ForegroundColor Cyan
    Push-Location (Join-Path $root 'frontend')
    if (-not (Test-Path 'node_modules')) { npm install }
    npm run build
    Pop-Location
}

if ($Dev) {
    Write-Host 'API      http://127.0.0.1:8077' -ForegroundColor Green
    Write-Host 'UI (dev) http://localhost:5173' -ForegroundColor Green
    Push-Location (Join-Path $root 'frontend')
    if (-not (Test-Path 'node_modules')) { npm install }
    Start-Process npm -ArgumentList 'run', 'dev'
    Pop-Location
} else {
    Write-Host 'Open http://127.0.0.1:8077' -ForegroundColor Green
}

Push-Location (Join-Path $root 'backend')
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8077
Pop-Location
