# Launch GAIA Studio on Windows talking to GAIA running in WSL2 (localhost:6414 & :8080)
param(
  [string]$GaiaWebUrl = "http://127.0.0.1:6414",
  [string]$GaiaAudioUrl = "http://127.0.0.1:8080",
  [switch]$BrowserOnly
)

$ErrorActionPreference = "Stop"
$StudioDir = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $StudioDir

try {
  $env:GAIA_WEB_URL = $GaiaWebUrl
  $env:GAIA_AUDIO_URL = $GaiaAudioUrl

  if (-not (Test-Path "node_modules")) {
    Write-Host "[GAIA Studio] Installing dependencies..." -ForegroundColor Cyan
    npm install
  }

  if (-not (Test-Path "dist\index.html") -or -not (Test-Path "dist-electron\main.cjs")) {
    Write-Host "[GAIA Studio] Building production bundle..." -ForegroundColor Cyan
    npm run build
  }

  if ($BrowserOnly) {
    Write-Host "[GAIA Studio] Starting web hub on http://127.0.0.1:6430 ..." -ForegroundColor Green
    Start-Process "http://127.0.0.1:6430"
    npm run start
  } else {
    Write-Host "[GAIA Studio] Launching native desktop app..." -ForegroundColor Green
    npm run start:desktop
  }
} finally {
  Pop-Location
}
