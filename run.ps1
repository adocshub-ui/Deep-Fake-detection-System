# PowerShell Script to Run Deepfake Detection System
# Double-click this file or run: .\run.ps1

Write-Host "======================================" -ForegroundColor Cyan
Write-Host "  Deepfake Detection System" -ForegroundColor Green
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""

# Check if Python is installed
Write-Host "Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✓ $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ Python not found!" -ForegroundColor Red
    Write-Host "Please install Python from https://www.python.org/downloads/" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit
}

# Navigate to project directory
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptPath
Write-Host "Working directory: $scriptPath" -ForegroundColor Gray
Write-Host ""

# Check if app.py exists
if (-not (Test-Path "app.py")) {
    Write-Host "✗ app.py not found in current directory!" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit
}

# Check if models directory exists
if (-not (Test-Path "models")) {
    Write-Host "⚠ Warning: 'models' directory not found!" -ForegroundColor Yellow
}

# Stop any existing Python processes running app.py (optional)
Write-Host "Checking for existing server..." -ForegroundColor Yellow
$existingProcess = Get-Process python -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -like "*python*" -and (Get-WmiObject Win32_Process -Filter "ProcessId = $($_.Id)").CommandLine -like "*app.py*"
}
if ($existingProcess) {
    Write-Host "⚠ Found existing server. Stopping it..." -ForegroundColor Yellow
    Stop-Process -Id $existingProcess.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

Write-Host ""
Write-Host "======================================" -ForegroundColor Cyan
Write-Host "  Starting Flask Server..." -ForegroundColor Green
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Server will start at: http://localhost:5000" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Gray
Write-Host ""

# Run the Flask application
try {
    python app.py
} catch {
    Write-Host ""
    Write-Host "✗ Error starting server: $_" -ForegroundColor Red
    Write-Host ""
    Write-Host "Troubleshooting:" -ForegroundColor Yellow
    Write-Host "1. Make sure all dependencies are installed: pip install flask torch torchvision opencv-python" -ForegroundColor Gray
    Write-Host "2. Check if port 5000 is available" -ForegroundColor Gray
    Write-Host "3. Verify app.py exists in the current directory" -ForegroundColor Gray
    Write-Host ""
    Read-Host "Press Enter to exit"
}

