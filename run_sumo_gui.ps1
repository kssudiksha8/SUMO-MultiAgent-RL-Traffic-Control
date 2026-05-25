# PowerShell script to run SUMO GUI with correct path
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$agentsPath = Join-Path $scriptPath "Agents"
$configFile = Join-Path $agentsPath "double.sumocfg"

Write-Host "Starting SUMO GUI..." -ForegroundColor Green
Write-Host "Config file: $configFile" -ForegroundColor Cyan
Write-Host ""

# Change to Agents directory
Set-Location $agentsPath

# Check if files exist
if (-not (Test-Path "double.sumocfg")) {
    Write-Host "ERROR: double.sumocfg not found!" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "double.net.xml")) {
    Write-Host "ERROR: double.net.xml not found!" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "double.rou.xml")) {
    Write-Host "ERROR: double.rou.xml not found!" -ForegroundColor Red
    exit 1
}

Write-Host "All files found. Starting SUMO GUI..." -ForegroundColor Green
Write-Host "Click Start button to begin vehicle flow!" -ForegroundColor Yellow
Write-Host ""

# Run SUMO GUI
sumo-gui -c double.sumocfg
